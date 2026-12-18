"""One network that forecasts all ten years at once, with a range.

TabM reads the yearly features and the topic's text embedding. With `encoder`, a Chronos-3 model pretrained on many
kinds of time series also reads the topic's yearly history, and is fine-tuned together with the rest.
"""
import numpy as np
import torch
from tabm import TabM
from torch import nn

from features import HORIZON, make_features
from models import QUANTILES, select

YEARS_SEEN = 48  # history given to the encoder, padded on the left
UPSAMPLE = 4  # Chronos-3 reads patches of 16 steps; repeating each year 4 times suits short series


class Net(nn.Module):
    def __init__(self, n_features, encoder=None, width=512, blocks=3, dropout=0.1, members=32, summary=128):
        super().__init__()
        self.encoder = None
        if encoder:
            from chronos import Chronos3Pipeline

            self.encoder = Chronos3Pipeline.from_pretrained(encoder, device_map="cuda", dtype=torch.float32).model
            self.patches = int(np.ceil(HORIZON * UPSAMPLE / self.encoder.chronos_config.output_patch_size))
            size = self.encoder.config.d_model * self.patches
            self.summary = nn.Sequential(nn.LayerNorm(size), nn.Linear(size, summary), nn.SiLU())
            n_features += summary
        self.tab = TabM.make(n_num_features=n_features, d_out=HORIZON * 3, k=members, d_block=width, n_blocks=blocks,
                             dropout=dropout)

    def forward(self, x, history=None):
        if self.encoder is not None:
            steps = history.repeat_interleave(UPSAMPLE, dim=1)
            hidden, _ = self.encoder.encode(steps, num_output_patches=self.patches, num_output_positions=self.patches)
            x = torch.cat([x, self.summary(hidden.flatten(1).float())], dim=1)
        low, mid, high = self.tab(x).unflatten(-1, (HORIZON, 3)).unbind(-1)
        step = nn.functional.softplus  # keeps the range around the middle forecast
        return torch.stack([mid - step(low), mid, mid + step(high)], -1)  # item, member, horizon, quantile


def pinball(pred, target, weight, horizon_weight):
    """Quantile loss averaged over the outcomes known so far; unknown years are NaN in `target`."""
    known = ~target.isnan()
    error = torch.where(known, target, 0)[:, None, :, None] - pred
    q = pred.new_tensor(QUANTILES)
    loss = torch.maximum(q * error, (q - 1) * error).mean((1, 3)) * known
    w = known * weight[:, None] * horizon_weight
    return (loss * w).sum() / w.sum()


def network(panel, origin, idx, active, train_idx, sources=(), first_origin=1990, train_active=None, encoder=None,
            epochs=10, batch=2048, lr=2e-3, encoder_lr=2e-5, decay=1.0, far=0.3, seed=0, cache=None, **net_options):
    """Train on every past origin, using only outcomes up to `origin`, then forecast `idx` from `origin`.

    far: weight in training of outcomes more than six years ahead.
    train_active: topics to learn from at each origin, if wider than the `active` ones that define a typical topic.
    """
    train_active = active if train_active is None else train_active
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    cache = {} if cache is None else cache
    t_end = panel.col(origin)

    def rows(year):
        if year not in cache:
            cache[year] = make_features(panel, year)
        x = cache[year]
        x = x.select(select(x.columns, sources)).to_numpy()
        return x - np.nanmedian(x[active[year]], axis=0)

    # Popularity relative to the typical active topic each year; blank before a topic's first paper.
    past = panel.y[:, : t_end + 1].astype(np.float32)
    for t in range(past.shape[1]):
        past[:, t] -= np.median(past[active.get(panel.years[t], np.ones(len(past), bool)), t])
    past[np.cumsum(panel.papers[:, : t_end + 1], axis=1) == 0] = np.nan
    padded = torch.tensor(np.hstack([np.full((len(past), YEARS_SEEN), np.nan, np.float32), past]), device="cuda")

    def history(items, cols):
        steps = cols[:, None] + torch.arange(1, YEARS_SEEN + 1, device="cuda")[None]
        return padded[items[:, None], steps]

    X, Y, items, cols, weight, shifts = [], [], [], [], [], []
    for year in range(first_origin, origin):
        s, use = panel.col(year), np.flatnonzero(train_active[year] & train_idx)
        y = np.full((len(use), HORIZON), np.nan, np.float32)
        known = min(HORIZON, origin - year)
        y[:, :known] = panel.y[use, s + 1 : s + 1 + known] - panel.y[use, s][:, None]
        shift = np.full(HORIZON, np.nan)
        typical = active[year][use]
        shift[:known] = np.median(y[typical, :known], axis=0)
        shifts.append(shift)
        X.append(rows(year)[use])
        Y.append(y - shift.astype(np.float32))
        items.append(use)
        cols.append(np.full(len(use), s))
        weight.append(np.full(len(use), decay ** (origin - year), np.float32))
    shift = np.array([s[~np.isnan(s)][-5:].mean() for s in np.array(shifts).T])  # typical drift of recent years

    X = torch.tensor(np.concatenate(X), device="cuda")
    Y = torch.tensor(np.concatenate(Y), device="cuda")
    items, cols = (torch.tensor(np.concatenate(a), device="cuda") for a in (items, cols))
    weight = torch.tensor(np.concatenate(weight), device="cuda")
    sample = X[torch.randperm(len(X), device="cuda")[:100_000]]
    mid = sample.nanmedian(0).values
    spread = (torch.nanquantile(sample, 0.75, 0) - torch.nanquantile(sample, 0.25, 0)).clamp(min=1e-3)
    scale = Y[~Y.isnan()].std()
    Y = Y / scale

    def prepare(x):  # robust scaling with a smooth limit on outliers
        z = torch.nan_to_num((x - mid) / spread)
        return z / (1 + (z / 3) ** 2).sqrt()

    X = torch.cat([prepare(part) for part in X.split(200_000)])  # once, instead of in every step
    net = Net(X.shape[1], encoder, **net_options).cuda()
    # Chronos-3 has no dropout, and its training mode only adds cost for series that are read one by one.
    net.train()
    groups = [{"params": [p for n, p in net.named_parameters() if not n.startswith("encoder.")], "lr": lr}]
    if encoder:
        net.encoder.eval()
        groups.append({"params": net.encoder.parameters(), "lr": encoder_lr})
    horizon_weight = torch.tensor([1.0 if h <= 6 else far for h in range(1, HORIZON + 1)], device="cuda")
    optimiser = torch.optim.AdamW(groups, weight_decay=3e-4, fused=True)
    total = epochs * (len(X) // batch)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimiser, [g["lr"] for g in groups], total_steps=total + 1, pct_start=0.1)
    for _ in range(epochs):
        order = torch.randperm(len(X), device="cuda")
        for b in range(len(X) // batch):
            i = order[b * batch : (b + 1) * batch]
            with torch.autocast("cuda", torch.bfloat16):
                pred = net(X[i], history(items[i], cols[i]) if encoder else None)
            loss = pinball(pred.float(), Y[i], weight[i], horizon_weight)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimiser.step()
            schedule.step()

    net.eval()
    new, out = torch.tensor(rows(origin)[idx], device="cuda"), []
    who = torch.tensor(idx, device="cuda")
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        for b in range(0, len(idx), 4096):
            h = history(who[b : b + 4096], torch.full_like(who[b : b + 4096], t_end)) if encoder else None
            out.append(net(prepare(new[b : b + 4096]), h).float().mean(1))
    change = (torch.cat(out) * scale).cpu().numpy() + shift[None, :, None]
    return panel.y[idx, t_end][:, None, None] + change
