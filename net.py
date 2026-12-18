"""One network that forecasts all ten years at once, with a range.

TabM, an ensemble of small networks that share most weights, reads the yearly features of a topic and the embedding of
its name. `network` is the forecaster used in the backtests; `train` returns a model that can be saved and reused.
"""
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from tabm import TabM
from torch import nn

from features import HORIZON, make_features
from models import QUANTILES, select


class Net(nn.Module):
    def __init__(self, n_features, width=512, blocks=3, dropout=0.1, members=32):
        super().__init__()
        self.tab = TabM.make(n_num_features=n_features, d_out=HORIZON * 3, k=members, d_block=width, n_blocks=blocks,
                             dropout=dropout)

    def forward(self, x):
        low, mid, high = self.tab(x).unflatten(-1, (HORIZON, 3)).unbind(-1)
        step = nn.functional.softplus  # keeps the range around the middle forecast
        return torch.stack([mid - step(low), mid, mid + step(high)], -1)  # item, member, horizon, quantile


class Forecaster(nn.Module):
    """The network with everything needed to turn raw features into forecasts."""

    def __init__(self, columns, options=None):
        super().__init__()
        self.columns, self.options = list(columns), options or {}
        self.net = Net(len(self.columns), **self.options)
        for name in ("typical", "centre", "spread"):  # typical: median features of active topics at the start year
            self.register_buffer(name, torch.zeros(len(self.columns)))
        self.register_buffer("scale", torch.ones(()))
        self.register_buffer("shift", torch.zeros(HORIZON))  # growth of the typical topic, per year ahead

    def prepare(self, x):  # robust scaling with a smooth limit on outliers
        z = torch.nan_to_num((x - self.centre) / self.spread)
        return z / (1 + (z / 3) ** 2).sqrt()

    @torch.no_grad()
    def predict(self, features, last):
        """Log share per 100,000 papers for each topic, year ahead and quantile.

        features: the output of `make_features`, or an array of its `columns`.
        """
        if not isinstance(features, np.ndarray):
            features = features.select(self.columns).to_numpy()
        self.eval()
        device = self.shift.device
        x = torch.tensor(features, device=device) - self.typical
        with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
            change = torch.cat([self.net(self.prepare(part)).float().mean(1) for part in x.split(4096)])
        change = change * self.scale + self.shift[None, :, None]
        return np.asarray(last)[:, None, None] + change.double().cpu().numpy()

    def save(self, folder, **about):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        save_file({k: v.contiguous() for k, v in self.state_dict().items()}, folder / "model.safetensors")
        config = {"columns": self.columns, "options": self.options, "horizon": HORIZON, "quantiles": QUANTILES} | about
        (folder / "config.json").write_text(json.dumps(config, indent=1), encoding="utf8")

    @classmethod
    def load(cls, folder, device="cpu"):
        config = json.loads((Path(folder) / "config.json").read_text(encoding="utf8"))
        model = cls(config["columns"], config["options"])
        model.load_state_dict(load_file(Path(folder) / "model.safetensors"))
        return model.to(device)


def pinball(pred, target, weight):
    """Quantile loss averaged over the outcomes known so far; unknown years are NaN in `target`."""
    known = ~target.isnan()
    error = torch.where(known, target, 0)[:, None, :, None] - pred
    q = pred.new_tensor(QUANTILES)
    loss = torch.maximum(q * error, (q - 1) * error).mean((1, 3))
    w = known * weight
    return (loss * w).sum() / w.sum()


def train(panel, origin, active, train_idx, sources=(), first_origin=1990, start=None, train_active=None, epochs=10,
          batch=2048, lr=2e-3, far=0.3, seed=0, cache=None, **options):
    """Train on every past origin, using only outcomes up to `origin`, to forecast from `start` (default: `origin`).

    far: weight in training of outcomes more than six years ahead.
    train_active: topics to learn from at each origin, if wider than the `active` ones that define a typical topic.
    """
    train_active = active if train_active is None else train_active
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    cache = {} if cache is None else cache

    def rows(year):
        if year not in cache:
            cache[year] = make_features(panel, year)
        x = cache[year]
        x = x.select(select(x.columns, sources)).to_numpy()
        return x, np.nanmedian(x[active[year]], axis=0)

    X, Y, shifts = [], [], []
    for year in range(first_origin, origin):
        s, use = panel.col(year), np.flatnonzero(train_active[year] & train_idx)
        y = np.full((len(use), HORIZON), np.nan, np.float32)
        known = min(HORIZON, origin - year)
        y[:, :known] = panel.y[use, s + 1 : s + 1 + known] - panel.y[use, s][:, None]
        shift = np.full(HORIZON, np.nan)
        shift[:known] = np.median(y[active[year][use], :known], axis=0)
        shifts.append(shift)
        x, typical = rows(year)
        X.append(x[use] - typical)
        Y.append(y - shift.astype(np.float32))

    X, Y = (torch.tensor(np.concatenate(a), device="cuda") for a in (X, Y))
    start = origin if start is None else start
    rows(start)
    model = Forecaster(select(cache[start].columns, sources), options).cuda()
    sample = X[torch.randperm(len(X), device="cuda")[:100_000]]
    model.typical.copy_(torch.tensor(rows(start)[1]))
    model.centre.copy_(sample.nanmedian(0).values)
    model.spread.copy_(torch.nanquantile(sample, 0.75, 0) - torch.nanquantile(sample, 0.25, 0)).clamp_(min=1e-3)
    model.scale.copy_(Y[~Y.isnan()].std())
    # the typical drift of the five latest start years whose outcome is known
    model.shift.copy_(torch.tensor([s[~np.isnan(s)][-5:].mean() for s in np.array(shifts).T]))
    Y = Y / model.scale
    X = torch.cat([model.prepare(part) for part in X.split(200_000)])  # once, instead of in every step

    net = model.net.train()
    horizon_weight = torch.tensor([1.0 if h <= 6 else far for h in range(1, HORIZON + 1)], device="cuda")
    optimiser = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=3e-4, fused=True)
    steps = len(X) // batch
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, lr, total_steps=epochs * steps + 1, pct_start=0.1)
    for _ in range(epochs):
        order = torch.randperm(len(X), device="cuda")
        for b in range(steps):
            i = order[b * batch : (b + 1) * batch]
            with torch.autocast("cuda", torch.bfloat16):
                pred = net(X[i])
            loss = pinball(pred.float(), Y[i], horizon_weight)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimiser.step()
            schedule.step()
    return model.eval()


def network(panel, origin, idx, active, train_idx, cache=None, **options):
    """Forecast the topics `idx` from `origin` with a network trained on data up to `origin`."""
    cache = {} if cache is None else cache
    model = train(panel, origin, active, train_idx, cache=cache, **options)
    return model.predict(cache[origin][idx], panel.y[idx, panel.col(origin)])
