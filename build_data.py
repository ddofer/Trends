"""Build yearly series per research topic from the Science Data Lake (OpenAlex, grants, patents).

    python build_data.py fetch    # download only the needed columns (under 50 GB, resumable)
    python build_data.py count    # papers, citations, grants, patents and more per topic and year
"""
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem, hf_hub_download

REPO, REV = "J0nasW/science-datalake", "v2026.10"
BASE = f"hf://datasets/{REPO}@{REV}/"
ROOT = Path(__file__).parent
RAW = ROOT / "data/raw"
FIRST_YEAR, LAST_YEAR = 1970, 2025


# MeSH, NCI thesaurus, diseases, gene functions, physics, economics and agriculture. Only their common terms are kept.
MORE_VOCABULARIES = ["mesh", "ncit", "doid", "go", "physh", "stw", "agrovoc"]


def openalex_id(col, letter):
    return pl.col(col).str.extract(rf"{letter}(\d+)$").cast(pl.Int64)


def in_scope(lf):
    years = pl.col("publication_year").is_between(FIRST_YEAR, LAST_YEAR)
    return lf.filter(years & ~pl.col("is_xpac") & ~pl.col("is_paratext"))


def slim_details(lf):
    """Team size and reach. Same rows in the same order as slim_works; year and type are kept to check that."""
    return in_scope(lf).select(
        year=pl.col("publication_year").cast(pl.Int16), type="type", authors="authors_count",
        countries="countries_distinct_count", institutions="institutions_distinct_count",
        references="referenced_works_count",
    )


def slim_works(lf):
    return in_scope(lf).select(
        id=openalex_id("id", "W"),
        year=pl.col("publication_year").cast(pl.Int16),
        type="type",
        lang="language",
        topic=openalex_id("primary_topic_id", "T").cast(pl.Int32),
        pubmed=pl.col("indexed_in").list.contains("pubmed"),
        title="title",
    )


def slim_awards(lf):
    return lf.filter(pl.col("start_year").is_between(FIRST_YEAR, LAST_YEAR)).select(
        id=openalex_id("id", "G"),
        year=pl.col("start_year").cast(pl.Int16),
        title="display_name",
        description="description",
        amount="amount",
        currency="currency",
        funder=pl.col("funder").struct.field("display_name"),
        provenance="provenance",
        topic=openalex_id("primary_topic_id", "T").cast(pl.Int32),
    )


def slim_patents(lf):
    return lf.filter(pl.col("uspto") == 1).select(id="oaid", patent="patent", confidence="confscore")


SOURCES = {
    "openalex/topics": lambda lf: lf,
    "openalex/keywords": lambda lf: lf.select("display_name", "works_count"),
    "ontologies/cso_terms": lambda lf: lf.select("label"),
    **{f"ontologies/{name}_terms": lambda lf: lf.select("label") for name in MORE_VOCABULARIES},
    "openalex/awards": slim_awards,
    "ros/pcs_oa": slim_patents,
    "openalex/works": slim_works,
    "openalex/works_details": slim_details,
    "openalex/works_referenced_works": None,  # sampled by fetch_citations
}
CITATION_SAMPLE = 4  # keep one block of citation links in this many, spread evenly (the full table is 20 GB)

# The paper's topics, with spellings that PubMed's term mapping used to add for us.
ALIASES = {
    "crispr cas-9": ["crispr cas9"],
    "zebra fish": ["zebrafish"],
    "rnai": ["rna interference"],
    "ncRNA": ["non coding rna", "noncoding rna"],
    "lncRNA": ["long non coding rna", "long noncoding rna"],
    "miRNA": ["microrna", "micro rna"],
    "MRI": ["magnetic resonance imaging"],
    "fMRI": ["functional magnetic resonance imaging", "functional mri"],
    "EEG": ["electroencephalogram", "electroencephalography"],
    "PCR": ["polymerase chain reaction"],
    "NGS": ["next generation sequencing"],
    "SNP": ["single nucleotide polymorphism"],
    "GWAS": ["genome wide association"],
    "HMM": ["hidden markov model"],
    "FACS": ["fluorescence activated cell sorting"],
    "DNA array": ["dna microarray"],
    "LSD": ["lysergic acid diethylamide"],
    "GABA": ["gamma aminobutyric acid"],
    "epstein-barr": ["epstein barr virus"],
    "rnase": ["ribonuclease"],
}

# First US utility patent number of each year. 1970-2020: USPTO issue-year table.
# 2021-2025: located from issue dates on Google Patents, within 800 numbers.
FIRST_PATENT = dict(zip(range(1970, 2026), [
    3487470, 3551909, 3631539, 3707729, 3781914, 3858241, 3930271, 4000520, 4065812, 4131952,
    4180867, 4242757, 4308622, 4366579, 4423523, 4490855, 4562596, 4633526, 4716594, 4794652,
    4890335, 4980927, 5077836, 5175886, 5274846, 5377359, 5479658, 5590420, 5704062, 5855021,
    6009555, 6167569, 6334220, 6502244, 6671884, 6836899, 6981282, 7155746, 7313829, 7472428,
    7640598, 7861317, 8087094, 8341762, 8621662, 8925112, 9226437, 9532496, 9854721, 10165721,
    10524402, 10881433, 11213464, 11540807, 11857213, 12186119,
]))
PAPER_TYPES = ["article", "review", "preprint", "letter", "book-chapter", "dissertation", "book"]
# Records typed as papers that are not: dictionary entries ("quiff, n.") and files attached to a paper.
NOT_PAPERS = (
    r"(?i), (n|v|adj|adv|int|prep|conj|pron|phr|comb\. form)\.?[¹²³⁴-⁹⁰]*$"
    r"|^data from |^(figure|table|movie|video) s?\d+\w* from "
    r"|^supplement(ary|al) (and |data|material|information|fig|table|method|text|appendi|file|movie|video)"
    r"|^supplement(ary|al) (legend|note|result)"
    r"|^supporting information"
)
REPEATS = 100  # a title used this often in one year, ignoring digits, is a template such as "Preface"
# Approximate 2020 US dollar rates. Held constant, so currency swings do not look like changes in funding.
USD = {
    "USD": 1.0, "EUR": 1.14, "GBP": 1.28, "JPY": 0.0094, "CAD": 0.75, "CNY": 0.145, "TWD": 0.034, "BRL": 0.194,
    "CHF": 1.07, "MXN": 0.047, "SEK": 0.109, "CLP": 0.00126, "NOK": 0.106, "AUD": 0.69, "CZK": 0.043, "HKD": 0.129,
    "DKK": 0.153, "ARS": 0.014, "ILS": 0.29, "NZD": 0.65, "PHP": 0.02, "COP": 0.00027, "PLN": 0.256,
}
GRANT_SOURCES = ["nih_exporter", "nsf_award_search"]  # the two with steady coverage since the 1970s


def fetch_citations(path, out):
    """Citing and cited paper ids from every CITATION_SAMPLE-th block of one file."""
    with HfFileSystem().open(f"datasets/{REPO}@{REV}/{path}", block_size=2**23) as f:
        table = pq.ParquetFile(f)
        blocks = range(int(path.split("_")[-1].split(".")[0]) % CITATION_SAMPLE, table.num_row_groups, CITATION_SAMPLE)
        links = pl.concat([
            pl.from_arrow(table.read_row_group(b)).select(
                citing=openalex_id("work_id", "W"), cited=openalex_id("referenced_work_id", "W")
            )
            for b in blocks
        ])
    links.write_parquet(out, compression="zstd")


def fetch_file(path):
    """Download one table, keeping only the needed columns. Papers are read remotely, small tables whole."""
    folder, out = path.rsplit("/", 1)[0], RAW / path
    out.parent.mkdir(parents=True, exist_ok=True)
    if folder == "openalex/works_referenced_works":
        fetch_citations(path, tmp := out.with_suffix(".tmp"))
        tmp.replace(out)
        return
    whole = not folder.startswith("openalex/works")
    src = BASE + path.replace("works_details", "works")
    if whole:
        src = hf_hub_download(REPO, path, revision=REV, repo_type="dataset", local_dir=RAW / "_whole")
    tmp = out.with_suffix(".tmp")
    SOURCES[folder](pl.scan_parquet(src)).sink_parquet(tmp, compression="zstd")
    tmp.replace(out)
    if whole:
        Path(src).unlink()


def fetch_with_retries(path, retries=6, timeout=900):
    """Run each download in its own process, so a stalled connection is killed and retried."""
    for attempt in range(retries):
        if (RAW / path).exists():
            return
        try:
            subprocess.run([sys.executable, __file__, "fetch-file", path], check=True, timeout=timeout)
            print(f"{path}  {(RAW / path).stat().st_size / 1e6:.0f} MB", flush=True)
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as e:
            print(f"retry {attempt + 1} {path}: {type(e).__name__}", flush=True)
            time.sleep(5)
    if not (RAW / path).exists():
        raise RuntimeError(f"could not fetch {path}")


def fetch():
    api = HfApi()
    paths = [
        f.path
        for folder in SOURCES if folder != "openalex/works_details"
        for f in api.list_repo_tree(REPO, folder, revision=REV, repo_type="dataset")
        if f.path.endswith(".parquet")
    ]
    paths += [p.replace("works/", "works_details/") for p in paths if "openalex/works/" in p]
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(fetch_with_retries, paths))
    print(f"{len(paths)} files ready", flush=True)


def normalise(text):
    """Lower-case words separated by single spaces and padded, so " term " only matches whole words."""
    return pl.lit(" ") + text.str.to_lowercase().str.replace_all(r"[^\p{L}\p{N}]+", " ").str.strip_chars() + " "


def vocabulary(more=True):
    """Map each whole-word pattern to a term: the paper's topics, OpenAlex keywords and CSO topics."""
    paper = pl.read_csv(ROOT / "S1-topics_list.csv", infer_schema_length=None, ignore_errors=True)["Topic"].unique()
    rows = [(t, p, True) for t in paper for p in [t, *ALIASES.get(t, [])]]
    keywords = pl.read_parquet(RAW / "openalex/keywords/*.parquet")["display_name"]
    cso = pl.read_parquet(RAW / "ontologies/cso_terms/*.parquet")["label"]
    # "(optics)" marks an ambiguous word, so drop those keywords; CSO brackets only hold an acronym.
    rows += [(t, t, False) for t in keywords if "(" not in t]
    rows += [(t, t, False) for t in (c.split(" (")[0] for c in cso)]
    for name in MORE_VOCABULARIES if more else []:
        labels = pl.read_parquet(RAW / f"ontologies/{name}_terms/*.parquet")["label"].drop_nulls().unique().sort()
        rows += [(t, t, False) for t in labels if 4 <= len(t) <= 60 and "(" not in t]
    v = pl.DataFrame(rows, schema=["term", "pattern", "paper"], orient="row").with_row_index("i")
    # Treat "stem cell" and "stem cells" as one term. Short words stay as they are (AIDS, SARS, news).
    v = v.with_columns(words=normalise(pl.col("pattern")).str.strip_chars())
    v = v.with_columns(base=pl.col("words").str.replace(r"(\p{L}{3,}[^suia\P{L}])s$", "$1"))
    v = v.sort(["paper", "i"], descending=[True, False])
    v = v.with_columns(term=pl.col("term").first().over("base", mapping_strategy="group_to_rows"))
    v = pl.concat([v.with_columns(pattern=c) for c in (pl.col("words"), pl.col("base"), pl.col("base") + "s")])
    v = v.filter(pl.col("pattern").str.len_chars() >= 3, pl.col("pattern").str.contains(r"\p{L}"))
    v = v.with_columns(pattern=" " + pl.col("pattern") + " ", paper=pl.col("paper").any().over("term"))
    return v.unique("pattern", keep="first", maintain_order=True).select("term", "pattern", "paper")


def common_terms(patterns, paths, repeated, fewest=150, most=0.01):
    """Drop terms too rare to forecast or too general to mean anything, judged on a sample of the files."""
    sample = paths[:: max(1, len(paths) // 6)]
    found, papers = [], 0
    for path in sample:
        w = read_papers(path, repeated)
        papers += len(w)
        found.append(matched_terms(w["title"], patterns).group_by("term").len())
    n = pl.concat(found).group_by("term").agg(pl.col("len").sum())
    keep = n.filter(pl.col("len") * len(paths) / len(sample) >= fewest, pl.col("len") <= most * papers)["term"]
    core = vocabulary(more=False)["pattern"]
    return patterns.filter(
        pl.col("term").is_in(keep.implode()) | pl.col("paper") | pl.col("pattern").is_in(core.implode())
    )


def matched_terms(text, patterns):
    """Row index and term for every vocabulary term in a text column (each term once per row)."""
    hits = normalise(text.fill_null("")).str.extract_many(patterns["pattern"].to_list(), overlapping=True)
    return (
        pl.DataFrame({"pattern": pl.select(hits).to_series()})
        .with_row_index("row")
        .explode("pattern")
        .drop_nulls()
        .join(patterns.select("pattern", "term"), on="pattern")
        .select("row", "term")
        .unique()
    )


def patent_years():
    patents = pl.read_parquet(RAW / "ros/pcs_oa/*.parquet").with_columns(
        number=pl.col("patent").str.extract(r"^us-(\d{7,8})-(?:a|b\d)$").cast(pl.Int64)
    )
    first = pl.DataFrame({"patent_year": list(FIRST_PATENT), "number": list(FIRST_PATENT.values())})
    return (
        patents.drop_nulls("number").sort("number").join_asof(first, on="number", strategy="backward")
        .drop_nulls("patent_year").group_by("id", "patent_year").len("patents")
    )


def title_template():
    """Title without its digits, hashed, so numbered series of records share one value."""
    return pl.col("title").str.to_lowercase().str.replace_all(r"\d+", "#").hash(0)


def is_paper():
    """English papers, without records whose title shows they are something else."""
    typed = pl.col("type").is_in(PAPER_TYPES) & (pl.col("lang") == "en") & pl.col("title").is_not_null()
    return typed & ~pl.col("title").str.contains(NOT_PAPERS)


def repeated_titles(paths):
    """Title templates used at least REPEATS times in one year, across all files."""
    titles = pl.concat([
        pl.scan_parquet(p).filter(is_paper()).select("year", template=title_template()).collect() for p in paths
    ])
    return titles.group_by("year", "template").len().filter(pl.col("len") >= REPEATS).drop("len")


def read_papers(path, repeated):
    """Papers in one file with their team details, which are stored in the same row order."""
    w = pl.read_parquet(path)
    d = pl.read_parquet(path.parent.with_name("works_details") / path.name)
    if not (w["year"].equals(d["year"]) and w["type"].equals(d["type"])):
        raise ValueError(f"details do not line up with {path}")
    w = w.hstack(d.drop("year", "type")).filter(is_paper()).with_columns(template=title_template())
    return w.join(repeated, on=["year", "template"], how="anti").drop("template").with_row_index("row")


def count_works(w, patterns, patents):
    """Yearly counts per term and topic, yearly totals, papers per term and OpenAlex topic, and (paper, term) pairs."""
    counts = [
        pl.len().alias("papers"), pl.col("pubmed").sum(), (pl.col("type") == "review").sum().alias("reviews"),
        (pl.col("type") == "preprint").sum().alias("preprints"),
        (pl.col("countries") > 1).sum().alias("international"),
        # teams of hundreds would drown the rest, so cap them
        pl.col("authors").clip(0, 50).cast(pl.Int64).sum(), pl.col("references").clip(0, 300).cast(pl.Int64).sum(),
    ]
    base = w.drop("title", "lang", "institutions")
    pairs = base.join(matched_terms(w["title"], patterns), on="row").drop("row")
    by_term = pairs.with_columns(kind=pl.lit("term"), key="term")
    by_topic = base.drop_nulls("topic").with_columns(kind=pl.lit("topic"), key=pl.col("topic").cast(pl.String))
    out = []
    for d in (by_term, by_topic):
        out.append(d.group_by("kind", "key", "year").agg(counts))
        out.append(
            d.select("kind", "key", "id").join(patents, on="id")
            .group_by("kind", "key", year=pl.col("patent_year").cast(pl.Int16)).agg(pl.col("patents").sum())
        )
    links = pairs.group_by("term", "topic", "year").len("works")
    pairs = pairs.select("id", pl.col("term").cast(pl.Enum(patterns["term"].unique().sort())), "year", "topic")
    return pl.concat(out, how="diagonal"), w.group_by("year").agg(counts), links, pairs


def count_grants(patterns):
    """Grants and grant money per term: NIH and NSF titles (steady since the 1970s), and all funders with descriptions.

    Money is in units of $100,000. Every grant is capped at that year's 99th percentile of NIH and NSF grants, so that
    one large centre, or a wrong amount, cannot outweigh a field.
    """
    columns = ["year", "title", "description", "provenance", "amount", "currency"]
    g = pl.read_parquet(RAW / "openalex/awards/*.parquet", columns=columns).drop_nulls("title")
    dollars = (pl.col("amount") * pl.col("currency").replace_strict(USD, default=None)).clip(0) / 1e5
    g = g.with_columns(money=dollars)
    steady = g.filter(pl.col("provenance").is_in(GRANT_SOURCES))
    cap = steady.group_by("year").agg(cap=pl.col("money").quantile(0.99))
    g = g.join(cap, on="year", maintain_order="left").with_columns(
        money=pl.min_horizontal("money", "cap").fill_null(0)).drop("cap")
    core = g.filter(pl.col("provenance").is_in(GRANT_SOURCES))
    out, totals = [], []
    for d, text, name in (
        (core, core["title"], ""),
        (g, g.select(pl.concat_str("title", "description", separator=" ", ignore_nulls=True)).to_series(), "all"),
    ):
        sums = [pl.len().alias(f"{name}grants"), pl.col("money").sum().alias(f"{name}money")]
        for part in range(0, len(d), 500_000):  # descriptions are long, so match in slices
            rows = d.slice(part, 500_000).select("year", "money").with_row_index("row")
            terms = rows.join(matched_terms(text.slice(part, 500_000), patterns), on="row")
            out.append(terms.group_by(pl.lit("term").alias("kind"), pl.col("term").alias("key"), "year").agg(sums))
        totals.append(d.group_by("year").agg(sums))
    return pl.concat(out, how="diagonal"), pl.concat(totals, how="diagonal")


def partner_growth(counts, totals, pairs):
    """Mean recent growth of the other terms in a term's (or topic's) papers: is it keeping rising company?

    Growth in year t compares t with t-3, so nothing after t is used.
    """
    n = counts.filter(pl.col("kind") == "term").select("key", "year", "papers").drop_nulls()
    n = n.join(totals.select("year", total="papers"), on="year").with_columns(total=pl.col("total").cast(pl.Float64))
    before = n.select("key", pl.col("year") + 3, old="papers")
    growth = (
        n.join(before, on=["key", "year"], how="left").join(
            totals.select(pl.col("year") + 3, old_total=pl.col("papers").cast(pl.Float64)), on="year")
        .select(term="key", year="year", growth=(
            ((pl.col("papers") + 5) / pl.col("total")).log()
            - ((pl.col("old").fill_null(0) + 5) / pl.col("old_total")).log()
        ).cast(pl.Float32))
    )
    out = []
    for path in pairs:
        p = pl.read_parquet(path)
        p = p.join(growth.with_columns(pl.col("term").cast(p.schema["term"])), on=["term", "year"])
        p = p.with_columns(total=pl.col("growth").sum().over("id"), n=pl.len().over("id"))
        agg = [pl.col("partner").cast(pl.Float64).sum(), pl.len().cast(pl.Int64).alias("partnered")]
        with_others = p.filter(pl.col("n") > 1).with_columns(
            partner=(pl.col("total") - pl.col("growth")) / (pl.col("n") - 1))
        by_term = with_others.group_by(pl.lit("term").alias("kind"), key=pl.col("term").cast(pl.String), year="year")
        out.append(by_term.agg(agg))
        by_topic = p.unique("id").drop_nulls("topic").with_columns(
            kind=pl.lit("topic"), key=pl.col("topic").cast(pl.String), partner=pl.col("total") / pl.col("n"))
        out.append(by_topic.group_by("kind", "key", "year").agg(agg))
    return pl.concat(out).group_by("kind", "key", "year").sum()


def count_citations(papers, pairs, slices=12):
    """Citations received per year by each term and topic, and those going to papers at most two years old.

    Cited papers are handled in slices by id, so the large joins stay within memory.
    """
    files = sorted((RAW / "openalex/works_referenced_works").glob("*.parquet"))
    works = pl.concat([pl.read_parquet(p) for p in papers])
    years = works.select(citing="id", year="year")
    agg = [pl.len().cast(pl.Int64).alias("cites"), pl.col("fresh").cast(pl.Int64).sum().alias("freshcites")]
    total = pl.col("cites", "freshcites").sum()
    out, totals = [], []
    for k in range(slices):
        mine = works.filter(pl.col("id") % slices == k)
        links = pl.concat([
            pl.scan_parquet(f).filter(pl.col("cited") % slices == k).collect().join(years, on="citing").drop("citing")
            for f in files
        ])
        links = links.join(mine.select(cited="id", published="year"), on="cited")
        age = pl.col("year") - pl.col("published")
        cited = links.filter(age >= 0).select(id="cited", year="year", fresh=age <= 2).group_by("id", "year").agg(agg)
        totals.append(cited.group_by("year").agg(total))
        out.append(cited.join(mine.select("id", "topic").drop_nulls(), on="id").group_by(
            pl.lit("topic").alias("kind"), key=pl.col("topic").cast(pl.String), year="year").agg(total))
        terms = pl.concat([
            pl.scan_parquet(p).select("id", "term").filter(pl.col("id") % slices == k).collect() for p in pairs
        ])
        # One row per term, paper and citing year would fill memory, so add them up while joining.
        out.append(terms.lazy().join(cited.lazy(), on="id").group_by("term", "year").agg(total).select(
            "year", "cites", "freshcites", kind=pl.lit("term"), key=pl.col("term").cast(pl.String)
        ).collect(engine="streaming"))
        out = [add_up(out, "kind", "key", "year")]
        print(f"citations {k + 1}/{slices}", flush=True)
    return out[0], add_up(totals, "year")


def spread(links):
    """How evenly a term's papers are spread over OpenAlex topics each year (entropy)."""
    share = pl.col("works") / pl.col("works").sum()
    return links.drop_nulls().group_by(key="term", year="year").agg(spread=-(share * share.log()).sum()).with_columns(
        kind=pl.lit("term"))


def add_up(frames, *by):
    """Combine partial counts; a column missing from one part counts as zero."""
    return pl.concat(frames, how="diagonal_relaxed").group_by(*by).agg(pl.all().sum())


def compact(counts, fewest=30):
    """Small enough for GitHub: series that reach `fewest` papers in some year, in 32-bit numbers."""
    usable = counts.group_by("kind", "key").agg(pl.col("papers").max()).filter(pl.col("papers") >= fewest)
    return counts.join(usable, on=["kind", "key"], how="semi").fill_null(0).with_columns(
        pl.col(pl.Float64).round_sig_figs(5).cast(pl.Float32), pl.col(pl.Int64, pl.UInt32).cast(pl.Int32)
    ).sort("kind", "key", "year")


def count(out=ROOT / "data"):
    out = Path(out)
    work = out / "shards"
    shutil.rmtree(work, ignore_errors=True)
    (work / "pairs").mkdir(parents=True)
    (work / "papers").mkdir()
    paths = sorted((RAW / "openalex/works").glob("*.parquet"))
    repeated = repeated_titles(paths)
    print(f"{repeated.height:,} repeated titles dropped", flush=True)
    patterns, patents = common_terms(vocabulary(), paths, repeated), patent_years()
    print(f"{patterns['term'].n_unique():,} terms, {patterns.height:,} patterns", flush=True)
    grants, grant_totals = count_grants(patterns)
    series, totals, links = [grants], [grant_totals], []
    for i, path in enumerate(paths, 1):
        w = read_papers(path, repeated)
        s, t, k, pairs = count_works(w, patterns, patents)
        w.select("id", "year", "topic").write_parquet(work / "papers" / path.name)
        pairs.write_parquet(work / "pairs" / path.name)
        series, totals, links = [*series, s], [*totals, t], [*links, k]
        if i % 10 == 0 or i == len(paths):  # collapse partial counts to keep memory flat
            series = [add_up(series, "kind", "key", "year")]
            links = [add_up(links, "term", "topic", "year")]
            print(f"{i}/{len(paths)} shards", flush=True)
    papers, pairs = sorted((work / "papers").glob("*.parquet")), sorted((work / "pairs").glob("*.parquet"))
    totals = add_up(totals, "year")
    cites, cite_totals = count_citations(papers, pairs)
    partners = partner_growth(series[0], totals, pairs)
    counts = add_up([*series, cites, partners], "kind", "key", "year")
    counts = counts.join(spread(links[0]), on=["kind", "key", "year"], how="left")
    totals = totals.join(cite_totals, on="year", how="left").join(
        patents.group_by(year=pl.col("patent_year").cast(pl.Int16)).agg(pl.col("patents").sum()), on="year", how="left"
    )
    terms = (
        links[0].drop_nulls().group_by("term", "topic").agg(pl.col("works").sum())
        .sort("works", descending=True).unique("term", keep="first").select(key="term", main_topic="topic")
        .join(patterns.group_by(key="term").agg(pl.col("paper").any()), on="key")
    )
    compact(counts).write_parquet(out / "counts.parquet", compression="zstd", compression_level=15)
    totals.fill_null(0).sort("year").write_parquet(out / "totals.parquet")
    terms.sort("key").write_parquet(out / "terms.parquet")
    topics = pl.read_parquet(RAW / "openalex/topics/*.parquet").with_columns(key=openalex_id("id", "T"))
    topics.select(
        "key", name="display_name", subfield="subfield_display_name", field="field_display_name",
        domain="domain_display_name", keywords=pl.col("keywords").list.join("; "),
    ).sort("key").write_parquet(out / "topics.parquet")
    shutil.rmtree(work)


if __name__ == "__main__":
    {"fetch": fetch, "fetch-file": fetch_file, "count": count}[sys.argv[1]](*sys.argv[2:])
