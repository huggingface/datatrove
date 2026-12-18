"""
Before/after of a filter change, on the pages of an audit (audit_filters.py pages.parquet: the extracted text and
GlotLID label are reused, so this takes minutes, not hours).

"before" = the FineWeb-2 values; "after" = the same plus --override-folder (e.g. indic_overrides) and the adult filter.
Both run the URL filter of the pipeline first.

    python scripts/nl_filter/compare_filters.py --pages indic_sample/audit/pages.parquet \
        --config scripts/configs/filter_nl_multilingual.yaml --override-folder scripts/configs/indic_overrides \
        --output indic_sample/compare --workers 64

Output: <output>/pages.parquet (status before and after of every page) and <output>/summary.md
"""

import argparse
import os
from collections import Counter
from multiprocessing import Pool

import pandas as pd
import yaml


_state = {}


def _init(config_folder: str, override_folder: str, aliases: dict) -> None:
    from datatrove.pipeline.filters import PerLanguageFilter, URLFilter

    _state["url"] = URLFilter()
    _state["before"] = PerLanguageFilter(config_folder, language_aliases=aliases)
    _state["after"] = PerLanguageFilter(
        config_folder,
        language_aliases=aliases,
        override_folder=override_folder,
        adult_filter=True,
        min_script_share=0.5,
    )


def _status(rows: list[dict]) -> list[tuple[str, str]]:
    from datatrove.data import Document
    from datatrove.pipeline.filters.base_filter import get_filter_result

    out = []
    for row in rows:
        result = []
        for name in ("before", "after"):
            lang, script = row["glotlid"].split("_")
            metadata = {"url": row["url"], "language": lang, "language_script": script}
            metadata["language_score"] = row["score"]
            doc = Document(text=row["text"], id="x", metadata=metadata)
            keep = True
            if row["url"]:  # no URL: plain-text (non-web) input, which the pipeline does not run the URL filter on
                keep, _ = get_filter_result(_state["url"].filter(doc))
            if not keep:
                result.append("url_filter")
                continue
            keep, reason = get_filter_result(_state[name].filter(doc))
            result.append("kept" if keep else reason)
        out.append(tuple(result))
    return out


def summary(pages: pd.DataFrame, min_pages: int = 50) -> str:
    """Per language: kept before -> after, and what changed."""
    lines = [
        "# Before / after",
        "",
        "| language | pages | kept before | kept after | change | newly kept | newly dropped (adult) | newly dropped (other) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for lang, g in sorted(pages.groupby("language"), key=lambda kv: -len(kv[1])):
        if len(g) < min_pages:
            continue
        before, after = (g.before == "kept").sum(), (g.after == "kept").sum()
        gained = ((g.before != "kept") & (g.after == "kept")).sum()
        lost = g[(g.before == "kept") & (g.after != "kept")]
        adult = lost.after.isin(["adult"]).sum()
        lines.append(
            f"| {lang} | {len(g)} | {before} ({before / len(g):.0%}) | {after} ({after / len(g):.0%}) | "
            f"{after - before:+d} | {gained} | {adult} | {len(lost) - adult} |"
        )
    total = Counter(zip(pages.before, pages.after))
    lines += ["", "most common changes (before -> after):", ""]
    lines += [f"- {b} -> {a}: {n}" for (b, a), n in total.most_common() if b != a][:15]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pages", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--override-folder", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    # one thread per worker process (inherited by the workers): the word tokenizers' libraries otherwise start a
    # thread per CPU in every worker, and the workers fight for the CPUs
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    with open(args.config) as f:
        config = yaml.safe_load(f)
    config_folder = os.path.join(os.path.dirname(os.path.abspath(args.config)), config["language_configs"])
    pages = pd.read_parquet(args.pages, columns=["file", "url", "glotlid", "language", "score", "text"])
    rows = pages.to_dict("records")
    chunks = [rows[i : i + 50] for i in range(0, len(rows), 50)]
    init = (config_folder, args.override_folder, config.get("language_aliases") or {})
    with Pool(args.workers, initializer=_init, initargs=init) as pool:
        results = []
        for i, chunk in enumerate(pool.imap(_status, chunks)):
            results += chunk
            if i % 20 == 0:
                print(f"{len(results)} / {len(rows)} pages", flush=True)
    pages["before"], pages["after"] = zip(*results)
    os.makedirs(args.output, exist_ok=True)
    pages.to_parquet(os.path.join(args.output, "pages.parquet"))
    text = summary(pages)
    with open(os.path.join(args.output, "summary.md"), "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
