"""
Audit of the per-language filters: runs EVERY rule on every page (the pipeline stops at the first rule a page
fails), so we can see which rule alone drops pages, and read them.

Input: a folder of WARC files (e.g. a sample of one language per file). For every page: Trafilatura text, GlotLID
label and score, the alias (e.g. anp_Deva -> hin_Deva), the share of letters in the label's script, and for every
rule of the language's config: passed or not, and the detailed reason (e.g. gopher_below_alpha_threshold).

    python scripts/nl_filter/audit_filters.py --warc-folder indic_sample/raw --config <filter yaml> \
        --output indic_sample/audit --workers 16

Output: <output>/pages.parquet (one row per page) and <output>/summary.md (per language: kept, dropped by each
rule, dropped by ONLY that rule).
"""

import argparse
import glob
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict

import yaml


RULES = ("language_score", "gopher_rep", "fineweb_qual", "gopher_qual", "c4")


def audit_file(args: tuple[str, str, dict]) -> list[dict]:
    """All the pages of one file, with the result of every rule. A .warc.gz file goes through Trafilatura; a .parquet
    file (columns doc_id and text, e.g. a sample of Sangraha) already holds plain text."""
    path, config_folder, aliases = args
    from datatrove.pipeline.extractors import Trafilatura
    from datatrove.pipeline.filters import LanguageFilter, PerLanguageFilter
    from datatrove.pipeline.filters.base_filter import get_filter_result
    from datatrove.pipeline.readers import ParquetReader, WarcReader
    from datatrove.utils.scripts import script_share

    folder, name = os.path.dirname(path), os.path.basename(path)
    if path.endswith(".parquet"):
        docs = ParquetReader(folder, glob_pattern=name, text_key="text", id_key="doc_id").run()
    else:
        docs = Trafilatura(favour_precision=True).run(WarcReader(folder, glob_pattern=name).run())
    docs = LanguageFilter(backend="glotlid", label_only=True).run(docs)
    per_language = PerLanguageFilter(config_folder)
    rows = []
    for doc in docs:
        label = f"{doc.metadata['language']}_{doc.metadata['language_script']}"
        lang = aliases.get(label, label)
        row = {
            "file": os.path.basename(path),
            "url": doc.metadata.get("url") or "",
            "glotlid": label,
            "language": lang,
            "score": float(doc.metadata.get("language_score", 0)),
            "script_share": script_share(doc.text, lang.split("_")[-1]),
            "chars": len(doc.text),
            "text": doc.text,
        }
        filters = per_language.get_filters(lang)
        if isinstance(filters, str):
            row["status"] = filters  # no_config, no_tokenizer
            rows.append(row)
            continue
        failed = []
        for name, rule in filters:
            keep, reason = get_filter_result(rule.filter(doc))
            row[name] = bool(keep)
            row[f"{name}_reason"] = None if keep else (reason or name)
            if not keep:
                failed.append(name)
        row["status"] = "kept" if not failed else failed[0]  # what the pipeline does: the first failed rule
        row["failed_rules"] = ",".join(failed)
        rows.append(row)
    return rows


def summary(rows: list[dict]) -> str:
    """Per language: pages, kept, dropped by each rule (first fail, as in the pipeline), and failing ONLY that rule."""
    by_lang = defaultdict(list)
    for row in rows:
        by_lang[row["language"]].append(row)
    lines = [
        "# Filter audit",
        "",
        "first = dropped by this rule in the pipeline (first rule failed); only = fails this rule and no other",
        "(the rule alone decides: the pages to read first). low script = under 50% of letters in the label's script.",
        "",
        "| language | pages | kept | " + " | ".join(f"{r} first / only" for r in RULES) + " | low script |",
        "|---|---|---|" + "---|" * len(RULES) + "---|",
    ]
    for lang, items in sorted(by_lang.items(), key=lambda kv: -len(kv[1])):
        if len(items) < 20:
            continue
        status = Counter(row["status"] for row in items)
        only = Counter(
            row["failed_rules"] for row in items if row.get("failed_rules") and "," not in row["failed_rules"]
        )
        low = sum(1 for row in items if row["script_share"] is not None and row["script_share"] < 0.5)
        cells = [f"{status.get(r, 0)} / {only.get(r, 0)}" for r in RULES]
        lines.append(f"| {lang} | {len(items)} | {status.get('kept', 0)} | " + " | ".join(cells) + f" | {low} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--warc-folder", required=True)
    parser.add_argument("--config", required=True, help="the filter yaml (for language_configs and language_aliases)")
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--one-file", help=argparse.SUPPRESS)  # internal: audit one WARC file (a worker process)
    args = parser.parse_args()
    with open(args.config) as f:
        config = yaml.safe_load(f)
    config_folder = os.path.join(os.path.dirname(os.path.abspath(args.config)), config["language_configs"])
    if not os.path.isdir(config_folder):
        config_folder = config["language_configs"]
    import pyarrow as pa
    import pyarrow.parquet as pq

    parts = os.path.join(args.output, "parts")
    os.makedirs(parts, exist_ok=True)
    if args.one_file:  # a worker: Trafilatura starts its own sandbox process, so workers are separate processes
        rows = audit_file((args.one_file, config_folder, config.get("language_aliases") or {}))
        name = os.path.basename(args.one_file).split(".")[0]
        pq.write_table(pa.Table.from_pylist(rows), os.path.join(parts, f"{name}.parquet"))
        return
    files = sorted(glob.glob(os.path.join(args.warc_folder, "*.warc.gz")))
    files += sorted(glob.glob(os.path.join(args.warc_folder, "*.parquet")))
    if not files:
        sys.exit(f"no .warc.gz or .parquet files in {args.warc_folder}")
    running: list[subprocess.Popen] = []
    for path in files:
        while len(running) >= args.workers:
            running = [p for p in running if p.poll() is None]
            time.sleep(1)
        command = [sys.executable, __file__, "--warc-folder", args.warc_folder, "--config", args.config]
        running.append(subprocess.Popen([*command, "--output", args.output, "--one-file", path]))
    failed = [p.args[-1] for p in running if p.wait() != 0]
    if failed:
        print(f"failed: {failed}", file=sys.stderr)
    table = pa.concat_tables(
        [pq.read_table(f) for f in sorted(glob.glob(os.path.join(parts, "*.parquet")))], promote_options="permissive"
    )
    pq.write_table(table, os.path.join(args.output, "pages.parquet"))
    rows = table.to_pylist()
    with open(os.path.join(args.output, "summary.md"), "w") as f:
        f.write(summary(rows))
    print(summary(rows))


if __name__ == "__main__":
    main()
