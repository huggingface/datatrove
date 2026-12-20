"""
Builds the benchmark n-gram index used by the decontamination step (decontamination: in the filter yaml). Run once,
and again when the benchmark folders change; every batch then uses the same index.

    python scripts/nl_filter/build_decontam_index.py --config scripts/configs/filter_nl_multilingual.yaml --workers 32

Reads decontamination.benchmarks (folders of parquet / json / jsonl / zip benchmark files, eval splits only) and
writes decontamination.index: hashes.npy, benchmarks.npy and index.json (benchmarks, counts, settings).
Each benchmark is named after its file (name_by: file, e.g. the lm-eval folder of the eval team: one file per task)
or after its first sub-folder (name_by: folder, e.g. benchmarks_indic/MILU/...).
"""

import argparse
import os
import sys

import yaml


SUFFIXES = (".parquet", ".json", ".jsonl", ".zip")


def benchmark_files(benchmarks: list[dict]) -> list[tuple[str, str]]:
    """(benchmark name, path) of every benchmark file of the configured folders."""
    files = []
    for entry in benchmarks:
        root, by = entry["path"], entry.get("name_by", "folder")
        if not os.path.isdir(root):
            sys.exit(f"benchmark folder {root} does not exist")
        for folder, dirs, names in os.walk(root):
            dirs[:] = sorted(d for d in dirs if not d.startswith("."))  # skip .cache of hf downloads
            for name in sorted(names):
                if not name.endswith(SUFFIXES):
                    continue
                path = os.path.join(folder, name)
                rel = os.path.relpath(path, root)
                benchmark = os.path.splitext(name)[0] if by == "file" else rel.split(os.sep)[0]
                files.append((benchmark, path))
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    with open(args.config) as f:
        decont = yaml.safe_load(f).get("decontamination") or {}
    if not decont.get("index") or not decont.get("benchmarks"):
        sys.exit("the config needs decontamination.index and decontamination.benchmarks")
    from datatrove.pipeline.decont.benchmark_decont import build_index

    files = benchmark_files(decont["benchmarks"])
    print(f"{len(files)} benchmark files, {len({name for name, _ in files})} benchmarks")
    info = build_index(
        files,
        decont["index"],
        n=decont.get("ngram_size", 13),
        max_count=decont.get("max_count", 1000),
        workers=args.workers,
    )
    print(f"index: {decont['index']}: {info['ngrams']:,} n-grams ({info['ngrams_left_out']:,} common ones left out)")


if __name__ == "__main__":
    main()
