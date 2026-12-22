"""
Builds the benchmark n-gram index used by the decontamination step (decontamination: in the filter yaml).

You usually do not need to run it: the filter pipeline (filter_nl_multilingual.py) checks the index before it
submits a batch and, if it is missing or out of date (benchmark files added, removed or changed), builds it in a
Slurm job that runs before the filter job. Run this script to build it by hand (e.g. on a node of your own):

    python scripts/nl_filter/build_decontam_index.py --config scripts/configs/filter_nl_multilingual.yaml --workers 32
    python scripts/nl_filter/build_decontam_index.py --config ... --status     # only say whether it is up to date

Reads decontamination.benchmarks (folders of parquet / arrow / json / jsonl / zip benchmark files, eval splits only)
and writes decontamination.index: hashes.npy, benchmarks.npy and index.json (benchmarks, counts, settings and a
fingerprint of the benchmark files). The new index is swapped in at the end; the old one is kept as <index>.previous.
Each benchmark is named after its file (name_by: file, e.g. the lm-eval folder of the eval team: one file per task)
or after its first sub-folder (name_by: folder, e.g. benchmarks_indic/MILU/...).
Benchmarks to download: scripts/configs/decontam_benchmarks.yaml, with scripts/nl_filter/download_benchmarks.py.
"""

import argparse
import sys

import yaml


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--status", action="store_true", help="only say whether the index is up to date")
    parser.add_argument("--force", action="store_true", help="build it even if it is up to date")
    args = parser.parse_args()
    with open(args.config) as f:
        decont = yaml.safe_load(f).get("decontamination") or {}
    if not decont.get("index") or not decont.get("benchmarks"):
        sys.exit("the config needs decontamination.index and decontamination.benchmarks")
    from datatrove.pipeline.decont.benchmark_decont import benchmark_files, index_status, rebuild_index

    n, max_count = decont.get("ngram_size", 13), decont.get("max_count", 1000)
    try:
        status, reason = index_status(decont["benchmarks"], decont["index"], n, max_count)
        files = benchmark_files(decont["benchmarks"])
    except FileNotFoundError as e:
        sys.exit(str(e))
    print(f"{decont['index']}: {status} ({reason})")
    print(f"{len(files)} benchmark files, {len({name for name, _ in files})} benchmarks")
    if args.status or (status == "ok" and not args.force):
        return
    info = rebuild_index(decont["benchmarks"], decont["index"], n=n, max_count=max_count, workers=args.workers)
    print(f"index: {decont['index']}: {info['ngrams']:,} n-grams ({info['ngrams_left_out']:,} common ones left out)")


if __name__ == "__main__":
    main()
