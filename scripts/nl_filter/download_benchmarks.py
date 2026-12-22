"""
Downloads the benchmarks for decontamination (their eval splits) from Hugging Face, as listed in
scripts/configs/decontam_benchmarks.yaml. Then build the index with scripts/nl_filter/build_decontam_index.py.

    python scripts/nl_filter/download_benchmarks.py --out /path/benchmarks            # all of them
    python scripts/nl_filter/download_benchmarks.py --out /path/benchmarks --only MILU SQuAD
    python scripts/nl_filter/download_benchmarks.py --out /path/benchmarks --dry-run  # only list the files

Writes <out>/<group>/<name>/... (group: benchmarks_indic or benchmarks_extra) and <out>/downloaded.json: for every
benchmark the dataset, the commit it was downloaded from, its files and the date, so the same set can be got again.
Files already there are not downloaded again.

Gated datasets: accept their terms on huggingface.co first, then give a token (HF_TOKEN=... or `hf auth login`).
The token is only read from there, never written anywhere.
"""

import argparse
import fnmatch
import json
import os
import sys
from datetime import datetime, timezone

import yaml


DEFAULT_LIST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "configs", "decontam_benchmarks.yaml")
EVAL_WORDS = ("valid", "test", "dev", "eval")


def is_eval_file(path: str) -> bool:
    """The path names an eval split (valid / test / dev / eval) and not a train split."""
    lower = path.lower()
    return any(word in lower for word in EVAL_WORDS) and "train" not in lower


def patterns(entry: dict) -> list[str]:
    """File patterns of a benchmark, with {lang} replaced by each of its languages."""
    result = []
    for pattern in entry["files"]:
        if "{lang}" in pattern:
            result += [pattern.replace("{lang}", lang) for lang in entry.get("languages") or []]
        else:
            result.append(pattern)
    return result


def select_files(repo_files: list[str], entry: dict) -> list[str]:
    """The files of the dataset to download for this benchmark."""
    wanted = patterns(entry)
    files = [f for f in repo_files if any(fnmatch.fnmatchcase(f, p) for p in wanted)]
    if entry.get("eval_only"):
        files = [f for f in files if is_eval_file(f) or os.path.basename(f) == "README.md"]
    return sorted(files)


def load_list(path: str) -> list[dict]:
    """The benchmarks of the list file, checked."""
    with open(path) as f:
        benchmarks = (yaml.safe_load(f) or {}).get("benchmarks") or []
    names = set()
    for entry in benchmarks:
        missing = [k for k in ("name", "repo", "group", "files") if not entry.get(k)]
        if missing:
            sys.exit(f"{path}: benchmark {entry.get('name') or entry} misses {missing}")
        if entry["name"] in names:
            sys.exit(f"{path}: benchmark {entry['name']} is listed twice")
        names.add(entry["name"])
    return benchmarks


def download(entry: dict, out: str, dry_run: bool = False) -> dict:
    """Downloads one benchmark. Returns its record for downloaded.json (with "error" if it failed)."""
    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError

    repo, revision = entry["repo"], entry.get("revision")
    record = {"repo": repo, "revision": revision, "group": entry["group"]}
    try:
        info = HfApi().dataset_info(repo, revision=revision, files_metadata=False)
        files = select_files([s.rfilename for s in info.siblings or []], entry)
        record.update(commit=info.sha, files=files)
        if not [f for f in files if os.path.basename(f) != "README.md"]:
            return {**record, "error": "no file matches the patterns (the dataset may have changed)"}
        folder = os.path.join(out, entry["group"], entry["name"])
        if not dry_run:
            for name in files:
                hf_hub_download(repo, name, repo_type="dataset", revision=info.sha, local_dir=folder)
        return record
    except GatedRepoError:
        return {
            **record,
            "error": f"gated: accept the terms at https://huggingface.co/datasets/{repo}, then give a token",
        }
    except RepositoryNotFoundError:
        return {**record, "error": "not found, or gated and no token given (HF_TOKEN=... or `hf auth login`)"}
    except HfHubHTTPError as e:
        return {**record, "error": f"{type(e).__name__}: {str(e).splitlines()[0][:200]}"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="folder for the benchmarks")
    parser.add_argument(
        "--list", default=DEFAULT_LIST, help="benchmark list (default: configs/decontam_benchmarks.yaml)"
    )
    parser.add_argument("--only", nargs="+", help="only these benchmarks (names from the list)")
    parser.add_argument("--dry-run", action="store_true", help="only list the files that would be downloaded")
    args = parser.parse_args()

    benchmarks = load_list(args.list)
    if args.only:
        unknown = set(args.only) - {b["name"] for b in benchmarks}
        if unknown:
            sys.exit(f"not in {args.list}: {sorted(unknown)}")
        benchmarks = [b for b in benchmarks if b["name"] in args.only]

    manifest_path = os.path.join(args.out, "downloaded.json")
    manifest = {}
    if os.path.exists(manifest_path):
        with open(manifest_path) as f:
            manifest = json.load(f)
    failed = []
    for entry in benchmarks:
        record = download(entry, args.out, dry_run=args.dry_run)
        if "error" in record:
            failed.append(entry["name"])
            print(f"FAILED {entry['name']:28s} {record['error']}")
            continue
        print(f"{'would get' if args.dry_run else 'ok':9s} {entry['name']:28s} {len(record['files']):4d} files")
        if not args.dry_run:
            manifest[entry["name"]] = {
                **record,
                "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
    if not args.dry_run and manifest:
        os.makedirs(args.out, exist_ok=True)
        with open(manifest_path, "w") as f:
            json.dump(manifest, f, indent=1)
        print(f"list of what was downloaded: {manifest_path}")
    print(f"{len(benchmarks) - len(failed)}/{len(benchmarks)} benchmarks {'found' if args.dry_run else 'downloaded'}")
    if not args.dry_run and len(failed) < len(benchmarks):
        groups = sorted({b["group"] for b in benchmarks if b["name"] not in failed})
        print("next: add these folders to decontamination.benchmarks of the filter yaml (name_by: folder), then run")
        for group in groups:
            print(f"    - {{path: {os.path.abspath(os.path.join(args.out, group))}, name_by: folder}}")
        print("  python scripts/nl_filter/build_decontam_index.py --config <filter yaml> --workers 32")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
