"""
Downloads Common Crawl WARC files into the input folder of the EKA pipeline (<root>/raw/<source>/).

    # the first 20 files of a crawl (a quick test)
    python scripts/nl_filter/download_warc.py --crawl CC-MAIN-2024-51 --out /data/eka/raw/cc --num 20
    # 1,000 files spread over the whole crawl, 8 at a time
    python scripts/nl_filter/download_warc.py --crawl CC-MAIN-2024-51 --out /data/eka/raw/cc --num 1000 \
        --spread --workers 8
    # exactly the files of a list (one path per line, as in warc.paths)
    python scripts/nl_filter/download_warc.py --paths-file my_paths.txt --out /data/eka/raw/cc
    # only show what would be downloaded
    python scripts/nl_filter/download_warc.py --crawl CC-MAIN-2024-51 --out /data/eka/raw/cc --num 20 --dry-run

A crawl has about 90,000 WARC files of ~1 GB each; check the free disk space first. Files already in --out are
skipped, and each file is written to <name>.part and renamed when it is complete, so an interrupted download can be
re-run with the same command. The list of the chosen files is saved as <out>/warc_paths.txt.

Needs internet; run it on the login node or another node that has it. Only the Python standard library is used.
"""

import argparse
import gzip
import io
import os
import shutil
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed


BASE_URL = "https://data.commoncrawl.org"
USER_AGENT = "datatrove-eka-downloader"  # a generic name: no personal details in requests


def fetch(url: str, timeout: int = 120) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def crawl_paths(crawl: str, base_url: str = BASE_URL) -> list[str]:
    """The WARC paths of a crawl, from its warc.paths.gz (e.g. crawl-data/CC-MAIN-2024-51/segments/.../x.warc.gz)."""
    data = fetch(f"{base_url}/crawl-data/{crawl}/warc.paths.gz")
    with gzip.open(io.BytesIO(data), "rt") as f:
        return [line.strip() for line in f if line.strip()]


def choose(paths: list[str], num: int | None, spread: bool) -> list[str]:
    """The first num paths, or with spread num paths evenly spaced over the whole list (all segments of the
    crawl, not only the first few). None = all."""
    if num is None or num >= len(paths):
        return list(paths)
    if not spread:
        return paths[:num]
    step = len(paths) / num
    return [paths[int(i * step)] for i in range(num)]


def download(path: str, out: str, base_url: str = BASE_URL, retries: int = 3) -> tuple[str, str]:
    """Downloads one WARC file to out/<file name>. Returns (file name, "done" | "skipped" | "failed: <error>")."""
    name = os.path.basename(path)
    target = os.path.join(out, name)
    if os.path.isfile(target):
        return name, "skipped"
    part = target + ".part"
    for attempt in range(1, retries + 1):
        try:
            request = urllib.request.Request(f"{base_url}/{path}", headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=300) as response, open(part, "wb") as f:
                shutil.copyfileobj(response, f, length=1 << 20)
            os.replace(part, target)
            return name, "done"
        except Exception as e:  # network errors, HTTP 503 when the server is busy, ...
            if attempt == retries:
                if os.path.exists(part):
                    os.remove(part)
                return name, f"failed: {e}"
            time.sleep(10 * attempt)
    return name, "failed"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--crawl", help="crawl name, e.g. CC-MAIN-2024-51")
    source.add_argument("--paths-file", help="file with one WARC path per line (as in warc.paths)")
    parser.add_argument("--out", required=True, help="folder for the WARC files, e.g. <root>/raw/cc")
    parser.add_argument("--num", type=int, help="how many files (default: all of the crawl or the list)")
    parser.add_argument("--spread", action="store_true", help="spread --num over the whole crawl, not the first files")
    parser.add_argument("--workers", type=int, default=4, help="files downloaded at the same time (default 4)")
    parser.add_argument("--base-url", default=BASE_URL, help=argparse.SUPPRESS)  # tests
    parser.add_argument("--dry-run", action="store_true", help="only list the files, download nothing")
    args = parser.parse_args()

    if args.paths_file:
        with open(args.paths_file) as f:
            paths = [line.strip() for line in f if line.strip()]
    else:
        paths = crawl_paths(args.crawl, args.base_url)
    chosen = choose(paths, args.num, args.spread)
    os.makedirs(args.out, exist_ok=True)
    present = sum(os.path.isfile(os.path.join(args.out, os.path.basename(p))) for p in chosen)
    print(f"{len(chosen)} of {len(paths)} WARC files, {present} already in {args.out}")
    if args.dry_run:
        for path in chosen[:10]:
            print(f"  {path}")
        if len(chosen) > 10:
            print(f"  ... and {len(chosen) - 10} more")
        return
    with open(os.path.join(args.out, "warc_paths.txt"), "w") as f:
        f.write("".join(f"{p}\n" for p in chosen))

    failed = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(download, p, args.out, args.base_url) for p in chosen]
        for i, job in enumerate(as_completed(jobs), 1):
            name, status = job.result()
            if status.startswith("failed"):
                failed.append(name)
            print(f"[{i}/{len(chosen)}] {name}: {status}", flush=True)
    print(f"done: {len(chosen) - len(failed)} files in {args.out}, {len(failed)} failed")
    if failed:
        print("re-run the same command to retry the failed ones")
        sys.exit(1)


if __name__ == "__main__":
    main()
