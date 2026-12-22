"""
Benchmark decontamination: remove benchmark text (test questions, answers, passages) from training pages.

1. build_index() (once, see scripts/nl_filter/build_decontam_index.py): every benchmark text is cut into 13-word
   n-grams; their 64-bit hashes are saved, sorted, with the benchmark each one comes from. N-grams found in very many
   benchmark items (prompt templates, boilerplate) are left out.
2. BenchmarkDecontamination (a pipeline step): the n-grams of every page are looked up in the index. The matched text
   (and a few characters around it) is cut out; if most of the page is benchmark text, the whole page is dropped.
   What was removed is written to removed_writer.

Words are split so that Indic text stays whole: \\w alone drops vowel signs and viramas (हिन्दी -> ह न द), so the
Unicode blocks of the Indic and other scripts with combining marks are added. Chinese, Japanese and Korean have no
spaces: each of their characters is one word.
"""

import json
import os
import re
import unicodedata
from collections.abc import Iterable, Iterator
from datetime import datetime, timezone

import numpy as np

from datatrove.data import Document, DocumentsPipeline
from datatrove.pipeline.base import PipelineStep
from datatrove.pipeline.writers.disk_base import DiskWriter


TOKENIZER_VERSION = 1  # change when tokenize() or ngram_hashes() change: old indexes no longer match
CJK = "\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af"
# letters, digits and combining marks: \w plus the blocks whose vowel signs / marks \w does not match
MARKS = (
    "\u0300-\u036f\u0483-\u0489\u0591-\u05c7\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed"
    "\u0900-\u0dff\u0e00-\u0eff\u0f00-\u0fff\u1000-\u109f\u1c50-\u1c7f\ua8e0-\ua8ff\uabc0-\uabff"
)
TOKEN_RE = re.compile(rf"[{CJK}]|(?:(?![{CJK}])[\w{MARKS}])+")
_MULT = np.uint64(0x9E3779B97F4A7C15)  # odd constant of the n-gram hash


def tokenize(text: str) -> list[re.Match]:
    """Words of the text (as regex matches: .group() is the word, .start()/.end() its place in the text)."""
    return list(TOKEN_RE.finditer(text))


def _normalize(word: str) -> str:
    return unicodedata.normalize("NFKC", word).casefold()


def ngram_hashes(words: list[str], n: int) -> np.ndarray:
    """64-bit hash of every n-gram of the words (empty if fewer than n words). Position i covers words[i:i+n]."""
    import xxhash

    if len(words) < n:
        return np.zeros(0, dtype=np.uint64)
    word_hashes = np.fromiter((xxhash.xxh3_64_intdigest(_normalize(w)) for w in words), np.uint64, len(words))
    count = len(words) - n + 1
    result = np.zeros(count, dtype=np.uint64)
    with np.errstate(over="ignore"):  # wraps around: arithmetic modulo 2^64
        for k in range(n):
            result = result * _MULT + word_hashes[k : k + count]
    return result


def text_hashes(text: str, n: int) -> np.ndarray:
    return ngram_hashes([m.group() for m in tokenize(text)], n)


# ---------------------------------------------------------------------------------------------------------- index


META_FIELDS = {  # fields of the benchmark files that are not benchmark text (lm-eval templates, ids, labels)
    "_task", "_group", "_split", "doc_to_text", "doc_to_target", "evaluation_type", "column_decontaminate",
    "doc_to_text_source", "id", "idx", "sample_id", "url", "lang", "language", "split",
}  # fmt: skip


def _strings(value) -> Iterator[str]:
    """Every string inside a value (dicts and lists are walked)."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            if key not in META_FIELDS:
                yield from _strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _strings(item)


def _json_records(raw: str) -> Iterator:
    raw = raw.strip()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:  # JSON lines (sometimes saved with a .json name)
        for line in raw.splitlines():
            if line.strip():
                yield json.loads(line)
        return
    if isinstance(data, list):
        yield from data
    elif isinstance(data, dict):
        lists = [v for v in data.values() if isinstance(v, list)]
        yield from (lists[0] if len(lists) == 1 else [data])  # e.g. {"examples": [...]}
    else:
        yield data


def benchmark_records(path: str) -> Iterator:
    """The records (rows) of one benchmark file: parquet, arrow (datasets save_to_disk), json, jsonl or a zip of those."""
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq

        table = pq.read_table(path)
        yield from table.to_pylist()
    elif path.endswith(".arrow"):
        import pyarrow.ipc as ipc

        try:  # datasets writes the arrow stream format; plain arrow files use the file format
            table = ipc.open_stream(path).read_all()
        except Exception:
            table = ipc.open_file(path).read_all()
        yield from table.to_pylist()
    elif path.endswith((".json", ".jsonl")):
        with open(path, encoding="utf-8") as f:
            yield from _json_records(f.read())
    elif path.endswith(".zip"):
        import zipfile

        with zipfile.ZipFile(path) as archive:
            for name in archive.namelist():
                if name.endswith((".json", ".jsonl")):
                    yield from _json_records(archive.read(name).decode("utf-8"))


def file_hashes(path: str, n: int) -> tuple[np.ndarray, int]:
    """The n-gram hashes of the benchmark texts of a file, each once per record, and its number of records.

    The same long text in many records (one passage with many questions) counts once: shared passages are not
    mistaken for templates by max_count. Short texts repeated in every record (instructions) do count every time.
    """
    parts, records, seen_long = [], 0, set()
    for record in benchmark_records(path):
        records += 1
        # the eval team's files name the benchmark text of each row (question, or the passage of long-context
        # benchmarks): only that field. Otherwise (other files, or a prompt string there instead of a field): all
        column = record.get("column_decontaminate") if isinstance(record, dict) else None
        fields = record[column] if isinstance(column, str) and column in record else record
        found = []
        for text in _strings(fields):  # each field on its own: n-grams do not run from one field into the next
            if len(text) >= 1000:
                if text in seen_long:
                    continue
                seen_long.add(text)
            hashes = text_hashes(text, n)
            if len(hashes):
                found.append(hashes)
        if found:
            parts.append(np.unique(np.concatenate(found)))
    return (np.concatenate(parts) if parts else np.zeros(0, dtype=np.uint64)), records


BENCHMARK_SUFFIXES = (".parquet", ".arrow", ".json", ".jsonl", ".zip")


def benchmark_files(benchmarks: list[dict]) -> list[tuple[str, str]]:
    """(benchmark name, path) of every benchmark file of the benchmark folders.

    Args:
        benchmarks: [{path: folder, name_by: file | folder}]. name_by file: one benchmark per file (e.g. the eval
            team's lm-eval folder); folder: one per first sub-folder (e.g. benchmarks_indic/MILU/...)
    """
    files = []
    for entry in benchmarks:
        root, by = entry["path"], entry.get("name_by", "folder")
        if not os.path.isdir(root):
            raise FileNotFoundError(f"benchmark folder {root} does not exist")
        for folder, dirs, names in os.walk(root):
            dirs[:] = sorted(d for d in dirs if not d.startswith("."))  # skip .cache of hf downloads
            for name in sorted(names):
                if not name.endswith(BENCHMARK_SUFFIXES):
                    continue
                path = os.path.join(folder, name)
                rel = os.path.relpath(path, root)
                benchmark = os.path.splitext(name)[0] if by == "file" else rel.split(os.sep)[0]
                files.append((benchmark, path))
    return files


def sources_fingerprint(files: list[tuple[str, str]], n: int, max_count: int) -> str:
    """Hash of what an index is built from: the settings, and every benchmark file (name, path, size, time)."""
    import hashlib

    digest = hashlib.sha256(f"{TOKENIZER_VERSION}|{n}|{max_count}".encode())
    for name, path in sorted(files):
        stat = os.stat(path)
        digest.update(f"|{name}|{path}|{stat.st_size}|{stat.st_mtime_ns}".encode())
    return digest.hexdigest()


def index_status(benchmarks: list[dict], index_folder: str, n: int = 13, max_count: int = 1000) -> tuple[str, str]:
    """Whether the index matches its benchmark folders: ("ok" | "missing" | "stale", reason).

    stale: the settings changed, or a benchmark file was added, removed or changed since it was built. An index
    built before fingerprints were recorded is stale when its benchmark names differ from the folders'."""
    files = benchmark_files(benchmarks)  # FileNotFoundError if a benchmark folder is missing
    info_path = os.path.join(index_folder, "index.json")
    if not os.path.isfile(info_path):
        return "missing", f"no index at {index_folder}"
    with open(info_path) as f:
        info = json.load(f)
    if (info.get("tokenizer_version"), info.get("ngram_size"), info.get("max_count")) != (
        TOKENIZER_VERSION,
        n,
        max_count,
    ):
        return "stale", "built with other settings (ngram_size, max_count or tokenizer version)"
    if info.get("sources_fingerprint"):
        if info["sources_fingerprint"] != sources_fingerprint(files, n, max_count):
            return "stale", "benchmark files were added, removed or changed since it was built"
        return "ok", "up to date"
    names, built = {name for name, _ in files}, set(info.get("benchmarks") or [])
    if names != built:
        new, gone = sorted(names - built), sorted(built - names)
        return "stale", f"benchmarks not in it: {new[:5]}{'...' if len(new) > 5 else ''}; gone: {gone[:5]}"
    return "ok", "up to date (built before fingerprints were recorded)"


def build_index(
    files: list[tuple[str, str]],
    output_folder: str,
    n: int = 13,
    max_count: int = 1000,
    workers: int = 1,
) -> dict:
    """Builds the index of the benchmark n-grams.

    Args:
        files: (benchmark name, file path) pairs
        output_folder: gets hashes.npy (sorted uint64), benchmarks.npy (uint16, the benchmark of each hash) and
            index.json (benchmark names, counts, settings)
        n: words per n-gram
        max_count: n-grams found more often than this in all the benchmarks are left out (prompt templates,
            boilerplate that would match normal web text)
        workers: processes that read the files

    Returns:
        the content of index.json
    """
    from multiprocessing import Pool

    names = sorted({name for name, _ in files})
    if len(names) > np.iinfo(np.uint16).max:
        raise ValueError(f"too many benchmarks: {len(names)}")
    name_id = {name: i for i, name in enumerate(names)}
    paths = [path for _, path in files]
    biggest_first = sorted(range(len(paths)), key=lambda i: -os.path.getsize(paths[i]))  # no slow file at the end
    with Pool(workers) as pool:
        done = pool.starmap(file_hashes, [(paths[i], n) for i in biggest_first], chunksize=1)
    results: list = [None] * len(paths)
    for i, result in zip(biggest_first, done):
        results[i] = result
    hashes = np.concatenate([h for h, _ in results]) if results else np.zeros(0, dtype=np.uint64)
    owners = np.concatenate([np.full(len(h), name_id[name], np.uint16) for (name, _), (h, _) in zip(files, results)])
    unique, first, counts = np.unique(hashes, return_index=True, return_counts=True)
    keep = counts <= max_count
    os.makedirs(output_folder, exist_ok=True)
    np.save(os.path.join(output_folder, "hashes.npy"), unique[keep])
    np.save(os.path.join(output_folder, "benchmarks.npy"), owners[first[keep]])
    per_benchmark: dict[str, dict] = {name: {"files": 0, "records": 0, "ngrams": 0} for name in names}
    for (name, _), (h, records) in zip(files, results):
        per_benchmark[name]["files"] += 1
        per_benchmark[name]["records"] += records
        per_benchmark[name]["ngrams"] += len(h)
    info = {
        "ngram_size": n,
        "tokenizer_version": TOKENIZER_VERSION,
        "max_count": max_count,
        "ngrams": int(keep.sum()),
        "ngrams_left_out": int((~keep).sum()),
        "benchmarks": names,
        "sources_fingerprint": sources_fingerprint(files, n, max_count),
        "files": len(files),
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "per_benchmark": per_benchmark,
    }
    with open(os.path.join(output_folder, "index.json"), "w") as f:
        json.dump(info, f, indent=1, ensure_ascii=False)
    return info


def rebuild_index(
    benchmarks: list[dict], index_folder: str, n: int = 13, max_count: int = 1000, workers: int = 1
) -> dict:
    """Builds the index next to index_folder, then swaps it in: the old one is kept as <index_folder>.previous.

    Jobs that already opened the old index go on reading it; nothing ever sees a half-written index."""
    import shutil

    files = benchmark_files(benchmarks)
    if not files:
        raise FileNotFoundError("no benchmark files in the benchmark folders")
    parent = os.path.dirname(os.path.abspath(index_folder))
    base = os.path.basename(os.path.abspath(index_folder))
    tmp, previous = os.path.join(parent, f".{base}.building-{os.getpid()}"), os.path.join(parent, f"{base}.previous")
    shutil.rmtree(tmp, ignore_errors=True)
    info = build_index(files, tmp, n=n, max_count=max_count, workers=workers)
    if os.path.exists(index_folder):
        shutil.rmtree(previous, ignore_errors=True)
        os.rename(index_folder, previous)
    os.rename(tmp, index_folder)
    return info


# ----------------------------------------------------------------------------------------------------------- step


class BuildDecontIndex(PipelineStep):
    """A pipeline step (one task) that (re)builds the benchmark index with rebuild_index(), if it is not up to date
    (index_status). The filter pipeline runs it as its first Slurm job when the index is missing or stale."""

    type = "🧼 - DECONT"
    name = "🏗 build index"
    _requires_dependencies = ["xxhash"]

    def __init__(
        self, benchmarks: list[dict], index_folder: str, n: int = 13, max_count: int = 1000, workers: int = 1
    ):
        super().__init__()
        self.benchmarks, self.index_folder = benchmarks, index_folder
        self.n, self.max_count, self.workers = n, max_count, workers

    def run(self, data: DocumentsPipeline = None, rank: int = 0, world_size: int = 1) -> DocumentsPipeline:
        from loguru import logger

        status, reason = index_status(self.benchmarks, self.index_folder, self.n, self.max_count)
        if status == "ok":
            logger.info(f"{self.index_folder}: {reason}, not built again")
        else:
            logger.info(f"{self.index_folder}: {reason}: building it")
            info = rebuild_index(self.benchmarks, self.index_folder, self.n, self.max_count, self.workers)
            logger.info(
                f"index: {info['ngrams']:,} n-grams of {len(info['benchmarks'])} benchmarks ({info['files']} files)"
            )
        if data:
            yield from data


def _merge(intervals: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[list[int]] = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(start, end) for start, end in merged]


class BenchmarkDecontamination(PipelineStep):
    """Removes benchmark text from the pages, with an index made by build_index().

    The matched text, plus window_chars characters on each side, is cut out. The pieces of the page that are left are
    kept when they have at least min_segment_chars characters, and joined with a blank line. The page is dropped
    when more than max_removed_ratio of its characters were removed, or nothing is left.

    Every page with a match is written to removed_writer: dropped pages whole, cut pages with only the removed text,
    with metadata decontam_action ("drop" or "cut") and decontam_benchmarks. The pages that go on keep the same
    metadata fields as the others (parquet files need one schema).

    Args:
        index_folder: folder made by build_index()
        window_chars: characters also removed on each side of a match
        min_segment_chars: shorter pieces left between matches are removed too
        max_removed_ratio: drop the page when more than this share of its characters were removed
        removed_writer: saves what was removed
    """

    name = "🧼 Benchmark decontamination"
    type = "🧼 - DECONT"
    _requires_dependencies = ["xxhash"]

    def __init__(
        self,
        index_folder: str,
        window_chars: int = 50,
        min_segment_chars: int = 200,
        max_removed_ratio: float = 0.5,
        removed_writer: DiskWriter | None = None,
    ):
        super().__init__()
        self.index_folder = index_folder
        self.window_chars = window_chars
        self.min_segment_chars = min_segment_chars
        self.max_removed_ratio = max_removed_ratio
        self.removed_writer = removed_writer
        self._index = None

    def load_index(self) -> tuple[np.ndarray, np.ndarray, dict]:
        if self._index is None:
            with open(os.path.join(self.index_folder, "index.json")) as f:
                info = json.load(f)
            if info.get("tokenizer_version") != TOKENIZER_VERSION:
                raise ValueError(f"{self.index_folder} was built with another tokenizer: build it again")
            # memory-mapped: the tasks on a node share one copy in the page cache
            hashes = np.load(os.path.join(self.index_folder, "hashes.npy"), mmap_mode="r")
            owners = np.load(os.path.join(self.index_folder, "benchmarks.npy"), mmap_mode="r")
            self._index = (hashes, owners, info)
        return self._index

    def matches(self, text: str) -> tuple[list[tuple[int, int]], list[str]]:
        """The character ranges of the text that match the benchmarks (merged), and the benchmarks matched."""
        hashes, owners, info = self.load_index()
        n = info["ngram_size"]
        words = tokenize(text)
        found = ngram_hashes([m.group() for m in words], n)
        if not len(found) or not len(hashes):
            return [], []
        places = np.searchsorted(hashes, found)
        places[places == len(hashes)] = 0
        hit = np.nonzero(hashes[places] == found)[0]
        if not len(hit):
            return [], []
        ranges = _merge(
            (max(0, words[i].start() - self.window_chars), min(len(text), words[i + n - 1].end() + self.window_chars))
            for i in hit
        )
        benchmarks = sorted({info["benchmarks"][owners[places[i]]] for i in hit})
        return ranges, benchmarks

    def decontaminate(self, doc: Document) -> tuple[str, Document | None, list[str]]:
        """("keep" | "cut" | "drop", the record of what was removed, the benchmarks matched). Cut pages get the new
        text in place."""
        text = doc.text
        ranges, benchmarks = self.matches(text)
        if not ranges:
            return "keep", None, []
        pieces, removed, cursor = [], [], 0
        for start, end in ranges:
            pieces.append(text[cursor:start])
            removed.append(text[start:end])
            cursor = end
        pieces.append(text[cursor:])
        kept = [piece.strip() for piece in pieces if len(piece.strip()) >= self.min_segment_chars]
        new_text = "\n\n".join(kept)
        action = "drop" if not kept or 1 - len(new_text) / len(text) > self.max_removed_ratio else "cut"
        metadata = {**doc.metadata, "decontam_action": action, "decontam_benchmarks": benchmarks}
        record = Document(text=text if action == "drop" else "\n...\n".join(removed), id=doc.id, metadata=metadata)
        if action == "cut":
            doc.text = new_text
        return action, record, benchmarks

    def run(self, data: DocumentsPipeline, rank: int = 0, world_size: int = 1) -> DocumentsPipeline:
        self.load_index()
        with self.removed_writer if self.removed_writer else _nothing() as writer:
            for doc in data:
                self.stat_update("total")
                with self.track_time():
                    before = len(doc.text)
                    action, record, benchmarks = self.decontaminate(doc)
                if action != "keep":
                    self.stat_update(action)  # "cut" or "drop"
                    self.stat_update("chars_removed", value=before - (len(doc.text) if action == "cut" else 0))
                    for benchmark in benchmarks:
                        self.stat_update(f"benchmark_{benchmark}")
                    if writer:
                        writer.write(record, rank)
                if action == "drop":
                    self.stat_update("dropped")
                    continue
                self.stat_update("forwarded")
                yield doc


class _nothing:
    def __enter__(self):
        return None

    def __exit__(self, *args):
        return False
