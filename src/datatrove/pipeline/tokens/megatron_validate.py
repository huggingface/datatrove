"""Validate every document of Megatron ``.bin/.idx`` shards under a folder (port of ``final/validator``).

Checks per document (same rules and messages as ``validate_idx_bin_dataset.py``): not None, length > 2, no
negative id, every id < ``vocab_size``, first token BOS, last token EOS; optionally (``decode_rate``) the document
decodes to non-empty text with the tokenizer (HF ``tokenizer.json`` or SentencePiece ``.model``). Also counts
documents/tokens checked and documents with / missing BOS and EOS, and can print decoded samples.

Work is split into chunks of ``chunk_size`` documents; datatrove rank ``r`` of ``N`` takes a contiguous slice of the
chunks and writes ``<output>/reports/<r>.json``; `merge_validation_reports` adds them up into
``<output>/validation_failures.json`` (same fields as the original, plus ``passed``).

Command line::

    python -m datatrove.pipeline.tokens.megatron_validate --data-root SHARDS --output REPORT_DIR --vocab-size 256000 \
        [--tokenizer tokenizer.json --decode-rate 0.01 --num-decode-samples 5] [--tasks N --workers W]
    python -m datatrove.pipeline.tokens.megatron_validate --data-root SHARDS --inspect 3 --tokenizer tokenizer.json

Exit code 1 if any document failed. Local filesystems only.
"""

import argparse
import glob
import json
import os
import random
import struct
import sys
import time
from collections.abc import Callable

import numpy as np

from datatrove.data import DocumentsPipeline
from datatrove.pipeline.base import PipelineStep
from datatrove.pipeline.tokens.megatron_combine import manifest_shards
from datatrove.pipeline.tokens.megatron_tokenizer import _INDEX_HEADER
from datatrove.utils.logging import logger


_NUMPY_DTYPES = {
    1: np.uint8,
    2: np.int8,
    3: np.int16,
    4: np.int32,
    5: np.int64,
    6: np.float64,
    7: np.float32,
    8: np.uint16,
}


def discover_shard_prefixes(data_root: str, follow_symlinks: bool = True) -> list[str]:
    """Every ``<prefix>.bin`` under ``data_root`` (any depth) that has a ``<prefix>.idx`` next to it, sorted."""
    prefixes: set[str] = set()
    for dirpath, _, filenames in os.walk(os.path.realpath(data_root), followlinks=follow_symlinks):
        for name in filenames:
            if name.endswith(".bin") and os.path.isfile(os.path.join(dirpath, name)):
                prefix = os.path.join(dirpath, name[:-4])
                if os.path.isfile(prefix + ".idx"):
                    prefixes.add(prefix)
    return sorted(prefixes)


class IndexedShard:
    """Read-only, memory-mapped Megatron ``.bin/.idx`` shard (numpy only)."""

    def __init__(self, prefix: str):
        self.prefix = prefix
        with open(f"{prefix}.idx", "rb") as f:
            head = f.read(34)
        if head[:9] != _INDEX_HEADER:
            raise ValueError(f"bad header, cannot read: {prefix}.idx")
        if struct.unpack("<Q", head[9:17])[0] != 1:
            raise ValueError(f"bad version, cannot read: {prefix}.idx")
        self.dtype = _NUMPY_DTYPES[head[17]]
        n_seq, n_doc = struct.unpack("<QQ", head[18:34])
        idx = np.memmap(f"{prefix}.idx", mode="r", order="C")
        self.lengths = np.frombuffer(idx, np.int32, n_seq, 34)
        self.pointers = np.frombuffer(idx, np.int64, n_seq, 34 + self.lengths.nbytes)
        self.document_count = n_doc
        size = os.path.getsize(f"{prefix}.bin")
        self.bin = np.memmap(f"{prefix}.bin", mode="r", dtype=np.uint8) if size else np.zeros(0, np.uint8)
        self.itemsize = np.dtype(self.dtype).itemsize

    def __len__(self) -> int:
        return len(self.lengths)

    def __getitem__(self, i: int) -> np.ndarray:
        start = int(self.pointers[i])
        return np.frombuffer(self.bin, self.dtype, int(self.lengths[i]), start)


def validate_document(
    arr: np.ndarray | None,
    vocab_size: int,
    bos_id: int | None,
    eos_id: int | None,
    decode_fn: Callable[[list[int]], str] | None = None,
    do_decode: bool = False,
) -> list[str]:
    """Check one document's ids; returns the failure reasons (empty = pass), worded as the original validator."""
    reasons: list[str] = []
    if arr is None:
        return ["sample is None"]
    num_tokens = int(arr.size)
    if num_tokens <= 2:
        reasons.append(f"sequence length {num_tokens} <= 2 (expected BOS/EOS plus at least one content token)")
    if num_tokens and np.any(arr < 0):
        pos = int(np.flatnonzero(arr < 0)[0])
        reasons.append(f"token at position {pos} is negative: {int(arr[pos])}")
    if not reasons and num_tokens and np.any(arr >= vocab_size):
        pos = int(np.flatnonzero(arr >= vocab_size)[0])
        reasons.append(f"token at position {pos}={int(arr[pos])} is out of vocab range [0, {vocab_size})")
    if bos_id is not None and not (num_tokens > 0 and int(arr[0]) == bos_id):
        reasons.append(f"first token is not BOS id {bos_id}")
    if eos_id is not None and not (num_tokens > 0 and int(arr[-1]) == eos_id):
        reasons.append(f"last token is not EOS id {eos_id}")
    if do_decode and num_tokens > 2 and not reasons and decode_fn is not None:
        try:
            text = decode_fn(arr.tolist())
        except Exception as e:
            reasons.append(f"decode raised {type(e).__name__}: {e}")
        else:
            if not isinstance(text, str):
                reasons.append(f"decode returned non-string type: {type(text).__name__}")
            elif not text.strip():
                reasons.append("decode returned empty or whitespace-only text")
    return reasons


def should_decode(local_index: int, decode_rate: float) -> bool:
    """Every ``round(1 / decode_rate)``-th document is decoded (all with 1.0, none with 0)."""
    if decode_rate <= 0.0:
        return False
    if decode_rate >= 1.0:
        return True
    return local_index % max(1, int(round(1.0 / decode_rate))) == 0


def build_decoder(tokenizer: str) -> Callable[[list[int]], str]:
    """Decoder for a SentencePiece ``.model`` (``decode_ids``, as Megatron Bridge) or a HF ``tokenizer.json``
    (special tokens kept visible)."""
    if tokenizer.endswith(".model"):
        import sentencepiece as spm

        sp = spm.SentencePieceProcessor(model_file=tokenizer)
        return lambda ids: sp.decode_ids([int(i) for i in ids])
    from datatrove.utils.tokenization import load_tokenizer

    hf = load_tokenizer(tokenizer)
    return lambda ids: hf.decode([int(i) for i in ids], skip_special_tokens=False)


class MegatronShardValidator(PipelineStep):
    """Validate every document of the ``.bin/.idx`` shards under ``data_root``.

    The plan (shards, document counts, chunks) is built when the step is created; rank ``r`` of ``N`` validates a
    contiguous slice of the chunks and writes ``<output_folder>/reports/<r>.json``. Merge them with
    `merge_validation_reports`.

    Args:
        data_root: folder with shards (searched at any depth).
        output_folder: where the per-rank reports go.
        vocab_size: every id must be below this.
        bos_id: expected first token (``None`` = no check).
        eos_id: expected last token (``None`` = no check).
        tokenizer: ``.model`` or ``tokenizer.json``, needed for ``decode_rate`` and ``num_decode_samples``.
        decode_rate: fraction of documents decoded as an extra check (0 = numpy checks only).
        num_decode_samples: random documents per rank whose decoded text goes into the report.
        decode_sample_seed: seed for the samples (plus the rank).
        decode_sample_chars: max characters of decoded text per sample.
        chunk_size: documents per chunk.
        max_docs_per_shard: only check the first N documents of each shard (smoke tests).
        max_failures: failure records kept per rank.
        shard_prefix: validate only this shard (path without extension).
        follow_symlinks: follow symlinked folders while searching.
        lazy: find the shards when the step runs instead of when it is created (so it can be submitted before the
            shards exist, e.g. as a Slurm job waiting for the tokenizer or combiner).
    """

    name = "🔎 Megatron shard validator"
    type = "🔢 - TOKENIZER"

    def __init__(
        self,
        data_root: str,
        output_folder: str,
        vocab_size: int,
        bos_id: int | None = 1,
        eos_id: int | None = 2,
        tokenizer: str | None = None,
        decode_rate: float = 0.0,
        num_decode_samples: int = 0,
        decode_sample_seed: int = 42,
        decode_sample_chars: int = 1200,
        chunk_size: int = 500_000,
        max_docs_per_shard: int | None = None,
        max_failures: int = 200,
        shard_prefix: str | None = None,
        follow_symlinks: bool = True,
        lazy: bool = False,
        manifest_root: str | None = None,
        combine_plan: str | None = None,
    ):
        super().__init__()
        if not 0.0 <= decode_rate <= 1.0:
            raise ValueError(f"decode_rate must be between 0.0 and 1.0, got {decode_rate}")
        if (decode_rate > 0 or num_decode_samples > 0) and not tokenizer:
            raise ValueError("decode_rate / num_decode_samples need a tokenizer")
        if chunk_size < 1 or vocab_size < 1 or max_failures < 0 or num_decode_samples < 0:
            raise ValueError("chunk_size and vocab_size must be >= 1, max_failures and num_decode_samples >= 0")
        self.data_root = data_root
        self.output_folder = str(output_folder)
        self.vocab_size = vocab_size
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.tokenizer = tokenizer
        self.decode_rate = decode_rate
        self.num_decode_samples = num_decode_samples
        self.decode_sample_seed = decode_sample_seed
        self.decode_sample_chars = decode_sample_chars
        self.chunk_size = chunk_size
        self.max_docs_per_shard = max_docs_per_shard
        self.max_failures = max_failures
        self.shard_prefix = shard_prefix
        self.follow_symlinks = follow_symlinks
        self.lazy = lazy
        self.manifest_root = manifest_root
        self.combine_plan = combine_plan
        self.mode = "fast (numpy only)" if decode_rate <= 0.0 else f"decode {decode_rate * 100:.4g}% of docs"
        self.shards: list[tuple[str, int]] = []
        self.chunks: list[tuple[str, int, int, int]] = []  # prefix, start, end, global offset of the shard
        if not lazy:
            self.plan()

    def plan(self) -> None:
        """Find the shards, count their documents and split them into chunks.

        Raises:
            ValueError: if the data root is missing or holds no complete shard.
        """
        if not os.path.isdir(self.data_root):
            raise ValueError(f"data root is not a directory: {self.data_root}")
        if self.shard_prefix:
            prefixes = [os.path.realpath(self.shard_prefix)]
        elif self.combine_plan or self.manifest_root:
            prefixes = self._listed_prefixes()
        else:
            prefixes = discover_shard_prefixes(self.data_root, self.follow_symlinks)
        if not prefixes:
            raise ValueError(f"no paired *.bin + *.idx shards found under {self.data_root}")
        self.shards = []
        for prefix in prefixes:
            if not (os.path.isfile(prefix + ".bin") and os.path.isfile(prefix + ".idx")):
                raise ValueError(f"missing .bin or .idx for prefix {prefix}")
            with open(prefix + ".idx", "rb") as f:
                head = f.read(34)
            n_docs = struct.unpack("<Q", head[18:26])[0] if len(head) == 34 else 0
            limit = self.max_docs_per_shard
            self.shards.append((prefix, n_docs if limit is None else min(n_docs, limit)))
        self.total_bin_bytes = sum(os.path.getsize(p + ".bin") for p, _ in self.shards)
        self.total_idx_bytes = sum(os.path.getsize(p + ".idx") for p, _ in self.shards)
        self.chunks = []
        offset = 0
        for prefix, n_docs in self.shards:
            for start in range(0, n_docs, self.chunk_size):
                self.chunks.append((prefix, start, min(start + self.chunk_size, n_docs), offset))
            offset += n_docs

    def _listed_prefixes(self) -> list[str]:
        """The shards this run wrote, without walking the folder (so files from earlier runs are not validated):
        the merged shards of ``combine_plan``, else every shard in the tokenizer manifests of ``manifest_root``.
        Sorted the same way as `discover_shard_prefixes`."""
        if self.combine_plan:
            with open(self.combine_plan) as f:
                return sorted({os.path.realpath(task["output_prefix"]) for task in json.load(f)["tasks"]})
        # resolve only the root, like discover_shard_prefixes (shards are listed relative to it)
        return sorted({prefix for _, prefix, *_ in manifest_shards(os.path.realpath(self.manifest_root))})

    def _scan(self, shard: IndexedShard, start: int, end: int) -> tuple[list[int], dict] | None:
        """Check documents ``start..end`` of a shard with numpy, all at once.

        Returns the counters (documents, tokens, BOS/EOS present or missing) and, in order, the documents that need
        `validate_document`: those that may fail a check (length <= 2, first/last token, an id out of range) and
        those picked for decoding. Every other document passes every check, so the results are the same as checking
        each document. ``None`` when the documents are not stored back to back (then each is checked on its own).
        """
        lengths = shard.lengths[start:end].astype(np.int64)
        n = len(lengths)
        counts = dict.fromkeys(("checked", "tokens", "bos", "eos", "missing_bos", "missing_eos"), 0)
        if n == 0:
            return [], counts
        pointers = shard.pointers[start:end]
        first = int(pointers[0])
        if first % shard.itemsize or not np.array_equal(
            pointers, first + np.concatenate(([0], np.cumsum(lengths[:-1]))) * shard.itemsize
        ):
            return None
        total = int(lengths.sum())
        tokens = np.frombuffer(shard.bin, shard.dtype, total, first) if total else np.zeros(0, shard.dtype)
        ends = np.cumsum(lengths)
        starts = ends - lengths
        present = lengths > 0
        safe_first = np.minimum(starts, max(total - 1, 0))
        safe_last = np.maximum(ends - 1, 0)
        suspect = lengths <= 2
        counts["checked"], counts["tokens"] = n, total
        if self.bos_id is not None:
            ok = present & (tokens[safe_first] == self.bos_id) if total else np.zeros(n, bool)
            counts["bos"] = int(ok.sum())
            counts["missing_bos"] = n - counts["bos"]
            suspect |= ~ok
        if self.eos_id is not None:
            ok = present & (tokens[safe_last] == self.eos_id) if total else np.zeros(n, bool)
            counts["eos"] = int(ok.sum())
            counts["missing_eos"] = n - counts["eos"]
            suspect |= ~ok
        out_of_range = np.flatnonzero((tokens < 0) | (tokens >= self.vocab_size)) if total else np.zeros(0, np.int64)
        if out_of_range.size:
            suspect[np.searchsorted(ends, out_of_range, side="right")] = True
        if self.decode_rate > 0:
            local = np.arange(start, end)
            period = 1 if self.decode_rate >= 1.0 else max(1, int(round(1.0 / self.decode_rate)))
            suspect |= local % period == 0  # same documents as should_decode
        return (start + np.flatnonzero(suspect)).tolist(), counts

    def run(self, data: DocumentsPipeline = None, rank: int = 0, world_size: int = 1) -> DocumentsPipeline:
        """Validate this rank's chunks and write its report."""
        if self.lazy:
            self.plan()
        n = len(self.chunks)
        my_chunks = self.chunks[rank * n // world_size : (rank + 1) * n // world_size]
        decode_fn = (
            build_decoder(self.tokenizer)
            if self.tokenizer and (self.decode_rate > 0 or self.num_decode_samples)
            else None
        )
        totals = dict.fromkeys(("checked", "failed", "tokens", "bos", "eos", "missing_bos", "missing_eos"), 0)
        failures: list[dict] = []
        opened: dict[str, IndexedShard] = {}
        started = time.perf_counter()
        for prefix, start, end, shard_offset in my_chunks:
            with self.track_time(unit="chunk"):
                shard = opened.setdefault(prefix, IndexedShard(prefix))
                scan = self._scan(shard, start, end)
                if scan is None:  # documents not stored back to back: check every document
                    to_check = range(start, end)
                else:  # counters done; only documents that may fail (or are decoded) need the full check
                    to_check, counts = scan
                    for key, value in counts.items():
                        totals[key] += value
                for local_index in to_check:
                    arr = shard[local_index]
                    if scan is None:
                        totals["checked"] += 1
                        totals["tokens"] += int(arr.size)
                        if self.bos_id is not None:
                            has = arr.size > 0 and int(arr[0]) == self.bos_id
                            totals["bos" if has else "missing_bos"] += 1
                        if self.eos_id is not None:
                            has = arr.size > 0 and int(arr[-1]) == self.eos_id
                            totals["eos" if has else "missing_eos"] += 1
                    reasons = validate_document(
                        arr,
                        self.vocab_size,
                        self.bos_id,
                        self.eos_id,
                        decode_fn,
                        should_decode(local_index, self.decode_rate),
                    )
                    if reasons:
                        totals["failed"] += 1
                        if len(failures) < self.max_failures:
                            failures.append(
                                {
                                    "global_index": shard_offset + local_index,
                                    "shard_prefix": prefix,
                                    "local_index": local_index,
                                    "num_tokens": int(arr.size),
                                    "reasons": reasons,
                                }
                            )
            self.stat_update("documents_checked", value=end - start)
        self.stat_update("documents_failed", value=totals["failed"])
        samples = []
        if decode_fn is not None and self.num_decode_samples and my_chunks:
            rng = random.Random(self.decode_sample_seed + rank)
            for _ in range(self.num_decode_samples):
                prefix, start, end, shard_offset = rng.choice(my_chunks)
                if end <= start:
                    continue
                local_index = rng.randint(start, end - 1)
                ids = opened.setdefault(prefix, IndexedShard(prefix))[local_index].tolist()
                text = decode_fn(ids)
                samples.append(
                    {
                        "global_index": shard_offset + local_index,
                        "shard_prefix": prefix,
                        "local_index": local_index,
                        "num_tokens": len(ids),
                        "token_ids_preview": ids[:20] + (["..."] + ids[-10:] if len(ids) > 30 else ids[20:]),
                        "text": text[: self.decode_sample_chars],
                    }
                )
                logger.info(f"[decode sample] {prefix}#{local_index} ({len(ids)} tokens): {text[:200]!r}")
        report = {
            "data_root": os.path.realpath(self.data_root),
            "total_checked": totals["checked"],
            "total_failed": totals["failed"],
            "total_tokens_checked": totals["tokens"],
            "total_bos_at_start": totals["bos"],
            "total_eos_at_end": totals["eos"],
            "total_missing_bos_at_start": totals["missing_bos"],
            "total_missing_eos_at_end": totals["missing_eos"],
            "shard_count": len(self.shards),
            "total_bin_bytes": self.total_bin_bytes,
            "total_idx_bytes": self.total_idx_bytes,
            "vocab_size": self.vocab_size,
            "bos_id": self.bos_id,
            "eos_id": self.eos_id,
            "mode": self.mode,
            "node_rank": rank,
            "node_count": world_size,
            "chunks": len(my_chunks),
            "elapsed_sec": time.perf_counter() - started,
            "failures": failures,
            "decode_samples": samples,
        }
        os.makedirs(os.path.join(self.output_folder, "reports"), exist_ok=True)
        with open(os.path.join(self.output_folder, "reports", f"{rank:05d}.json"), "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)


def merge_validation_reports(report_paths: list[str], output_path: str | None = None) -> dict:
    """Add up per-rank reports into one (same fields as the original merged ``validation_failures.json``).

    Args:
        report_paths: the per-rank JSON reports.
        output_path: also write the merged report here.

    Returns:
        The merged report, with ``passed`` = no failed document.
    """
    keys = (
        "total_checked",
        "total_failed",
        "total_tokens_checked",
        "total_bos_at_start",
        "total_eos_at_end",
        "total_missing_bos_at_start",
        "total_missing_eos_at_end",
    )
    merged: dict = dict.fromkeys(keys, 0)
    payloads = []
    for path in sorted(report_paths):
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as f:
                payloads.append((os.path.getmtime(path), path, json.load(f)))
    # keep one consistent run: the task count of the newest report, one report per rank
    world = max(payloads, key=lambda p: p[0])[2].get("node_count", 1) if payloads else 0
    by_rank = {}
    for _mtime, path, payload in payloads:
        if payload.get("node_count", 1) == world:
            by_rank[payload.get("node_rank", 0)] = (path, payload)
    first: dict = {}
    failures, samples, used = [], [], []
    for _, (path, payload) in sorted(by_rank.items()):
        first = first or payload
        for key in keys:
            merged[key] += int(payload.get(key, 0))
        failures += payload.get("failures", [])
        samples += payload.get("decode_samples", [])
        used.append(path)
    for key in (
        "data_root",
        "shard_count",
        "total_bin_bytes",
        "total_idx_bytes",
        "vocab_size",
        "bos_id",
        "eos_id",
        "mode",
    ):
        merged[key] = first.get(key)
    merged |= {"node_reports": used, "failures": failures, "decode_samples": samples}
    merged["ranks_expected"], merged["ranks_found"] = world, len(by_rank)
    merged["complete"] = bool(used) and sorted(by_rank) == list(range(world))
    merged["passed"] = merged["complete"] and merged["total_failed"] == 0
    if output_path:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(merged, f, indent=2)
    return merged


def inspect_samples(data_root: str, tokenizer: str | None, num_samples: int = 3, seed: int = 42) -> list[dict]:
    """Pick random documents and return their token ids and decoded text (like ``inspect_idx_bin_samples.py``)."""
    prefixes = discover_shard_prefixes(data_root)
    if not prefixes:
        raise ValueError(f"no paired *.bin + *.idx shards found under {data_root}")
    decode = build_decoder(tokenizer) if tokenizer else None
    rng = random.Random(seed)
    out = []
    for _ in range(num_samples):
        shard = IndexedShard(rng.choice(prefixes))
        if not len(shard):
            continue
        i = rng.randrange(len(shard))
        ids = shard[i].tolist()
        out.append(
            {
                "shard": shard.prefix,
                "index": i,
                "num_tokens": len(ids),
                "token_ids": ids,
                "text": decode(ids) if decode else None,
            }
        )
    return out


def _print_summary(report: dict, path: str | None) -> None:
    lines = [
        "=" * 80,
        "VALIDATION SUMMARY",
        "=" * 80,
        f"data root               : {report.get('data_root')}",
        f"shards validated        : {report.get('shard_count')}",
        f"vocab_size              : {report.get('vocab_size')}",
        f"bos_id / eos_id         : {report.get('bos_id')} / {report.get('eos_id')}",
        f"total documents checked : {report['total_checked']:,}",
        f"total tokens checked    : {report['total_tokens_checked']:,}",
        f"documents with BOS first: {report['total_bos_at_start']:,}",
        f"documents with EOS last : {report['total_eos_at_end']:,}",
        f"missing BOS at first    : {report['total_missing_bos_at_start']:,}",
        f"missing EOS at last     : {report['total_missing_eos_at_end']:,}",
        f"total failures          : {report['total_failed']:,}",
        f"mode                    : {report.get('mode')}",
        f"report                  : {path}",
    ]
    for rec in report["failures"][:20]:
        lines.append(
            f"  FAIL {rec['shard_prefix']}#{rec['local_index']} ({rec['num_tokens']} tokens): {rec['reasons']}"
        )
    for sample in report.get("decode_samples", [])[:10]:
        lines.append(f"  sample {sample['shard_prefix']}#{sample['local_index']}: {sample['text'][:200]!r}")
    lines += ["=" * 80, f"RESULT: {'PASS' if report['passed'] else 'FAIL'}"]
    sys.stdout.write("\n".join(lines) + "\n")


def main(argv: list[str] | None = None) -> int:
    """Command line entry point; exit code 0 = every document passed, 1 = failures, 2 = bad arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output", default=None, help="report folder (default: <data-root>/_validation)")
    parser.add_argument("--vocab-size", type=int, default=256000)
    parser.add_argument("--bos-id", type=int, default=1)
    parser.add_argument("--eos-id", type=int, default=2)
    parser.add_argument("--tokenizer", default=None, help=".model or tokenizer.json (decode checks / samples)")
    parser.add_argument("--decode-rate", type=float, default=0.0)
    parser.add_argument("--num-decode-samples", type=int, default=0)
    parser.add_argument("--decode-sample-seed", type=int, default=42)
    parser.add_argument("--chunk-size", type=int, default=500_000)
    parser.add_argument("--max-docs-per-shard", type=int, default=None)
    parser.add_argument("--max-failures", type=int, default=200)
    parser.add_argument("--shard-prefix", default=None)
    parser.add_argument("--no-follow-symlinks", action="store_true")
    parser.add_argument("--tasks", type=int, default=None, help="datatrove tasks (default: min(chunks, 64))")
    parser.add_argument("--workers", type=int, default=-1)
    parser.add_argument("--node-rank", type=int, default=int(os.environ.get("SLURM_PROCID", 0)))
    parser.add_argument("--node-count", type=int, default=int(os.environ.get("SLURM_NTASKS", 1)))
    parser.add_argument("--merge-only", action="store_true", help="only merge existing per-rank reports")
    parser.add_argument("--inspect", type=int, default=0, metavar="N", help="print N random documents and exit")
    args = parser.parse_args(argv)
    if args.inspect:
        for sample in inspect_samples(args.data_root, args.tokenizer, args.inspect, args.decode_sample_seed):
            sys.stdout.write(json.dumps(sample, ensure_ascii=False) + "\n")
        return 0
    output = args.output or os.path.join(args.data_root, "_validation")
    report_path = os.path.join(output, "validation_failures.json")
    if not args.merge_only:
        try:
            step = MegatronShardValidator(
                args.data_root,
                output,
                args.vocab_size,
                args.bos_id,
                args.eos_id,
                args.tokenizer,
                args.decode_rate,
                args.num_decode_samples,
                args.decode_sample_seed,
                chunk_size=args.chunk_size,
                max_docs_per_shard=args.max_docs_per_shard,
                max_failures=args.max_failures,
                shard_prefix=args.shard_prefix,
                follow_symlinks=not args.no_follow_symlinks,
            )
        except (ValueError, OSError) as e:
            sys.stderr.write(f"error: {e}\n")
            return 2
        from datatrove.pipeline.tokens.megatron_combine import run_step_on_node

        tasks = args.tasks or max(1, min(len(step.chunks), 64))
        code = run_step_on_node(
            step,
            tasks,
            args.workers,
            os.path.join(output, "_datatrove_logs"),
            output,
            args.node_rank,
            args.node_count,
            "validate",
            fresh=True,  # validation always runs again
        )
        if code or args.node_count > 1:
            if args.node_count > 1:
                sys.stdout.write(f"node {args.node_rank} done; merge with --merge-only once every node finished\n")
            return code
    report = merge_validation_reports(sorted(glob.glob(os.path.join(output, "reports", "*.json"))), report_path)
    _print_summary(report, report_path)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
