"""Check the output of `MegatronTokenizer`: ``.bin/.idx`` shards, tokenized parquet, manifests and input row counts.

Checks (each is reported separately; ``passed`` is True only if all of them pass):
  - ``idx_format``          ``MMIDIDX`` header, version 1, dtype code matching the token size, document indices,
                            pointers consistent with the lengths, ``.bin`` size == sum(lengths) * token size
  - ``manifest_counts``     manifest documents/tokens == what the shards hold
  - ``bos_eos``             every document starts with BOS, ends with EOS and has neither inside
  - ``token_range``         every id is in ``[0, vocab_size)``
  - ``forbidden_ids``       no forbidden id (e.g. chat/special tokens) inside any document
  - ``uuids``               ``.uuids.txt`` has one uuid per document and no uuid appears twice
  - ``parquet_matches_bin`` (if a parquet folder is given) same documents in the same order, ``.bin`` sequence ==
                            [BOS] + parquet tokens + [EOS], ``num_tokens`` == len(tokens), parquet rows == written
  - ``input_rows``          (if an input folder is given) input rows == documents written + documents skipped

Everything is streamed shard by shard, so memory use does not grow with the size of the data.

Command line::

    python -m datatrove.pipeline.tokens.megatron_verify --idxbin OUT --parquet PQ [--input IN] [--out result.json]
"""

import argparse
import json
import struct
import sys
from collections.abc import Iterable, Iterator

import numpy as np

from datatrove.io import DataFolder, DataFolderLike, get_datafolder
from datatrove.pipeline.tokens.megatron_tokenizer import _INDEX_HEADER


_MAX_PROBLEMS = 50
_READ_CHUNK_DOCS = 4096


def read_idx(folder: DataFolder, prefix: str) -> dict:
    """Read a Megatron ``.idx`` file.

    Args:
        folder: the folder holding the shard.
        prefix: the shard path without extension, relative to ``folder``.

    Returns:
        A dict with ``magic``, ``version``, ``dtype_code``, ``lengths`` (int32), ``pointers`` (int64) and
        ``document_indices`` (int64).
    """
    with folder.open(f"{prefix}.idx", "rb") as f:
        raw = f.read()
    magic, version, dtype_code = raw[:9], struct.unpack("<Q", raw[9:17])[0], raw[17]
    n_seq, n_doc = struct.unpack("<QQ", raw[18:34])
    offset = 34
    lengths = np.frombuffer(raw, np.int32, n_seq, offset)
    offset += lengths.nbytes
    pointers = np.frombuffer(raw, np.int64, n_seq, offset)
    offset += pointers.nbytes
    document_indices = np.frombuffer(raw, np.int64, n_doc, offset)
    return {
        "magic": magic,
        "version": version,
        "dtype_code": dtype_code,
        "lengths": lengths,
        "pointers": pointers,
        "document_indices": document_indices,
        "trailing_bytes": len(raw) - offset - document_indices.nbytes,
    }


def iter_bin_documents(folder: DataFolder, prefix: str, lengths: np.ndarray, token_size: int) -> Iterator[np.ndarray]:
    """Yield each document's tokens from a ``.bin`` file, reading it sequentially in chunks.

    Args:
        folder: the folder holding the shard.
        prefix: the shard path without extension, relative to ``folder``.
        lengths: the sequence lengths from the ``.idx``.
        token_size: 2 (uint16) or 4 (int32).
    """
    dtype = np.int32 if token_size == 4 else np.uint16
    with folder.open(f"{prefix}.bin", "rb") as f:
        for start in range(0, len(lengths), _READ_CHUNK_DOCS):
            chunk = lengths[start : start + _READ_CHUNK_DOCS]
            data = np.frombuffer(f.read(int(chunk.sum()) * token_size), dtype=dtype)
            ends = np.cumsum(chunk)
            for begin, end in zip(np.concatenate(([0], ends[:-1])), ends):
                yield data[begin:end]


def _iter_parquet_rows(folder: DataFolder, files: Iterable[str]) -> Iterator[tuple[str, list[int], int]]:
    import pyarrow.parquet as pq

    for name in files:
        with folder.open(name, "rb") as f:
            for batch in pq.ParquetFile(f).iter_batches(batch_size=2048, columns=["uuid", "tokens", "num_tokens"]):
                yield from zip(*(batch.column(c).to_pylist() for c in ("uuid", "tokens", "num_tokens")))


def _count_input_rows(folder: DataFolder, glob_pattern: str) -> int:
    import pyarrow.parquet as pq

    rows = 0
    for name in folder.list_files(glob_pattern=glob_pattern):
        with folder.open(name, "rb") as f:
            rows += pq.ParquetFile(f).metadata.num_rows
    return rows


class _Check:
    def __init__(self):
        self.failures = 0
        self.info: dict = {}

    def fail(self, problems: list[str], message: str) -> None:
        self.failures += 1
        if len(problems) < _MAX_PROBLEMS:
            problems.append(message)

    def result(self) -> dict:
        return {"ok": self.failures == 0, "failures": self.failures, **self.info}


def verify_megatron_output(
    idxbin: DataFolderLike,
    parquet: DataFolderLike | None = None,
    input_folder: DataFolderLike | None = None,
    input_glob: str = "**/*.parquet",
    forbidden_ids: Iterable[int] = (),
) -> dict:
    """Verify the output of `MegatronTokenizer`.

    Args:
        idxbin: the tokenizer's ``output_folder`` (with ``manifests/``).
        parquet: the tokenizer's ``parquet_folder``, to compare the parquet with the ``.bin`` (optional).
        input_folder: the text input, to check ``input rows == written + skipped`` (optional).
        input_glob: glob of the input files inside ``input_folder``.
        forbidden_ids: ids that must not appear inside any document (e.g. the tokenizer's special tokens).

    Returns:
        A dict with ``passed``, per-check results in ``checks``, ``totals``, ``buckets`` and the first ``problems``.
    """
    out = get_datafolder(idxbin)
    pq_folder = get_datafolder(parquet) if parquet else None
    forbidden = np.array(sorted(set(forbidden_ids)), dtype=np.int64)
    problems: list[str] = []
    checks = {
        name: _Check()
        for name in ("idx_format", "manifest_counts", "bos_eos", "token_range", "forbidden_ids", "uuids")
    }
    if pq_folder is not None:
        checks["parquet_matches_bin"] = _Check()

    manifests = [json.loads(out.read_text(m)) for m in out.list_files("manifests", glob_pattern="*.json")]
    if not manifests:
        checks["manifest_counts"].fail(problems, "no manifests found")
    totals = {"documents_written": 0, "documents_skipped": 0, "tokens_written": 0, "shards": 0}
    buckets: dict[str, dict] = {}
    seen_uuids: set[int] = set()
    documents_checked = 0

    for manifest in sorted(manifests, key=lambda m: m["rank"]):
        bos, eos, token_size, vocab_size = (manifest[k] for k in ("bos_id", "eos_id", "token_size", "vocab_size"))
        for bucket_name, entry in manifest["buckets"].items():
            bucket = buckets.setdefault(bucket_name, dict.fromkeys(totals, 0))
            for key in ("documents_written", "documents_skipped", "tokens_written"):
                bucket[key] += entry[key]
                totals[key] += entry[key]
            bucket["shards"] += len(entry["shards"])
            totals["shards"] += len(entry["shards"])
            parquet_rows = (
                _iter_parquet_rows(pq_folder, entry.get("parquet_files", [])) if pq_folder is not None else None
            )
            shard_docs = shard_tokens = 0
            for prefix in entry["shards"]:
                where = f"rank {manifest['rank']} {prefix}"
                idx = read_idx(out, prefix)
                lengths = idx["lengths"]
                expected_dtype = 4 if token_size == 4 else 8
                if idx["magic"] != _INDEX_HEADER or idx["version"] != 1 or idx["dtype_code"] != expected_dtype:
                    checks["idx_format"].fail(problems, f"{where}: bad header {idx['magic']!r} v{idx['version']}")
                if not np.array_equal(idx["document_indices"], np.arange(len(lengths) + 1)):
                    checks["idx_format"].fail(problems, f"{where}: document indices are not 0..n")
                if not np.array_equal(idx["pointers"], np.concatenate(([0], np.cumsum(lengths[:-1]))) * token_size):
                    checks["idx_format"].fail(problems, f"{where}: pointers do not match the lengths")
                if idx["trailing_bytes"]:
                    checks["idx_format"].fail(problems, f"{where}: {idx['trailing_bytes']} unexpected bytes")
                if out.size(f"{prefix}.bin") != int(lengths.sum()) * token_size:
                    checks["idx_format"].fail(problems, f"{where}: .bin size != sum(lengths) * {token_size}")
                    continue
                uuids = None
                if out.exists(f"{prefix}.uuids.txt"):
                    uuids = out.read_text(f"{prefix}.uuids.txt").splitlines()
                    if len(uuids) != len(lengths):
                        checks["uuids"].fail(problems, f"{where}: {len(uuids)} uuids for {len(lengths)} documents")
                        uuids = None
                elif pq_folder is not None:
                    checks["uuids"].fail(problems, f"{where}: missing .uuids.txt")
                shard_docs += len(lengths)
                shard_tokens += int(lengths.sum())
                for i, seq in enumerate(iter_bin_documents(out, prefix, lengths, token_size)):
                    documents_checked += 1
                    doc_where = f"{where} doc {i}"
                    inner = seq[1:-1]
                    if len(seq) < 3 or seq[0] != bos or seq[-1] != eos or (inner == bos).any() or (inner == eos).any():
                        checks["bos_eos"].fail(problems, f"{doc_where}: BOS/EOS wrong")
                    if len(seq) and (int(seq.min()) < 0 or int(seq.max()) >= vocab_size):
                        checks["token_range"].fail(problems, f"{doc_where}: id outside [0, {vocab_size})")
                    if forbidden.size and np.isin(inner, forbidden).any():
                        bad = sorted(set(inner[np.isin(inner, forbidden)].tolist()))[:5]
                        checks["forbidden_ids"].fail(problems, f"{doc_where}: forbidden ids {bad}")
                    uuid = uuids[i] if uuids is not None else None
                    if uuid is not None:
                        key = hash(uuid)
                        if key in seen_uuids:
                            checks["uuids"].fail(problems, f"{doc_where}: duplicate uuid {uuid}")
                        seen_uuids.add(key)
                    if parquet_rows is not None:
                        row = next(parquet_rows, None)
                        if row is None:
                            checks["parquet_matches_bin"].fail(problems, f"{doc_where}: no parquet row left")
                            parquet_rows = None
                            continue
                        row_uuid, tokens, num_tokens = row
                        if num_tokens != len(tokens):
                            checks["parquet_matches_bin"].fail(problems, f"{doc_where}: num_tokens != len(tokens)")
                        if uuid is not None and row_uuid != uuid:
                            checks["parquet_matches_bin"].fail(problems, f"{doc_where}: uuid {row_uuid} != {uuid}")
                        if len(seq) != len(tokens) + 2 or not np.array_equal(seq[1:-1], tokens):
                            checks["parquet_matches_bin"].fail(problems, f"{doc_where}: .bin != [BOS]+parquet+[EOS]")
            if parquet_rows is not None and next(parquet_rows, None) is not None:
                checks["parquet_matches_bin"].fail(
                    problems, f"rank {manifest['rank']} {bucket_name}: extra parquet rows"
                )
            if pq_folder is not None and entry.get("parquet_rows") != entry["documents_written"]:
                checks["parquet_matches_bin"].fail(
                    problems, f"rank {manifest['rank']} {bucket_name}: parquet_rows != documents_written"
                )
            if (shard_docs, shard_tokens) != (entry["documents_written"], entry["tokens_written"]):
                checks["manifest_counts"].fail(
                    problems,
                    f"rank {manifest['rank']} {bucket_name}: manifest {entry['documents_written']} docs / "
                    f"{entry['tokens_written']} tokens, shards hold {shard_docs} / {shard_tokens}",
                )

    if input_folder is not None:
        checks["input_rows"] = _Check()
        input_rows = _count_input_rows(get_datafolder(input_folder), input_glob)
        written_plus_skipped = totals["documents_written"] + totals["documents_skipped"]
        checks["input_rows"].info = {"input_rows": input_rows, "written_plus_skipped": written_plus_skipped}
        if input_rows != written_plus_skipped:
            checks["input_rows"].fail(problems, f"input rows {input_rows} != written + skipped {written_plus_skipped}")
    checks["bos_eos"].info = {"documents_checked": documents_checked}
    results = {name: check.result() for name, check in checks.items()}
    return {
        "passed": all(r["ok"] for r in results.values()),
        "checks": results,
        "totals": totals,
        "buckets": buckets,
        "problems": problems,
    }


def main(argv: list[str] | None = None) -> int:
    """Command line entry point; exit code 0 when every check passes."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--idxbin", required=True, help="MegatronTokenizer output_folder")
    parser.add_argument("--parquet", default=None, help="MegatronTokenizer parquet_folder")
    parser.add_argument("--input", default=None, help="text input folder (checks input rows == written + skipped)")
    parser.add_argument("--input-glob", default="**/*.parquet")
    parser.add_argument("--forbidden-ids-from", default=None, help="HF tokenizer.json: its added tokens are forbidden")
    parser.add_argument("--out", default=None, help="write the result as JSON here")
    args = parser.parse_args(argv)
    forbidden: set[int] = set()
    if args.forbidden_ids_from:
        with open(args.forbidden_ids_from) as f:
            forbidden = {token["id"] for token in json.load(f).get("added_tokens", [])}
    result = verify_megatron_output(args.idxbin, args.parquet, args.input, args.input_glob, forbidden)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)
    for name, check in result["checks"].items():
        details = {k: v for k, v in check.items() if k != "ok"}
        sys.stdout.write(f"  {name:22s} {'OK' if check['ok'] else 'FAIL'}  {json.dumps(details)}\n")
    for problem in result["problems"][:10]:
        sys.stdout.write(f"  problem: {problem}\n")
    sys.stdout.write(f"RESULT: {'PASS' if result['passed'] else 'FAIL'}\n")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
