"""Combine Megatron ``.bin/.idx`` shards into fewer, larger ones, driven by the combiner YAML config.

Port of ``final/combiner/combine_idxbin_from_config.py`` (+ ``utils/merge_datasets.py``) to datatrove: same
config format, same discovery, ordering, grouping and output names, and byte-identical merged files (the merge is
Megatron-Core's ``IndexedDatasetBuilder.add_index`` + ``finalize``, done natively and streamed). No Megatron code,
no subprocess and no symlink staging.

Config (each leaf ``name`` / ``topic`` / ``quality`` with ``paths`` becomes one output category)::

    data:
      sources:
      - name: yt_subs
        quality:
        - name: high
          paths: [/data/idxbin/yt_subs/high/*]
        - name: low
          paths: [/data/idxbin/yt_subs/low/*]

Output per category: ``<output_root>/<name>/<topic>/<quality>/merged_<category>_NNNNNN.{bin,idx}`` plus
``.uuids.jsonl`` (from the inputs' ``.uuids.txt``), ``.metadata.jsonl`` and ``.manifest.json``; and
``<output_root>/combine_plan.json``. Without ``target_size`` each category becomes one shard; with it, whole input
shards are packed in order until the next one would go over the limit (inputs are never split). A group with a
single input is copied.

Command line::

    python -m datatrove.pipeline.tokens.megatron_combine --data-config combine.yaml --output-root OUT \
        [--target-size 16GB] [--dry-run] [--overwrite] [--tasks N --workers W] [--node-rank R --node-count C]

Local filesystems only (like the original).
"""

import argparse
import glob
import heapq
import json
import os
import re
import shutil
import struct
import sys
import time
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from datatrove.data import DocumentsPipeline
from datatrove.pipeline.base import PipelineStep
from datatrove.pipeline.tokens.megatron_tokenizer import _INDEX_HEADER, parse_size
from datatrove.utils.logging import logger


# Megatron-Core DType codes -> item size in bytes
_DTYPE_SIZES = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 8, 7: 4, 8: 2}
_COPY_BLOCK = 64 * 1024 * 1024
_PARTIAL = ".partial"  # suffix of files still being written; renamed away when complete
_OUTPUT_SUFFIXES = (".bin", ".idx", ".uuids.jsonl", ".metadata.jsonl", ".manifest.json")


def safe_name(value: str) -> str:
    """Category name as the combiner writes it: runs of other characters become ``_``, then ``._-`` are stripped."""
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._-")
    return safe or "dataset"


def iter_config_leaves(config: dict) -> Iterable[tuple[tuple[str, ...], list[str]]]:
    """Yield ``(category parts, path globs)`` for every leaf with ``paths`` in a combiner config.

    Args:
        config: the parsed YAML (``data.sources`` or ``sources`` at the top).

    Raises:
        ValueError: if the config shape is wrong.
    """
    roots = config.get("data", {}).get("sources", config.get("sources", []))
    if not isinstance(roots, list):
        raise ValueError("Expected data.sources to be a list")

    def walk(node: Any, source: str | None, topic: str | None, quality: str | None, role: str):
        if not isinstance(node, dict):
            return
        name = node.get("name")
        safe = safe_name(str(name)) if name is not None else None
        if role == "source" and safe is not None:
            source = safe
        elif role == "quality" and safe is not None:
            quality = safe
        elif safe is not None:
            topic = safe
        current = tuple(part for part in (source, topic, quality) if part)
        if not current:
            raise ValueError("A paths leaf must be under a named source, topic, or quality")
        paths = node.get("paths")
        if paths is not None:
            if not isinstance(paths, list) or not all(isinstance(p, str) for p in paths):
                raise ValueError(f"Expected paths for {'/'.join(current)} to be a list of strings")
            yield current, paths
        for key, child_role in (
            ("topics", "topic"),
            ("quality", "quality"),
            ("sources", "source"),
            ("children", "topic"),
        ):
            children = node.get(key, [])
            if children is None:
                continue
            if not isinstance(children, list):
                raise ValueError(f"Expected {key} for {'/'.join(current)} to be a list")
            for child in children:
                yield from walk(child, source, topic, quality, child_role)

    for root in roots:
        yield from walk(root, None, None, None, "source")


def bin_pattern_from_pattern(pattern: str) -> str:
    """Turn a config path (glob, folder, prefix, ``.bin`` or ``.idx``) into a glob that matches ``.bin`` files."""
    expanded = os.path.expanduser(pattern)
    if Path(expanded).is_dir():
        return str(Path(expanded) / "*.bin")
    if expanded.endswith(".idx"):
        return expanded[:-4] + ".bin"
    if expanded.endswith(".bin"):
        return expanded
    if expanded.endswith("*"):
        return expanded + ".bin"
    if Path(expanded + ".bin").is_file():
        return expanded + ".bin"
    return expanded


@dataclass(frozen=True)
class SourceShard:
    """One input ``.bin/.idx`` pair."""

    category: tuple[str, ...]
    prefix: str
    bin_path: str
    idx_path: str
    bin_bytes: int
    idx_bytes: int
    uuid_path: str | None
    jsonl_paths: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class MergeTask:
    """One output shard: which inputs go into it."""

    task_id: int
    category: tuple[str, ...]
    output_prefix: str
    source_prefixes: tuple[SourceShard, ...]
    total_bin_bytes: int
    total_idx_bytes: int


def _source_shard(category: tuple[str, ...], prefix: Path) -> SourceShard | None:
    bin_path, idx_path = Path(f"{prefix}.bin"), Path(f"{prefix}.idx")
    if not bin_path.is_file() or not idx_path.is_file():
        logger.warning(f"skipping incomplete prefix {prefix}: expected .bin and .idx")
        return None
    uuid_path = Path(f"{prefix}.uuids.txt")
    jsonl = tuple(
        sorted(str(p) for p in prefix.parent.glob("*.jsonl") if p.is_file() and p.name.startswith(prefix.name))
    )
    return SourceShard(
        category=category,
        prefix=str(prefix),
        bin_path=str(bin_path),
        idx_path=str(idx_path),
        bin_bytes=bin_path.stat().st_size,
        idx_bytes=idx_path.stat().st_size,
        uuid_path=str(uuid_path) if uuid_path.is_file() else None,
        jsonl_paths=jsonl,
    )


def discover_sources(config: dict) -> dict[tuple[str, ...], list[SourceShard]]:
    """Find the complete ``.bin/.idx`` pairs of every category, de-duplicated and sorted by path.

    Args:
        config: the parsed combiner YAML.
    """
    category_sources: dict[tuple[str, ...], dict[str, SourceShard]] = {}
    for category, patterns in iter_config_leaves(config):
        prefixes: dict[str, Path] = {}
        for pattern in patterns:
            for match in glob.iglob(bin_pattern_from_pattern(pattern), recursive=True):
                path = Path(match)
                if path.is_file():
                    prefixes[str(path.with_suffix(""))] = path.with_suffix("")
        found = category_sources.setdefault(category, {})
        for key in sorted(prefixes):
            source = _source_shard(category, prefixes[key])
            if source is not None:
                found[source.prefix] = source
        logger.info(f"[discover] {'/'.join(category)}: {len(found)} shard(s)")
    return {cat: [found[k] for k in sorted(found)] for cat, found in category_sources.items() if found}


def group_sources(sources: list[SourceShard], target_bytes: int | None) -> list[list[SourceShard]]:
    """Group sources in order: one group without a target, otherwise start a new group when the next source would
    push the group's ``.bin`` bytes past ``target_bytes``."""
    if not sources:
        return []
    if not target_bytes:
        return [sources]
    groups: list[list[SourceShard]] = []
    current: list[SourceShard] = []
    current_bytes = 0
    for source in sources:
        if current and current_bytes + source.bin_bytes > target_bytes:
            groups.append(current)
            current, current_bytes = [], 0
        current.append(source)
        current_bytes += source.bin_bytes
    if current:
        groups.append(current)
    return groups


def plan_from_sources(
    category_sources: dict[tuple[str, ...], list[SourceShard]],
    output_root: str,
    target_size: str | int | None = None,
    output_basename: str = "merged",
) -> list[MergeTask]:
    """Group each category's sources into merge tasks (deterministic: same sources give the same plan).

    Args:
        category_sources: the sources of each category, in order (`discover_sources`, `sources_from_manifests`).
        output_root: root folder of the merged shards.
        target_size: max ``.bin`` size per merged shard (``None`` = one shard per category).
        output_basename: basename of the merged shards.
    """
    target_bytes = parse_size(target_size)
    tasks: list[MergeTask] = []
    for category in sorted(category_sources):
        label = "_".join(category)
        for group_index, group in enumerate(group_sources(category_sources[category], target_bytes)):
            output_prefix = Path(output_root).joinpath(*category) / f"{output_basename}_{label}_{group_index:06d}"
            tasks.append(
                MergeTask(
                    task_id=len(tasks),
                    category=category,
                    output_prefix=str(output_prefix),
                    source_prefixes=tuple(group),
                    total_bin_bytes=sum(s.bin_bytes for s in group),
                    total_idx_bytes=sum(s.idx_bytes for s in group),
                )
            )
    return tasks


def assign_tasks(tasks: list[MergeTask], world_size: int) -> list[list[MergeTask]]:
    """Split the merge tasks between ``world_size`` ranks so each rank gets about the same number of bytes: largest
    task first, each to the rank with the fewest bytes so far (lowest rank on ties). Deterministic, so every rank
    computes the same split on its own. Each rank's tasks come largest first."""
    shares: list[list[MergeTask]] = [[] for _ in range(world_size)]
    loads = [(0, rank) for rank in range(world_size)]
    for task in sorted(tasks, key=lambda t: (-(t.total_bin_bytes + t.total_idx_bytes), t.task_id)):
        load, rank = heapq.heappop(loads)
        shares[rank].append(task)
        heapq.heappush(loads, (load + task.total_bin_bytes + task.total_idx_bytes, rank))
    return shares


def plan_combine(
    config: dict, output_root: str, target_size: str | int | None = None, output_basename: str = "merged"
) -> list[MergeTask]:
    """Build the merge tasks for a combiner config (deterministic: same config and files give the same plan).

    Args:
        config: the parsed combiner YAML.
        output_root: root folder of the merged shards.
        target_size: max ``.bin`` size per merged shard (``None`` = one shard per category).
        output_basename: basename of the merged shards.
    """
    return plan_from_sources(discover_sources(config), output_root, target_size, output_basename)


def idx_size(documents: int) -> int:
    """Size in bytes of the ``.idx`` of a shard with one sequence per document (header + lengths, pointers, doc
    indices)."""
    return 34 + 4 * documents + 8 * documents + 8 * (documents + 1)


def manifest_shards(idxbin_root: str) -> list[tuple[str, str, int | None, int | None, bool | None]]:
    """``(bucket, shard prefix, documents, .bin bytes, has .uuids.txt)`` of every shard the tokenizer's manifests
    list, in manifest (rank) order. The last three are ``None`` for manifests written before they were recorded."""
    root = os.path.abspath(idxbin_root)
    out = []
    for path in sorted(glob.glob(os.path.join(root, "manifests", "*.json"))):
        with open(path) as f:
            manifest = json.load(f)
        for bucket, entry in manifest["buckets"].items():
            documents, sizes = entry.get("shard_documents"), entry.get("shard_bin_bytes")
            for k, shard in enumerate(entry["shards"]):
                known = documents is not None and sizes is not None and "save_uuids" in manifest
                out.append(
                    (
                        bucket,
                        os.path.join(root, shard),
                        documents[k] if known else None,
                        sizes[k] if known else None,
                        manifest["save_uuids"] if known else None,
                    )
                )
    return out


def sources_from_manifests(idxbin_root: str, name: str | None = None) -> dict[tuple[str, ...], list[SourceShard]]:
    """The merge sources of a tokenizer output, from its manifests: one category ``<name>/<bucket>`` per bucket, the
    same as `discover_sources` on `config_from_idxbin`, but without scanning folders or files (sizes come from the
    manifests), and without shards the manifests do not list (e.g. leftovers of an earlier run).

    Args:
        idxbin_root: the tokenizer's output folder.
        name: source name (default: the folder name of ``idxbin_root``).
    """
    root = os.path.abspath(idxbin_root)
    name = safe_name(name or os.path.basename(root))
    found: dict[tuple[str, ...], dict[str, SourceShard]] = {}
    for bucket, prefix, documents, bin_bytes, has_uuids in manifest_shards(root):
        category = (name, safe_name(bucket))
        if documents is None:  # older manifest: read the sizes from the files
            source = _source_shard(category, Path(prefix))
            if source is None:
                continue
        else:
            source = SourceShard(
                category=category,
                prefix=prefix,
                bin_path=f"{prefix}.bin",
                idx_path=f"{prefix}.idx",
                bin_bytes=bin_bytes,
                idx_bytes=idx_size(documents),
                uuid_path=f"{prefix}.uuids.txt" if has_uuids else None,
            )
        found.setdefault(category, {})[source.prefix] = source
    return {cat: [shards[k] for k in sorted(shards)] for cat, shards in found.items() if shards}


def _read_idx_arrays(idx_path: str, multimodal: bool) -> tuple[int, np.ndarray, np.ndarray, np.ndarray | None]:
    with open(idx_path, "rb") as f:
        raw = f.read()
    if raw[:9] != _INDEX_HEADER or struct.unpack("<Q", raw[9:17])[0] != 1:
        raise ValueError(f"bad .idx header or version: {idx_path}")
    code = raw[17]
    n_seq, n_doc = struct.unpack("<QQ", raw[18:34])
    offset = 34
    lengths = np.frombuffer(raw, np.int32, n_seq, offset)
    offset += lengths.nbytes + n_seq * 8  # skip the pointers: they are recomputed
    doc_indices = np.frombuffer(raw, np.int64, n_doc, offset)
    offset += doc_indices.nbytes
    modes = np.frombuffer(raw, np.int8, n_seq, offset) if multimodal else None
    return code, lengths, doc_indices, modes


def _append_file(src: str, out_fd: int) -> None:
    """Append the file ``src`` at the current position of ``out_fd``, copying inside the kernel when it can
    (``copy_file_range``, else ``sendfile``: no trip through Python, and a server-side copy on some network file
    systems), else with reads and writes."""
    with open(src, "rb") as f:
        size, done = os.fstat(f.fileno()).st_size, 0
        for kernel_copy in (getattr(os, "copy_file_range", None), getattr(os, "sendfile", None)):
            if kernel_copy is None:
                continue
            try:
                while done < size:
                    if kernel_copy is os.sendfile:
                        n = os.sendfile(out_fd, f.fileno(), done, min(size - done, _COPY_BLOCK))
                    else:
                        n = kernel_copy(f.fileno(), out_fd, min(size - done, _COPY_BLOCK), done)
                    if n == 0:
                        break
                    done += n
            except OSError:  # not supported here (e.g. across file systems): carry on from ``done`` another way
                continue
            if done == size:
                return
        f.seek(done)
        while done < size:
            chunk = f.read(min(_COPY_BLOCK, size - done))
            if not chunk:
                raise ValueError(f"{src} got shorter while it was being copied")
            view = memoryview(chunk)
            while view:
                view = view[os.write(out_fd, view) :]
            done += len(chunk)


def merge_indexed_shards(prefixes: list[str], output_prefix: str, multimodal: bool = False) -> None:
    """Merge ``.bin/.idx`` shards into one, in the given order.

    Gives the same bytes as Megatron-Core's ``IndexedDatasetBuilder`` (``add_index`` for each input, then
    ``finalize``): ``.bin`` files are concatenated; the ``.idx`` holds all sequence lengths, pointers recomputed from
    them, and the document indices shifted by the sequences before them. Streams one input at a time.

    Crash-safe: both files are written as ``<output_prefix>.bin.partial`` / ``.idx.partial`` and renamed to their
    final names only once both are complete, so an interrupted merge never leaves a ``.bin`` or ``.idx`` behind.

    Args:
        prefixes: input shard paths without extension.
        output_prefix: output path without extension.
        multimodal: the inputs carry per-sequence modes.

    Raises:
        ValueError: if the inputs have different token dtypes or a bad ``.idx``.
    """
    if not prefixes:
        raise ValueError("nothing to merge")
    os.makedirs(os.path.dirname(output_prefix) or ".", exist_ok=True)
    meta = []
    for prefix in prefixes:
        code, lengths, doc_indices, _ = _read_idx_arrays(f"{prefix}.idx", multimodal)
        meta.append((code, len(lengths), len(doc_indices)))
    codes = {m[0] for m in meta}
    if len(codes) != 1:
        raise ValueError(f"cannot merge shards with different dtypes {sorted(codes)}")
    code = codes.pop()
    itemsize = _DTYPE_SIZES[code]
    bin_partial, idx_partial = f"{output_prefix}.bin{_PARTIAL}", f"{output_prefix}.idx{_PARTIAL}"
    with open(bin_partial, "wb", buffering=0) as out:
        for prefix in prefixes:
            _append_file(f"{prefix}.bin", out.fileno())
    total_seq = sum(m[1] for m in meta)
    total_doc = 1 + sum(m[2] - 1 for m in meta)
    with open(idx_partial, "wb") as out:
        out.write(_INDEX_HEADER)
        out.write(struct.pack("<Q", 1))
        out.write(struct.pack("<B", code))
        out.write(struct.pack("<Q", total_seq))
        out.write(struct.pack("<Q", total_doc))
        for prefix in prefixes:  # sequence lengths
            out.write(_read_idx_arrays(f"{prefix}.idx", False)[1].tobytes(order="C"))
        pointer = 0
        for prefix in prefixes:  # pointers, recomputed over all sequences
            lengths = _read_idx_arrays(f"{prefix}.idx", False)[1].astype(np.int64)
            starts = np.concatenate(([0], np.cumsum(lengths)[:-1])) * itemsize + pointer
            out.write(starts.astype(np.int64).tobytes(order="C"))
            pointer += int(lengths.sum()) * itemsize
        out.write(np.array([0], dtype=np.int64).tobytes())
        offset = 0
        for prefix in prefixes:  # document indices, shifted
            _, lengths, doc_indices, _ = _read_idx_arrays(f"{prefix}.idx", False)
            out.write((offset + doc_indices.astype(np.int64))[1:].tobytes(order="C"))
            offset += len(lengths)
        if multimodal:
            for prefix in prefixes:
                out.write(_read_idx_arrays(f"{prefix}.idx", True)[3].tobytes(order="C"))
    os.replace(bin_partial, f"{output_prefix}.bin")
    os.replace(idx_partial, f"{output_prefix}.idx")


def _copy_single_source(source: SourceShard, output_prefix: str, link: bool = False) -> None:
    """Copy one shard to ``output_prefix`` (via ``.partial`` files, renamed when both copies are complete).

    With ``link``, hard-link the files instead of copying them when the file system allows it (no bytes written,
    but the merged shard *is* the tokenizer's shard: rewriting one rewrites the other)."""
    for src, ext in ((source.bin_path, ".bin"), (source.idx_path, ".idx")):
        if link:
            try:
                os.link(src, f"{output_prefix}{ext}{_PARTIAL}")
                continue
            except OSError as e:  # e.g. another file system: copy
                logger.warning(f"cannot hard-link {src} ({e}); copying it")
        shutil.copy2(src, f"{output_prefix}{ext}{_PARTIAL}")
    for ext in (".bin", ".idx"):
        os.replace(f"{output_prefix}{ext}{_PARTIAL}", f"{output_prefix}{ext}")


def _output_complete(output_prefix: str) -> bool:
    """A merged shard is complete once its ``.manifest.json`` exists: it is written last, atomically."""
    return all(os.path.exists(f"{output_prefix}{ext}") for ext in (".bin", ".idx", ".manifest.json"))


def _remove_output(output_prefix: str) -> list[str]:
    """Delete every file of a merged shard, including ``.partial`` leftovers; returns the names removed."""
    removed = []
    for suffix in _OUTPUT_SUFFIXES:
        for path in (f"{output_prefix}{suffix}", f"{output_prefix}{suffix}{_PARTIAL}"):
            if os.path.exists(path):
                os.remove(path)
                removed.append(os.path.basename(path))
    return removed


def _write_sidecars(task: MergeTask, status: str, elapsed: float) -> dict:
    uuid_records = 0
    with open(f"{task.output_prefix}.uuids.jsonl", "w", encoding="utf-8") as out:
        for source_index, source in enumerate(task.source_prefixes):
            if source.uuid_path is None:
                continue
            with open(source.uuid_path, encoding="utf-8") as inp:
                for source_doc_index, line in enumerate(inp):
                    record = {
                        "doc_index": uuid_records,
                        "source_index": source_index,
                        "source_prefix": source.prefix,
                        "source_doc_index": source_doc_index,
                        "uuid": line.rstrip("\n"),
                    }
                    out.write(json.dumps(record, ensure_ascii=True) + "\n")
                    uuid_records += 1
    metadata_records = 0
    with open(f"{task.output_prefix}.metadata.jsonl", "w", encoding="utf-8") as out:
        for source_index, source in enumerate(task.source_prefixes):
            record = {
                "kind": "source_shard",
                "source_index": source_index,
                "source_prefix": source.prefix,
                "source_bin_path": source.bin_path,
                "source_idx_path": source.idx_path,
                "source_bin_bytes": source.bin_bytes,
                "source_idx_bytes": source.idx_bytes,
                "source_uuid_path": source.uuid_path,
                "source_jsonl_paths": list(source.jsonl_paths),
            }
            out.write(json.dumps(record, ensure_ascii=True) + "\n")
            metadata_records += 1
            for jsonl_path in source.jsonl_paths:
                with open(jsonl_path, encoding="utf-8") as inp:
                    for line_index, line in enumerate(inp):
                        raw = line.rstrip("\n")
                        try:
                            payload, raw_payload = json.loads(raw), None
                        except json.JSONDecodeError:
                            payload, raw_payload = None, raw
                        record = {
                            "kind": "source_metadata",
                            "source_index": source_index,
                            "source_prefix": source.prefix,
                            "source_metadata_file": jsonl_path,
                            "source_metadata_line": line_index,
                            "metadata": payload,
                            "raw_metadata": raw_payload,
                        }
                        out.write(json.dumps(record, ensure_ascii=True) + "\n")
                        metadata_records += 1
        summary = {
            "kind": "combined_summary",
            "output_prefix": task.output_prefix,
            "category": list(task.category),
            "source_count": len(task.source_prefixes),
            "source_bin_bytes": task.total_bin_bytes,
            "source_idx_bytes": task.total_idx_bytes,
            "uuid_records": uuid_records,
        }
        out.write(json.dumps(summary, ensure_ascii=True) + "\n")
        metadata_records += 1
    result = {
        "task_id": task.task_id,
        "category": list(task.category),
        "output_prefix": task.output_prefix,
        "source_count": len(task.source_prefixes),
        "total_bin_bytes": task.total_bin_bytes,
        "total_idx_bytes": task.total_idx_bytes,
        "elapsed_sec": elapsed,
        "status": status,
        "error": None,
    }
    manifest = {
        "task": asdict(task),
        "result": result,
        "uuid_records": uuid_records,
        "metadata_records": metadata_records,
        "output_bin_bytes": os.path.getsize(f"{task.output_prefix}.bin"),
        "output_idx_bytes": os.path.getsize(f"{task.output_prefix}.idx"),
    }
    manifest_path = f"{task.output_prefix}.manifest.json"
    with open(f"{manifest_path}{_PARTIAL}", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(f"{manifest_path}{_PARTIAL}", manifest_path)  # written last: marks the merged shard complete
    return result


def run_merge_task(
    task: MergeTask,
    overwrite: bool = False,
    dry_run: bool = False,
    multimodal: bool = False,
    link_single_source: bool = False,
) -> dict:
    """Run one merge task; returns its result record (``status``: ok, copied_single_source, skipped_existing,
    dry_run or error). ``link_single_source``: hard-link a task's only source instead of copying it."""
    started = time.perf_counter()
    base = {
        "task_id": task.task_id,
        "category": list(task.category),
        "output_prefix": task.output_prefix,
        "source_count": len(task.source_prefixes),
        "total_bin_bytes": task.total_bin_bytes,
        "total_idx_bytes": task.total_idx_bytes,
        "error": None,
    }
    if _output_complete(task.output_prefix) and not overwrite:
        logger.info(f"[task skip] {task.task_id}: output exists: {task.output_prefix}")
        return base | {"status": "skipped_existing", "elapsed_sec": time.perf_counter() - started}
    if dry_run:
        return base | {"status": "dry_run", "elapsed_sec": time.perf_counter() - started}
    removed = _remove_output(task.output_prefix)  # old output (overwrite) or leftovers of an interrupted merge
    if removed and not overwrite:
        logger.warning(f"[task redo] {task.task_id}: incomplete output from an interrupted run removed: {removed}")
    try:
        os.makedirs(os.path.dirname(task.output_prefix), exist_ok=True)
        if len(task.source_prefixes) == 1:
            _copy_single_source(task.source_prefixes[0], task.output_prefix, link_single_source)
            status = "copied_single_source"
        else:
            merge_indexed_shards([s.prefix for s in task.source_prefixes], task.output_prefix, multimodal)
            status = "ok"
        return _write_sidecars(task, status, time.perf_counter() - started)
    except Exception as e:
        logger.error(f"[task error] {task.task_id}: {e!r}")
        _remove_output(task.output_prefix)  # never leave a half-written merged shard behind
        return base | {"status": "error", "error": repr(e), "elapsed_sec": time.perf_counter() - started}


def write_plan(path: str, tasks: list[MergeTask], data_config: str | None, target_size: str | int | None) -> None:
    """Write ``combine_plan.json`` (same fields as the original combiner, minus the staging folder)."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    plan = {
        "data_config": data_config,
        "output_root": os.path.dirname(path),
        "target_combined_size": target_size,
        "target_combined_bytes": parse_size(target_size),
        "one_shard_per_category": not parse_size(target_size),
        "task_count": len(tasks),
        "tasks": [asdict(task) for task in tasks],
    }
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(plan, f, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp, path)


class MegatronShardMerger(PipelineStep):
    """Datatrove step that runs the merge tasks of a combiner config, split between the ranks by size
    (`assign_tasks`).

    By default the plan is built when the step is created (on the machine that launches the run), so ``len(step.tasks)``
    is known and can be used as the number of datatrove tasks. With ``lazy=True`` the plan is built when the step runs
    instead (each rank builds the same plan from the files on disk), so the step can be submitted before the shards
    exist, e.g. as a Slurm job that waits for the tokenizer; any number of datatrove tasks works.

    Args:
        data_config: the combiner config, as a dict or a YAML path. ``None``: generated from ``idxbin_root``
            (`config_from_idxbin`) when the plan is built.
        output_root: root folder of the merged shards (``combine_plan.json`` and ``combine_results/`` go here).
        target_size: max ``.bin`` size per merged shard (``None`` = one shard per category).
        output_basename: basename of the merged shards.
        overwrite: replace existing merged shards (otherwise they are skipped).
        dry_run: only plan.
        multimodal: the inputs carry per-sequence modes.
        lazy: build the plan when the step runs.
        idxbin_root: tokenizer output to generate the config from (with ``data_config=None``).
        name: source name of the generated config (default: the ``idxbin_root`` folder name).
        link_single_source: hard-link (not copy) the input of a merged shard that has only one input. Saves the
            copy, but the two names then share the same file: re-running the tokenizer into the same folder also
            changes the merged shard.
    """

    name = "🧩 Megatron shard merger"
    type = "🔢 - TOKENIZER"

    def __init__(
        self,
        data_config: dict | str | None,
        output_root: str,
        target_size: str | int | None = None,
        output_basename: str = "merged",
        overwrite: bool = False,
        dry_run: bool = False,
        multimodal: bool = False,
        lazy: bool = False,
        idxbin_root: str | None = None,
        name: str | None = None,
        link_single_source: bool = False,
    ):
        super().__init__()
        if data_config is None and idxbin_root is None:
            raise ValueError("give data_config or idxbin_root")
        parse_size(target_size)
        self.data_config_path = data_config if isinstance(data_config, str) else None
        if isinstance(data_config, str):
            import yaml

            with open(data_config) as f:
                data_config = yaml.safe_load(f)
        if data_config is not None and not isinstance(data_config, dict):
            raise ValueError("data_config must be a mapping")
        self.data_config = data_config
        self.idxbin_root = idxbin_root
        self.source_name = name
        self.output_root = str(output_root)
        self.target_size = target_size
        self.output_basename = output_basename
        self.overwrite = overwrite
        self.dry_run = dry_run
        self.multimodal = multimodal
        self.lazy = lazy
        self.link_single_source = link_single_source
        self._tasks: list[MergeTask] | None = None
        if not lazy:
            self._tasks = self.plan(write=True)

    def plan(self, write: bool = False) -> list[MergeTask]:
        """Build the merge tasks from the files on disk (and write ``combine_plan.json`` if ``write``)."""
        if self.data_config is not None:
            sources = discover_sources(self.data_config)
        elif glob.glob(os.path.join(self.idxbin_root, "manifests", "*.json")):
            sources = sources_from_manifests(self.idxbin_root, self.source_name)  # no folder scan
        else:
            sources = discover_sources(config_from_idxbin(self.idxbin_root, self.source_name))
        tasks = plan_from_sources(sources, self.output_root, self.target_size, self.output_basename)
        if write:
            write_plan(
                os.path.join(self.output_root, "combine_plan.json"), tasks, self.data_config_path, self.target_size
            )
            logger.info(f"combine plan: {len(tasks)} merge task(s) -> {self.output_root}/combine_plan.json")
        return tasks

    @property
    def tasks(self) -> list[MergeTask]:
        """The merge tasks (built now if the step is lazy and has not run yet)."""
        if self._tasks is None:
            self._tasks = self.plan()
        return self._tasks

    def run(self, data: DocumentsPipeline = None, rank: int = 0, world_size: int = 1) -> DocumentsPipeline:
        """Run this rank's merge tasks and write ``combine_results/<rank>.json``.

        Raises:
            RuntimeError: if any of this rank's tasks failed.
        """
        if self.lazy:
            self._tasks = self.plan(write=rank == 0)
        results = []
        for task in assign_tasks(self.tasks, world_size)[rank]:
            with self.track_time(unit="task"):
                result = run_merge_task(task, self.overwrite, self.dry_run, self.multimodal, self.link_single_source)
            results.append(result)
            self.stat_update(result["status"])
            self.stat_update("input_bin_bytes", value=task.total_bin_bytes)
        os.makedirs(os.path.join(self.output_root, "combine_results"), exist_ok=True)
        report = {"rank": rank, "world_size": world_size, "plan_tasks": len(self.tasks), "results": results}
        with open(os.path.join(self.output_root, "combine_results", f"{rank:05d}.json"), "w") as f:
            json.dump(report, f, indent=2, sort_keys=True)
        errors = [r for r in results if r["status"] == "error"]
        if errors:
            raise RuntimeError(f"{len(errors)} merge task(s) failed: {[e['error'] for e in errors]}")


def combine_results(output_root: str) -> dict:
    """Totals over ``combine_results/*.json`` of one run (the ``world_size`` of the newest report): tasks per status,
    merged shards, ``.bin`` bytes, errors, and ``complete`` (every rank reported and every planned task ran)."""
    loaded = []
    for path in sorted(glob.glob(os.path.join(output_root, "combine_results", "*.json"))):
        with open(path) as f:
            loaded.append((os.path.getmtime(path), json.load(f)))
    world = max(loaded, key=lambda x: x[0])[1]["world_size"] if loaded else 0
    by_rank = {r["rank"]: r for _, r in loaded if r.get("world_size") == world}
    results = [result for report in by_rank.values() for result in report["results"]]
    planned = {report["plan_tasks"] for report in by_rank.values()}
    # the merged shards of this run's plan (not other .bin files that may sit in the folder)
    shards = sorted(
        f"{r['output_prefix']}.bin"
        for r in results
        if r["status"] in ("ok", "copied_single_source", "skipped_existing")
        and os.path.exists(f"{r['output_prefix']}.bin")
    )
    statuses: dict[str, int] = {}
    for r in results:
        statuses[r["status"]] = statuses.get(r["status"], 0) + 1
    return {
        "output_root": output_root,
        "tasks": len(results),
        "statuses": statuses,
        "merged_shards": len(shards),
        "bin_bytes": sum(os.path.getsize(s) for s in shards),
        "errors": [r for r in results if r["status"] == "error"],
        "complete": bool(by_rank) and sorted(by_rank) == list(range(world)) and planned == {len(results)},
    }


def config_from_idxbin(idxbin_root: str, name: str | None = None) -> dict:
    """Combiner config with one category per folder of ``idxbin_root`` that holds ``.bin`` files (what
    ``run_idxbin_pipeline.slurm`` generates): ``<name>/<bucket>`` for a ``<root>/<bucket>/`` layout.

    Args:
        idxbin_root: the tokenizer's output folder.
        name: source name (default: the folder name of ``idxbin_root``).
    """
    root = os.path.abspath(idxbin_root)
    name = name or os.path.basename(root)
    leaves = []
    for dirpath, _, files in os.walk(root):
        if any(f.endswith(".bin") for f in files):
            rel = os.path.relpath(dirpath, root)
            parts = [name] if rel == "." else rel.split(os.sep)
            if len(parts) == 1 and rel != ".":
                parts = [name, parts[0]]
            leaves.append((parts, dirpath))
    tree: dict[str, dict[str | None, list[tuple[str | None, str]]]] = {}
    for parts, folder in sorted(leaves):
        source, quality = parts[0], parts[-1] if len(parts) > 1 else None
        topic = "_".join(parts[1:-1]) if len(parts) > 2 else None
        tree.setdefault(source, {}).setdefault(topic, []).append((quality, folder))

    def node(quals: list[tuple[str | None, str]]) -> dict:
        out: dict[str, Any] = {}
        plain = [folder + "/*" for quality, folder in quals if quality is None]
        if plain:
            out["paths"] = plain
        named = [{"name": quality, "paths": [folder + "/*"]} for quality, folder in quals if quality is not None]
        if named:
            out["quality"] = named
        return out

    sources = []
    for source, topics in tree.items():
        entry = {"name": source} | (node(topics[None]) if None in topics else {})
        named_topics = [{"name": t} | node(q) for t, q in topics.items() if t is not None]
        if named_topics:
            entry["topics"] = named_topics
        sources.append(entry)
    return {"data": {"sources": sources}}


def main(argv: list[str] | None = None) -> int:
    """Command line entry point; exit code 0 when every merge task succeeded."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-config", required=True, help="combiner YAML (data.sources ... paths)")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--target-size", default=None, help="max .bin per merged shard, e.g. 16GB (default: one)")
    parser.add_argument("--output-basename", default="merged")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="write combine_plan.json only")
    parser.add_argument("--multimodal", action="store_true")
    parser.add_argument(
        "--link-single-source", action="store_true", help="hard-link (not copy) a merged shard's only input"
    )
    parser.add_argument("--tasks", type=int, default=None, help="datatrove tasks (default: number of merge tasks)")
    parser.add_argument("--workers", type=int, default=-1)
    parser.add_argument("--logging-dir", default=None, help="default: <output-root>/_datatrove_logs")
    parser.add_argument("--node-rank", type=int, default=int(os.environ.get("SLURM_PROCID", 0)))
    parser.add_argument("--node-count", type=int, default=int(os.environ.get("SLURM_NTASKS", 1)))
    args = parser.parse_args(argv)
    try:
        step = MegatronShardMerger(
            args.data_config,
            args.output_root,
            args.target_size,
            args.output_basename,
            args.overwrite,
            args.dry_run,
            args.multimodal,
            link_single_source=args.link_single_source,
        )
    except (ValueError, OSError) as e:
        sys.stderr.write(f"config error: {e}\n")
        return 2
    for task in step.tasks:
        sys.stdout.write(
            f"  task {task.task_id}: {'/'.join(task.category)} <- {len(task.source_prefixes)} shard(s), "
            f"{task.total_bin_bytes:,} bytes -> {task.output_prefix}\n"
        )
    if args.dry_run or not step.tasks:
        sys.stdout.write(f"plan: {len(step.tasks)} task(s), {args.output_root}/combine_plan.json\n")
        return 0
    return run_step_on_node(
        step,
        args.tasks or len(step.tasks),
        args.workers,
        args.logging_dir,
        args.output_root,
        args.node_rank,
        args.node_count,
        "combine",
        fresh=args.overwrite,  # otherwise datatrove skips the tasks it already completed
    )


def run_step_on_node(
    step: PipelineStep,
    tasks: int,
    workers: int,
    logging_dir: str | None,
    output_root: str,
    node_rank: int,
    node_count: int,
    label: str,
    fresh: bool = False,
) -> int:
    """Run ``step`` with a `LocalPipelineExecutor` for this node's share of ``tasks``; returns an exit code.

    With ``fresh``, this node's datatrove logs (and completion markers) are removed first, so every task runs again.
    """
    from datatrove.executor import LocalPipelineExecutor
    from datatrove.pipeline.tokens.megatron_config import node_task_range

    offset, local_tasks = node_task_range(tasks, node_rank, node_count)
    if local_tasks == 0:
        sys.stdout.write(f"node {node_rank}: no {label} tasks\n")
        return 0
    logs = logging_dir or os.path.join(output_root, f"_datatrove_logs_{label}")
    if node_count > 1:
        logs = os.path.join(logs, f"node_{node_rank:03d}")
    if fresh:
        shutil.rmtree(logs, ignore_errors=True)
    executor = LocalPipelineExecutor(
        pipeline=[step],
        tasks=tasks,
        workers=workers,
        logging_dir=logs,
        local_tasks=local_tasks,
        local_rank_offset=offset,
    )
    try:
        executor.run()
    except Exception as e:  # executor raises when a task failed
        sys.stderr.write(f"{label} failed: {e}\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
