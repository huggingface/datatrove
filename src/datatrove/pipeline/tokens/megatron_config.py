"""YAML config for `MegatronTokenizer`: text parquet -> Megatron ``.bin/.idx`` (+ tokenized parquet).

Example config (every key except ``input.path``, ``output.idxbin`` and ``tokenizer.path`` has a default)::

    input:
      path: /data/text/<topic>          # parquet with uuid, text, quality_label
      glob: "**/*.parquet"
      text_key: text
      id_key: uuid
      quality_key: quality_label        # null = no high/low split
      limit: -1
    output:
      idxbin: /data/idxbin/<topic>
      parquet: /data/tokenized/<topic>  # null = do not write the tokenized parquet
      logging_dir: null                 # default <idxbin>/_datatrove_logs
    tokenizer:
      path: /models/eka_hf_tokenizer/tokenizer.json   # or a SentencePiece .model
      backend: auto                     # auto | huggingface | sentencepiece
      vocab_size: 256000
      bos_id: 1
      eos_id: 2
      bos_token: <BOS>                  # HF only: must have id bos_id (null = no check)
      eos_token: <EOS>
      protect_special_tokens: true      # HF only: <EOS>, <user>, ... inside the text stay plain text
      sha256: null                      # pin the exact tokenizer file
    sharding:
      target_shard_size: 20GB           # null / 0 = one shard per task and bucket
      parquet_rows_per_file: 10000
      parquet_row_group_size: 2048
      save_uuids: true
    filter:
      min_tokens: 3                     # including BOS/EOS
    run:
      tasks: 1                          # keep it the same to resume a run
      workers: -1
      spm_threads: -1
      batch_size: 1000

Run it::

    python -m datatrove.pipeline.tokens.megatron_config --config tokenize.yaml [--set run.tasks=64 ...]

Multi-node: start one copy per node (e.g. ``srun --ntasks-per-node=1``); each copy runs its share of the tasks,
taken from ``SLURM_PROCID`` / ``SLURM_NTASKS`` (or ``--node-rank`` / ``--node-count``).
"""

import argparse
import dataclasses
import os
import sys
import types
import typing
from dataclasses import dataclass, field
from typing import Any

import yaml

from datatrove.pipeline.tokens.megatron_tokenizer import (
    TOKENIZER_BACKENDS,
    EmptyTextAdapter,
    MegatronTokenizer,
    parse_size,
)


@dataclass
class InputConfig:
    """Where the text comes from.

    Attributes:
        path: folder with the text parquet files.
        glob: files to read inside ``path``.
        text_key: text column.
        id_key: document id column.
        quality_key: column used for the high/low split (``None`` = no split).
        limit: max documents per task (-1 = all; for testing).
    """

    path: str
    glob: str = "**/*.parquet"
    text_key: str = "text"
    id_key: str = "uuid"
    quality_key: str | None = "quality_label"
    limit: int = -1


@dataclass
class OutputConfig:
    """Where the output goes.

    Attributes:
        idxbin: folder for the ``.bin/.idx`` shards and manifests.
        parquet: folder for the tokenized parquet (``None`` = not written).
        logging_dir: datatrove logs, stats and completions (default ``<idxbin>/_datatrove_logs``).
    """

    idxbin: str
    parquet: str | None = None
    logging_dir: str | None = None


@dataclass
class TokenizerConfig:
    """Which tokenizer to use and what to check about it.

    Attributes:
        path: SentencePiece ``.model``, HF ``tokenizer.json`` or a HF hub name.
        backend: ``auto``, ``huggingface`` or ``sentencepiece``.
        vocab_size: expected vocab size (``None`` = no check).
        bos_id: BOS id written before each document.
        eos_id: EOS id written after each document.
        bos_token: HF only: token that must have id ``bos_id`` (``None`` = no check).
        eos_token: HF only: token that must have id ``eos_id`` (``None`` = no check).
        protect_special_tokens: HF only: special tokens inside the text are tokenized as plain text.
        sha256: expected sha256 of the tokenizer file (``None`` = no check).
    """

    path: str
    backend: str = "auto"
    vocab_size: int | None = 256000
    bos_id: int = 1
    eos_id: int = 2
    bos_token: str | None = "<BOS>"
    eos_token: str | None = "<EOS>"
    protect_special_tokens: bool = True
    sha256: str | None = None


@dataclass
class ShardingConfig:
    """How the output is split into files.

    Attributes:
        target_shard_size: max ``.bin`` size per shard (``None``/``0`` = one shard per task and bucket).
        parquet_rows_per_file: rows per tokenized parquet file.
        parquet_row_group_size: rows per parquet row group.
        save_uuids: write a ``.uuids.txt`` next to each shard.
    """

    target_shard_size: str | int | None = "20GB"
    parquet_rows_per_file: int = 10000
    parquet_row_group_size: int = 2048
    save_uuids: bool = True


@dataclass
class FilterConfig:
    """Which documents are skipped.

    Attributes:
        min_tokens: skip documents with fewer tokens than this, counting BOS and EOS.
    """

    min_tokens: int = 3


@dataclass
class RunConfig:
    """How the work is split.

    Attributes:
        tasks: total datatrove tasks (input files are split across them); keep it fixed to resume.
        workers: tasks run at the same time on each node (-1 = all local tasks).
        spm_threads: sentencepiece threads per worker (-1 = sentencepiece default).
        batch_size: texts encoded per tokenizer call.
    """

    tasks: int = 1
    workers: int = -1
    spm_threads: int = -1
    batch_size: int = 1000


@dataclass
class CombineConfig:
    """Optional step after tokenising: merge the ``.bin/.idx`` shards (`MegatronShardMerger`).

    Attributes:
        enabled: run the combiner.
        output: root of the merged shards (default ``<idxbin>_combined``).
        data_config: combiner YAML (default: one category per bucket folder of ``output.idxbin``).
        name: category name used for the generated config (default: the ``output.idxbin`` folder name).
        target_size: max ``.bin`` per merged shard (``None`` = one shard per category).
        overwrite: replace existing merged shards.
        workers: merge tasks at the same time (-1 = all).
    """

    enabled: bool = False
    output: str | None = None
    data_config: str | None = None
    name: str | None = None
    target_size: str | int | None = None
    overwrite: bool = False
    workers: int = -1


@dataclass
class ValidateConfig:
    """Step after tokenising (and combining): check every document (`MegatronShardValidator`) and the totals.

    Attributes:
        enabled: run the validator and the final checks.
        output: report folder (default ``<validated shards>/_validation``).
        decode_rate: fraction of documents decoded with the tokenizer as an extra check.
        num_decode_samples: random documents per task whose decoded text goes into the report.
        chunk_size: documents per chunk.
        max_docs_per_shard: only check the first N documents of each shard (smoke tests).
        tasks: datatrove tasks (default: number of chunks, at most 64).
        workers: tasks at the same time (-1 = all).
    """

    enabled: bool = True
    output: str | None = None
    decode_rate: float = 0.0
    num_decode_samples: int = 0
    chunk_size: int = 500_000
    max_docs_per_shard: int | None = None
    tasks: int | None = None
    workers: int = -1


@dataclass
class MegatronTokenizeConfig:
    """Full config for a `MegatronTokenizer` run (see the module docstring for the YAML layout)."""

    input: InputConfig
    output: OutputConfig
    tokenizer: TokenizerConfig
    sharding: ShardingConfig = field(default_factory=ShardingConfig)
    filter: FilterConfig = field(default_factory=FilterConfig)
    run: RunConfig = field(default_factory=RunConfig)
    combine: CombineConfig = field(default_factory=CombineConfig)
    validate: ValidateConfig = field(default_factory=ValidateConfig)


class ConfigError(ValueError):
    """Raised when a config file is missing keys, has unknown keys, wrong types or invalid values."""


def _type_ok(value: Any, hint: Any) -> bool:
    origin = typing.get_origin(hint)
    if origin in (typing.Union, types.UnionType):
        return any(_type_ok(value, arg) for arg in typing.get_args(hint))
    if hint is type(None):
        return value is None
    if hint is int:
        return isinstance(value, int) and not isinstance(value, bool)
    if hint is bool:
        return isinstance(value, bool)
    if hint is str:
        return isinstance(value, str)
    if hint is float:
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return isinstance(value, hint)


def _build(cls: type, data: Any, where: str) -> Any:
    if not isinstance(data, dict):
        raise ConfigError(f"{where or 'config'}: expected a mapping, got {type(data).__name__}")
    hints = typing.get_type_hints(cls)
    fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = sorted(set(data) - set(fields))
    if unknown:
        raise ConfigError(f"{where or 'config'}: unknown key(s) {unknown}; allowed: {sorted(fields)}")
    kwargs = {}
    for name, f in fields.items():
        key = f"{where}.{name}" if where else name
        if name not in data:
            if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING:
                raise ConfigError(f"missing required key {key}")
            continue
        hint = hints[name]
        if dataclasses.is_dataclass(hint):
            kwargs[name] = _build(hint, data[name] if data[name] is not None else {}, key)
        elif not _type_ok(data[name], hint):
            raise ConfigError(f"{key}: expected {hint}, got {data[name]!r}")
        else:
            kwargs[name] = data[name]
    return cls(**kwargs)


def _apply_override(data: dict, override: str) -> None:
    if "=" not in override:
        raise ConfigError(f"override {override!r} must look like section.key=value")
    dotted, raw = override.split("=", 1)
    parts = dotted.strip().split(".")
    target = data
    for part in parts[:-1]:
        target = target.setdefault(part, {})
        if not isinstance(target, dict):
            raise ConfigError(f"override {override!r}: {part} is not a section")
    target[parts[-1]] = yaml.safe_load(raw) if raw.strip() else None


def _is_local_path(path: str) -> bool:
    return "://" not in path


def validate_config(config: MegatronTokenizeConfig, check_paths: bool = True) -> None:
    """Check the values of a config (types are already checked when it is loaded).

    Args:
        config: the config to check.
        check_paths: also check that local input folders and tokenizer files exist.

    Raises:
        ConfigError: on the first invalid value.
    """
    tok, run, shard = config.tokenizer, config.run, config.sharding
    if tok.backend not in TOKENIZER_BACKENDS:
        raise ConfigError(f"tokenizer.backend must be one of {TOKENIZER_BACKENDS}, got {tok.backend!r}")
    if tok.bos_id == tok.eos_id:
        raise ConfigError(f"tokenizer.bos_id and tokenizer.eos_id must differ, both are {tok.bos_id}")
    if tok.bos_id < 0 or tok.eos_id < 0:
        raise ConfigError("tokenizer.bos_id and tokenizer.eos_id must be >= 0")
    if tok.vocab_size is not None and tok.vocab_size < 1:
        raise ConfigError(f"tokenizer.vocab_size must be >= 1, got {tok.vocab_size}")
    if tok.sha256 is not None and (
        len(tok.sha256) != 64 or any(c not in "0123456789abcdefABCDEF" for c in tok.sha256)
    ):
        raise ConfigError("tokenizer.sha256 must be 64 hex characters")
    try:
        parse_size(shard.target_shard_size)
    except ValueError as e:
        raise ConfigError(f"sharding.target_shard_size: {e}") from e
    for key, value, minimum in (
        ("sharding.parquet_rows_per_file", shard.parquet_rows_per_file, 1),
        ("sharding.parquet_row_group_size", shard.parquet_row_group_size, 1),
        ("filter.min_tokens", config.filter.min_tokens, 3),
        ("run.tasks", run.tasks, 1),
        ("run.batch_size", run.batch_size, 1),
    ):
        if value < minimum:
            raise ConfigError(f"{key} must be >= {minimum}, got {value}")
    if run.workers != -1 and run.workers < 1:
        raise ConfigError(f"run.workers must be -1 or >= 1, got {run.workers}")
    if run.spm_threads != -1 and run.spm_threads < 1:
        raise ConfigError(f"run.spm_threads must be -1 or >= 1, got {run.spm_threads}")
    if config.input.limit != -1 and config.input.limit < 1:
        raise ConfigError(f"input.limit must be -1 or >= 1, got {config.input.limit}")
    comb, val = config.combine, config.validate
    try:
        parse_size(comb.target_size)
    except ValueError as e:
        raise ConfigError(f"combine.target_size: {e}") from e
    if comb.workers != -1 and comb.workers < 1:
        raise ConfigError(f"combine.workers must be -1 or >= 1, got {comb.workers}")
    if not 0.0 <= val.decode_rate <= 1.0:
        raise ConfigError(f"validate.decode_rate must be between 0 and 1, got {val.decode_rate}")
    if val.num_decode_samples < 0 or val.chunk_size < 1:
        raise ConfigError("validate.num_decode_samples must be >= 0 and validate.chunk_size >= 1")
    if val.max_docs_per_shard is not None and val.max_docs_per_shard < 1:
        raise ConfigError("validate.max_docs_per_shard must be >= 1")
    if val.tasks is not None and val.tasks < 1:
        raise ConfigError(f"validate.tasks must be >= 1, got {val.tasks}")
    if val.workers != -1 and val.workers < 1:
        raise ConfigError(f"validate.workers must be -1 or >= 1, got {val.workers}")
    if check_paths and comb.enabled and comb.data_config and not os.path.isfile(comb.data_config):
        raise ConfigError(f"combine.data_config {comb.data_config} does not exist")
    if check_paths:
        if _is_local_path(config.input.path) and not os.path.isdir(config.input.path):
            raise ConfigError(f"input.path {config.input.path} is not a folder")
        looks_like_file = os.sep in tok.path or tok.path.endswith((".model", ".json"))
        if _is_local_path(tok.path) and looks_like_file and not os.path.isfile(tok.path):
            raise ConfigError(f"tokenizer.path {tok.path} does not exist")


def load_config(path: str, overrides: list[str] | None = None, check_paths: bool = True) -> MegatronTokenizeConfig:
    """Load, override and validate a YAML config.

    Args:
        path: the YAML file.
        overrides: ``section.key=value`` strings applied on top of the file (values are parsed as YAML).
        check_paths: also check that local input folders and tokenizer files exist.

    Returns:
        The validated config.

    Raises:
        ConfigError: if the file cannot be read or the config is invalid.
    """
    try:
        with open(path) as f:
            data = yaml.safe_load(f)
    except OSError as e:
        raise ConfigError(f"cannot read config {path}: {e}") from e
    except yaml.YAMLError as e:
        raise ConfigError(f"invalid YAML in {path}: {e}") from e
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: expected a mapping at the top level")
    for override in overrides or []:
        _apply_override(data, override)
    config = _build(MegatronTokenizeConfig, data, "")
    validate_config(config, check_paths=check_paths)
    return config


def build_pipeline(config: MegatronTokenizeConfig) -> list:
    """Build ``[ParquetReader, MegatronTokenizer]`` from a config.

    Args:
        config: a validated config.

    Returns:
        The pipeline steps.
    """
    from datatrove.pipeline.readers import ParquetReader

    inp, tok, shard = config.input, config.tokenizer, config.sharding
    return [
        ParquetReader(
            inp.path,
            glob_pattern=inp.glob,
            text_key=inp.text_key,
            id_key=inp.id_key,
            adapter=EmptyTextAdapter(metadata_keys=[inp.quality_key] if inp.quality_key else []),
            limit=inp.limit,
        ),
        MegatronTokenizer(
            output_folder=config.output.idxbin,
            parquet_folder=config.output.parquet,
            tokenizer_name_or_path=tok.path,
            tokenizer_backend=tok.backend,
            bos_id=tok.bos_id,
            eos_id=tok.eos_id,
            vocab_size=tok.vocab_size,
            bos_token=tok.bos_token,
            eos_token=tok.eos_token,
            protect_special_tokens=tok.protect_special_tokens,
            tokenizer_sha256=tok.sha256,
            quality_key=inp.quality_key,
            min_tokens=config.filter.min_tokens,
            batch_size=config.run.batch_size,
            spm_threads=config.run.spm_threads,
            parquet_rows_per_file=shard.parquet_rows_per_file,
            parquet_row_group_size=shard.parquet_row_group_size,
            save_uuids=shard.save_uuids,
            target_shard_size=shard.target_shard_size,
        ),
    ]


def node_task_range(tasks: int, node_rank: int, node_count: int) -> tuple[int, int]:
    """The tasks one node runs: ``(first task, number of tasks)``, splitting ``tasks`` evenly over the nodes.

    Args:
        tasks: total number of tasks.
        node_rank: this node, ``0 <= node_rank < node_count``.
        node_count: number of nodes.
    """
    if node_count < 1 or not 0 <= node_rank < node_count:
        raise ConfigError(f"invalid node rank {node_rank} of {node_count}")
    per_node = -(-tasks // node_count)
    offset = node_rank * per_node
    return offset, max(0, min(tasks, offset + per_node) - offset)


def build_executor(config: MegatronTokenizeConfig, node_rank: int = 0, node_count: int = 1) -> Any:
    """Build the `LocalPipelineExecutor` for this node, or ``None`` if the node has no tasks.

    Args:
        config: a validated config.
        node_rank: this node.
        node_count: number of nodes; with more than one, each node logs to ``<logging_dir>/node_<rank>``.
    """
    from datatrove.executor import LocalPipelineExecutor

    offset, local_tasks = node_task_range(config.run.tasks, node_rank, node_count)
    if local_tasks == 0:
        return None
    logging_dir = config.output.logging_dir or f"{config.output.idxbin}/_datatrove_logs"
    if node_count > 1:
        logging_dir = f"{logging_dir}/node_{node_rank:03d}"
    return LocalPipelineExecutor(
        pipeline=build_pipeline(config),
        tasks=config.run.tasks,
        workers=config.run.workers,
        logging_dir=logging_dir,
        local_tasks=local_tasks,
        local_rank_offset=offset,
    )


def combined_root(config: MegatronTokenizeConfig) -> str:
    """Where the merged shards of this config go."""
    return config.combine.output or config.output.idxbin.rstrip("/") + "_combined"


def run_combine(config: MegatronTokenizeConfig) -> dict:
    """Merge the tokenised shards (combine section); returns the combine result totals.

    Raises:
        RuntimeError: if a merge task failed.
    """
    from datatrove.pipeline.tokens.megatron_combine import (
        MegatronShardMerger,
        combine_results,
        config_from_idxbin,
        run_step_on_node,
    )

    comb = config.combine
    root = combined_root(config)
    data_config = comb.data_config or config_from_idxbin(config.output.idxbin, comb.name)
    step = MegatronShardMerger(data_config, root, comb.target_size, overwrite=comb.overwrite)
    if step.tasks and run_step_on_node(
        step, len(step.tasks), comb.workers, None, root, 0, 1, "combine", comb.overwrite
    ):
        raise RuntimeError(f"combine failed, see {root}/_datatrove_logs_combine")
    return combine_results(root)


def run_validate(config: MegatronTokenizeConfig, data_root: str) -> dict:
    """Validate every document under ``data_root`` (validate section); returns the merged report."""
    import glob

    from datatrove.pipeline.tokens.megatron_combine import run_step_on_node
    from datatrove.pipeline.tokens.megatron_validate import MegatronShardValidator, merge_validation_reports

    val, tok = config.validate, config.tokenizer
    output = val.output or os.path.join(data_root, "_validation")
    step = MegatronShardValidator(
        data_root,
        output,
        tok.vocab_size or 1 << 31,
        tok.bos_id,
        tok.eos_id,
        tok.path if (val.decode_rate > 0 or val.num_decode_samples) else None,
        val.decode_rate,
        val.num_decode_samples,
        chunk_size=val.chunk_size,
        max_docs_per_shard=val.max_docs_per_shard,
    )
    tasks = val.tasks or max(1, min(len(step.chunks), 64))
    run_step_on_node(step, tasks, val.workers, os.path.join(output, "_datatrove_logs"), output, 0, 1, "validate", True)
    reports = sorted(glob.glob(os.path.join(output, "reports", "*.json")))
    return merge_validation_reports(reports, os.path.join(output, "validation_failures.json"))


def pipeline_checks(config: MegatronTokenizeConfig, verify: dict, combined: dict | None, validation: dict) -> dict:
    """Final checks of a run (as ``run_idxbin_pipeline.slurm``): the tokenised output verifies, the validated shards
    hold exactly the tokenised documents and tokens (and the merged ``.bin`` bytes equal the tokenised ones), and no
    document failed or misses BOS/EOS."""
    totals = verify["totals"]
    bin_bytes = sum(
        os.path.getsize(os.path.join(config.output.idxbin, prefix + ".bin"))
        for prefix in _manifest_shards(config.output.idxbin)
    )
    checks: dict[str, dict] = {"tokenised_output_verifies": {"ok": verify["passed"]}}
    if combined is not None:
        checks["bin_bytes"] = {"tokenised": bin_bytes, "combined": combined["bin_bytes"]}
        checks["combine_errors"] = {"errors": len(combined["errors"])}
    checks["documents"] = {"tokenised": totals["documents_written"], "validated": validation["total_checked"]}
    checks["tokens"] = {"tokenised": totals["tokens_written"], "validated": validation["total_tokens_checked"]}
    for name, c in checks.items():
        if "ok" not in c:
            values = list(c.values())
            c["ok"] = values[0] == 0 if name == "combine_errors" else values[0] == values[1]
    for key in ("total_failed", "total_missing_bos_at_start", "total_missing_eos_at_end"):
        checks[key] = {"validated": validation.get(key), "ok": validation.get(key) == 0}
    checks["validation_complete"] = {"ok": bool(validation.get("complete"))}
    return {"checks": checks, "passed": all(c["ok"] for c in checks.values())}


def _manifest_shards(idxbin: str) -> list[str]:
    import glob
    import json

    shards = []
    for path in sorted(glob.glob(os.path.join(idxbin, "manifests", "*.json"))):
        with open(path) as f:
            for entry in json.load(f)["buckets"].values():
                shards += entry["shards"]
    return shards


def run_finish(config: MegatronTokenizeConfig) -> int:
    """After tokenising (all nodes done): verify, combine (if enabled), validate (if enabled) and write
    ``<idxbin>/pipeline_summary.json``; returns 0 when every check passed."""
    import json

    from datatrove.pipeline.tokens.megatron_verify import verify_megatron_output

    verify = verify_megatron_output(config.output.idxbin, config.output.parquet, config.input.path, config.input.glob)
    summary: dict[str, Any] = {"verify": {k: verify[k] for k in ("passed", "totals", "buckets")}, "combine": None}
    combined = run_combine(config) if config.combine.enabled else None
    summary["combine"] = combined
    if config.validate.enabled:
        data_root = combined_root(config) if combined is not None else config.output.idxbin
        validation = run_validate(config, data_root)
        summary["validation"] = {k: v for k, v in validation.items() if k not in ("failures", "decode_samples")}
        summary |= pipeline_checks(config, verify, combined, validation)
    else:
        summary["passed"] = verify["passed"] and not (combined and combined["errors"])
    path = os.path.join(config.output.idxbin, "pipeline_summary.json")
    with open(path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    for name, check in summary.get("checks", {}).items():
        values = {k: v for k, v in check.items() if k != "ok"}
        sys.stdout.write(f"  {name:28s} {'OK' if check['ok'] else 'FAIL'}  {json.dumps(values)}\n")
    sys.stdout.write(f"summary: {path}\nRESULT: {'PASS' if summary['passed'] else 'FAIL'}\n")
    return 0 if summary["passed"] else 1


def main(argv: list[str] | None = None) -> int:
    """Command line entry point.

    Stages: ``tokenize`` (this node's tasks), ``finish`` (verify + combine + validate + checks, once, after every
    node finished tokenising) and ``all`` (both; single node). Exit code 0 = OK, 1 = a check failed, 2 = bad config.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="YAML config")
    parser.add_argument("--set", dest="overrides", action="append", default=[], help="override, e.g. run.tasks=64")
    parser.add_argument("--stage", choices=("all", "tokenize", "finish"), default="all")
    parser.add_argument("--node-rank", type=int, default=int(os.environ.get("SLURM_PROCID", 0)))
    parser.add_argument("--node-count", type=int, default=int(os.environ.get("SLURM_NTASKS", 1)))
    parser.add_argument("--check", action="store_true", help="only validate the config and load the tokenizer")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config, args.overrides)
        build_pipeline(config)[1].load_tokenizer()
    except (ConfigError, ValueError, OSError) as e:
        sys.stderr.write(f"config error: {e}\n")
        return 2
    if args.check:
        sys.stdout.write("config OK\n")
        return 0
    if args.stage == "all" and args.node_count > 1:
        sys.stderr.write(
            "--stage all runs on one node; use --stage tokenize on every node, then --stage finish once\n"
        )
        return 2
    if args.stage in ("all", "tokenize"):
        executor = build_executor(config, args.node_rank, args.node_count)
        if executor is None:
            sys.stdout.write(f"node {args.node_rank}: no tasks to run\n")
        else:
            executor.run()
    if args.stage in ("all", "finish"):
        return run_finish(config)
    return 0


if __name__ == "__main__":
    sys.exit(main())
