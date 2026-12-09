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
      tokenizer_threads: auto           # threads per task, both tokenizers (auto = CPUs / workers)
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

from datatrove.executor.slurm import SlurmPipelineExecutor
from datatrove.pipeline.base import PipelineStep
from datatrove.pipeline.tokens.megatron_tokenizer import (
    TOKENIZER_BACKENDS,
    EmptyTextAdapter,
    MegatronTokenizer,
    parse_size,
)
from datatrove.utils.logging import logger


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
        workers: tasks run at the same time (local: per machine, -1 = all CPUs; slurm: array tasks at once, -1 = no
            limit).
        spm_threads: old name of ``tokenizer_threads`` for the ``.model`` (used if set and ``tokenizer_threads`` is
            ``auto``).
        tokenizer_threads: tokenizer threads per task, for both tokenizers. ``auto`` = CPUs / tasks at the same time
            (local) or the tokenize stage's ``cpus_per_task`` (slurm); a number = that many; ``-1`` = the library's
            default (all CPUs in every task). Only speed changes, never the output.
        batch_size: texts encoded per tokenizer call.
        executor: ``local`` (this machine) or ``slurm`` (submit every stage as a Slurm job array, see ``slurm``).
    """

    tasks: int = 1
    workers: int = -1
    spm_threads: int = -1
    tokenizer_threads: int | str = "auto"
    batch_size: int = 1000
    executor: str = "local"


@dataclass
class VerifyConfig:
    """Stage after tokenising: check the ``.bin/.idx`` against the parquet, the manifests and the input
    (`MegatronOutputVerifier`, split over tasks by manifest).

    Attributes:
        enabled: run it (its results go into the final checks).
        tasks: datatrove tasks (default: ``run.tasks``, at most 32).
        forbid_special_tokens: fail if a tokenizer special/control id appears inside a document.
        workers: tasks at the same time (as ``run.workers``).
    """

    enabled: bool = True
    tasks: int | None = None
    forbid_special_tokens: bool = True
    workers: int = -1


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
        link_single_source: hard-link (not copy) a merged shard that has only one input. Off by default: the two
            names then share one file, so re-running the tokenizer into ``output.idxbin`` changes the merged shard.
        tasks: datatrove tasks; merge tasks are split between them by size (default 32).
        workers: tasks at the same time (as ``run.workers``).
    """

    enabled: bool = False
    output: str | None = None
    data_config: str | None = None
    name: str | None = None
    target_size: str | int | None = None
    overwrite: bool = False
    link_single_source: bool = False
    tasks: int | None = None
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
        tasks: datatrove tasks; the chunks are split evenly over them (default 32).
        workers: tasks at the same time (as ``run.workers``).
        skip_rescan: leave out the validate stage when it would only read the same shards again: combine is off,
            the verify stage runs (it already checks every document: BOS/EOS, length, id range, special ids,
            parquet == .bin) and no decoding is asked for. The final checks then use the verify results and no
            ``validation_failures.json`` is written. Default ``false`` (every document is checked twice).
    """

    enabled: bool = True
    output: str | None = None
    decode_rate: float = 0.0
    num_decode_samples: int = 0
    chunk_size: int = 500_000
    max_docs_per_shard: int | None = None
    tasks: int | None = None
    workers: int = -1
    skip_rescan: bool = False


@dataclass
class SlurmStageConfig:
    """Slurm resources of one stage (``None`` = the value from the ``slurm`` section).

    Attributes:
        cpus_per_task: CPUs per array task.
        mem_per_cpu_gb: memory per CPU.
        time: time limit, e.g. ``"12:00:00"``.
        partition: partition.
        tasks_per_job: datatrove tasks run one after another by each array task (fewer, longer jobs).
        sbatch_args: extra ``#SBATCH`` options for this stage.
    """

    cpus_per_task: int | None = None
    mem_per_cpu_gb: float | None = None
    time: str | None = None
    partition: str | None = None
    tasks_per_job: int | None = None
    sbatch_args: dict | None = None


@dataclass
class SlurmConfig:
    """Cluster settings for ``run.executor: slurm``. Every stage is one job array that starts after the previous
    stage succeeded (``afterok``): tokenize -> verify -> combine -> validate -> checks.

    Attributes:
        partition: partition (required).
        time: default time limit per array task.
        cpus_per_task: default CPUs per array task.
        mem_per_cpu_gb: default memory per CPU.
        qos: quality of service.
        job_name: prefix of the job names (``<job_name>_<stage>``).
        venv_path: ``activate`` script of the Python environment with datatrove (or use ``env_command`` / ``condaenv``).
        env_command: shell command(s) that set up the environment.
        condaenv: conda environment name.
        sbatch_args: extra ``#SBATCH`` options for every stage, e.g. ``{account: x, exclude: "node[1-2]"}``.
        srun_args: extra ``srun`` options.
        max_array_size: largest job array the cluster accepts (bigger stages are split into several arrays).
        requeue: requeue preempted or failed array tasks.
        mail_user: e-mail for job notifications.
        logs_folder: raw Slurm log files (default: ``<stage logging dir>/slurm_logs``).
        tokenize: resources of the tokenize stage.
        verify: resources of the verify stage.
        combine: resources of the combine stage.
        validate: resources of the validate stage.
        checks: resources of the final checks job.
    """

    partition: str | None = None
    time: str = "24:00:00"
    cpus_per_task: int = 4
    mem_per_cpu_gb: float = 4
    qos: str | None = None
    job_name: str = "megatron"
    venv_path: str | None = None
    env_command: str | None = None
    condaenv: str | None = None
    sbatch_args: dict = field(default_factory=dict)
    srun_args: dict = field(default_factory=dict)
    max_array_size: int = 1001
    requeue: bool = True
    mail_user: str | None = None
    logs_folder: str | None = None
    tokenize: SlurmStageConfig = field(default_factory=SlurmStageConfig)
    verify: SlurmStageConfig = field(default_factory=SlurmStageConfig)
    combine: SlurmStageConfig = field(default_factory=SlurmStageConfig)
    validate: SlurmStageConfig = field(default_factory=SlurmStageConfig)
    checks: SlurmStageConfig = field(default_factory=lambda: SlurmStageConfig(cpus_per_task=1, time="02:00:00"))


@dataclass
class MegatronTokenizeConfig:
    """Full config for a `MegatronTokenizer` run (see the module docstring for the YAML layout)."""

    input: InputConfig
    output: OutputConfig
    tokenizer: TokenizerConfig
    sharding: ShardingConfig = field(default_factory=ShardingConfig)
    filter: FilterConfig = field(default_factory=FilterConfig)
    run: RunConfig = field(default_factory=RunConfig)
    verify: VerifyConfig = field(default_factory=VerifyConfig)
    combine: CombineConfig = field(default_factory=CombineConfig)
    validate: ValidateConfig = field(default_factory=ValidateConfig)
    slurm: SlurmConfig = field(default_factory=SlurmConfig)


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
    if hint is dict:
        return isinstance(value, dict)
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
    threads = run.tokenizer_threads
    if threads != "auto" and (isinstance(threads, str) or (threads != -1 and threads < 1)):
        raise ConfigError(f"run.tokenizer_threads must be auto, -1 or >= 1, got {threads!r}")
    if config.input.limit != -1 and config.input.limit < 1:
        raise ConfigError(f"input.limit must be -1 or >= 1, got {config.input.limit}")
    if run.executor not in ("local", "slurm"):
        raise ConfigError(f"run.executor must be local or slurm, got {run.executor!r}")
    if run.executor == "slurm" and not config.slurm.partition:
        raise ConfigError("slurm.partition is required with run.executor: slurm")
    for key, value in (("verify.tasks", config.verify.tasks), ("combine.tasks", config.combine.tasks)):
        if value is not None and value < 1:
            raise ConfigError(f"{key} must be >= 1, got {value}")
    for key, value in (("verify.workers", config.verify.workers), ("combine.workers", config.combine.workers)):
        if value != -1 and value < 1:
            raise ConfigError(f"{key} must be -1 or >= 1, got {value}")
    slurm = config.slurm
    if slurm.cpus_per_task < 1 or slurm.mem_per_cpu_gb <= 0 or slurm.max_array_size == 0 or slurm.max_array_size < -1:
        raise ConfigError("slurm.cpus_per_task >= 1, slurm.mem_per_cpu_gb > 0 and slurm.max_array_size -1 or >= 1")
    for stage in STAGES:
        sc = getattr(slurm, stage)
        if (sc.cpus_per_task is not None and sc.cpus_per_task < 1) or (
            sc.tasks_per_job is not None and sc.tasks_per_job < 1
        ):
            raise ConfigError(f"slurm.{stage}: cpus_per_task and tasks_per_job must be >= 1")
        if sc.mem_per_cpu_gb is not None and sc.mem_per_cpu_gb <= 0:
            raise ConfigError(f"slurm.{stage}.mem_per_cpu_gb must be > 0")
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


def available_cpus() -> int:
    """CPUs this process may use (respects Slurm / taskset limits)."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # not Linux
        return os.cpu_count() or 1


def local_workers(config: MegatronTokenizeConfig, tasks: int, workers: int | None = None) -> int:
    """Tasks run at the same time on this machine: ``workers`` (``-1`` = one per CPU), never more than ``tasks``."""
    workers = config.run.workers if workers is None else workers
    return max(1, min(tasks, available_cpus() if workers == -1 else workers))


def resolve_tokenizer_threads(
    config: MegatronTokenizeConfig, executor: str | None = None, parallel_tasks: int | None = None
) -> int | None:
    """Threads per tokenize task for ``run.tokenizer_threads`` (``None`` = the library's default).

    Args:
        config: a validated config.
        executor: ``local`` or ``slurm`` (default: ``run.executor``).
        parallel_tasks: tokenize tasks running at the same time on this machine (local only).
    """
    run = config.run
    threads = run.tokenizer_threads
    if threads == -1:
        return None
    if threads != "auto":
        return int(threads)
    if run.spm_threads != -1:  # old setting, kept working
        return run.spm_threads
    if (executor or run.executor) == "slurm":
        return config.slurm.tokenize.cpus_per_task or config.slurm.cpus_per_task
    parallel = parallel_tasks or local_workers(config, run.tasks)
    return max(1, available_cpus() // parallel)


def build_pipeline(config: MegatronTokenizeConfig, tokenizer_threads: int | None = None) -> list:
    """Build ``[ParquetReader, MegatronTokenizer]`` from a config.

    Args:
        config: a validated config.
        tokenizer_threads: threads per task (see `resolve_tokenizer_threads`; ``None`` = the library's default).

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
            num_threads=tokenizer_threads,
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
    workers = local_workers(config, local_tasks)
    return LocalPipelineExecutor(
        pipeline=build_pipeline(config, resolve_tokenizer_threads(config, "local", workers)),
        tasks=config.run.tasks,
        workers=workers,
        logging_dir=logging_dir,
        local_tasks=local_tasks,
        local_rank_offset=offset,
    )


STAGES = ("tokenize", "verify", "combine", "validate", "checks")


def combined_root(config: MegatronTokenizeConfig) -> str:
    """Where the merged shards of this config go."""
    return config.combine.output or config.output.idxbin.rstrip("/") + "_combined"


def validated_root(config: MegatronTokenizeConfig) -> str:
    """The shards the validate stage checks: the merged ones if combining, else the tokenizer output."""
    return combined_root(config) if config.combine.enabled else config.output.idxbin


def validation_output(config: MegatronTokenizeConfig) -> str:
    """Report folder of the validate stage."""
    return config.validate.output or os.path.join(validated_root(config), "_validation")


def verify_output(config: MegatronTokenizeConfig) -> str:
    """Report folder of the verify stage."""
    return os.path.join(config.output.idxbin, "_verify")


def validation_rescan_skipped(config: MegatronTokenizeConfig) -> bool:
    """Whether the validate stage is left out (``validate.skip_rescan`` and it would only re-read verified shards)."""
    val = config.validate
    return (
        val.enabled
        and val.skip_rescan
        and config.verify.enabled
        and not config.combine.enabled
        and val.decode_rate == 0
        and val.num_decode_samples == 0
    )


def stage_logging_dir(config: MegatronTokenizeConfig, stage: str) -> str:
    """datatrove logs, stats and completion markers of a stage (``<idxbin>/_datatrove_logs[_<stage>]``)."""
    base = config.output.logging_dir or f"{config.output.idxbin}/_datatrove_logs"
    return base if stage == "tokenize" else f"{base}_{stage}"


def _manifest_shards(idxbin: str) -> tuple[list[str], dict]:
    import glob
    import json

    shards: list[str] = []
    totals = {"documents_written": 0, "documents_skipped": 0, "tokens_written": 0, "manifests": 0}
    for path in sorted(glob.glob(os.path.join(idxbin, "manifests", "*.json"))):
        with open(path) as f:
            manifest = json.load(f)
        totals["manifests"] += 1
        for entry in manifest["buckets"].values():
            shards += entry["shards"]
            for key in ("documents_written", "documents_skipped", "tokens_written"):
                totals[key] += entry[key]
    return shards, totals


def pipeline_checks(config: MegatronTokenizeConfig) -> dict:
    """Final checks of a run (as ``run_idxbin_pipeline.slurm``), from the reports the stages wrote.

    The tokenised output verifies (if ``verify.enabled``); input rows == documents written + skipped; every
    planned merge ran without error and the merged ``.bin`` bytes equal the tokenised ones (if combining); the
    validated shards hold exactly the tokenised documents and tokens, and no document failed or misses BOS/EOS
    (if ``validate.enabled``).

    Returns:
        ``checks`` (each with ``ok``), ``passed`` and the stage results.
    """
    import glob

    from datatrove.pipeline.tokens.megatron_combine import combine_results
    from datatrove.pipeline.tokens.megatron_validate import merge_validation_reports
    from datatrove.pipeline.tokens.megatron_verify import count_input_rows, merge_verify_reports

    idxbin = config.output.idxbin
    shards, totals = _manifest_shards(idxbin)
    bin_bytes = sum(os.path.getsize(os.path.join(idxbin, prefix + ".bin")) for prefix in shards)
    checks: dict[str, dict] = {}
    summary: dict[str, Any] = {"tokenised": totals | {"shards": len(shards), "bin_bytes": bin_bytes}}
    checks["tokenised_manifests"] = {"manifests": totals["manifests"], "ok": totals["manifests"] > 0}
    input_rows = count_input_rows(config.input.path, config.input.glob)
    written_plus_skipped = totals["documents_written"] + totals["documents_skipped"]
    checks["input_rows"] = {"input": input_rows, "written_plus_skipped": written_plus_skipped}
    checks["input_rows"]["ok"] = input_rows == written_plus_skipped
    if config.verify.enabled:
        verify = merge_verify_reports(
            glob.glob(os.path.join(verify_output(config), "*.json")), expected_manifests=totals["manifests"]
        )
        summary["verify"] = verify
        failed = {name: c["failures"] for name, c in verify["checks"].items() if not c["ok"]}
        checks["tokenised_output_verifies"] = {"failed_checks": failed, "complete": verify["complete"]}
        checks["tokenised_output_verifies"]["ok"] = verify["passed"]
    final, final_docs, final_tokens = "tokenised", totals["documents_written"], totals["tokens_written"]
    if config.combine.enabled:
        combined = combine_results(combined_root(config))
        summary["combine"] = combined
        checks["combine_complete"] = {
            "errors": len(combined["errors"]),
            "ok": combined["complete"] and not combined["errors"],
        }
        checks["bin_bytes"] = {"tokenised": bin_bytes, "combined": combined["bin_bytes"]}
        checks["bin_bytes"]["ok"] = bin_bytes == combined["bin_bytes"]
        final = "combined"
    if validation_rescan_skipped(config):
        verified_docs = summary["verify"]["checks"].get("bos_eos", {}).get("documents_checked", 0)
        checks["validation_skipped"] = {"reason": "validate.skip_rescan: same shards as verify", "ok": True}
        checks["documents"] = {"tokenised": final_docs, "verified": verified_docs, "ok": final_docs == verified_docs}
    elif config.validate.enabled:
        output = validation_output(config)
        validation = merge_validation_reports(
            sorted(glob.glob(os.path.join(output, "reports", "*.json"))),
            os.path.join(output, "validation_failures.json"),
        )
        summary["validation"] = {k: v for k, v in validation.items() if k not in ("failures", "decode_samples")}
        checks["validation_complete"] = {"ok": bool(validation.get("complete"))}
        checks["documents"] = {"tokenised": final_docs, final: validation["total_checked"]}
        checks["documents"]["ok"] = final_docs == validation["total_checked"]
        checks["tokens"] = {"tokenised": final_tokens, final: validation["total_tokens_checked"]}
        checks["tokens"]["ok"] = final_tokens == validation["total_tokens_checked"]
        for key in ("total_failed", "total_missing_bos_at_start", "total_missing_eos_at_end"):
            checks[key] = {"validated": validation.get(key), "ok": validation.get(key) == 0}
    summary["checks"] = checks
    summary["passed"] = all(c["ok"] for c in checks.values())
    return summary


class MegatronPipelineChecks(PipelineStep):
    """Last stage of the pipeline: run `pipeline_checks`, write ``<idxbin>/pipeline_summary.json`` and fail (raise)
    if a check failed, so the job / run is marked failed.

    Args:
        config: the run's config.
    """

    name = "🏁 Megatron pipeline checks"
    type = "🔢 - TOKENIZER"

    def __init__(self, config: MegatronTokenizeConfig):
        super().__init__()
        self.config = config

    def run(self, data: Any = None, rank: int = 0, world_size: int = 1) -> None:
        """Write the summary and log every check.

        Raises:
            RuntimeError: if any check failed.
        """
        import json

        summary = pipeline_checks(self.config)
        path = os.path.join(self.config.output.idxbin, "pipeline_summary.json")
        with open(path, "w") as f:
            json.dump(summary, f, indent=2, default=str)
        for name, check in summary["checks"].items():
            values = {k: v for k, v in check.items() if k != "ok"}
            logger.info(f"  {name:28s} {'OK' if check['ok'] else 'FAIL'}  {json.dumps(values, default=str)}")
        logger.info(f"summary: {path} | RESULT: {'PASS' if summary['passed'] else 'FAIL'}")
        if not summary["passed"]:
            failed = [name for name, check in summary["checks"].items() if not check["ok"]]
            raise RuntimeError(f"pipeline checks failed: {failed} (see {path})")


def stage_pipelines(
    config: MegatronTokenizeConfig, stages: tuple[str, ...] = STAGES, executor: str | None = None
) -> list[tuple[str, list, int]]:
    """``(stage, pipeline steps, tasks)`` of every enabled stage, in order. Combine and validate plan when they run
    (``lazy``), so they can be submitted before the shards exist.

    Args:
        config: a validated config.
        stages: stages to include (disabled stages are left out).
        executor: ``local`` or ``slurm`` (default: ``run.executor``), for ``run.tokenizer_threads: auto``.
    """
    from datatrove.pipeline.tokens.megatron_combine import MegatronShardMerger
    from datatrove.pipeline.tokens.megatron_validate import MegatronShardValidator
    from datatrove.pipeline.tokens.megatron_verify import MegatronOutputVerifier

    tok, val, comb = config.tokenizer, config.validate, config.combine
    out = []
    if "tokenize" in stages:
        threads = resolve_tokenizer_threads(config, executor, local_workers(config, config.run.tasks))
        out.append(("tokenize", build_pipeline(config, threads), config.run.tasks))
    if "verify" in stages and config.verify.enabled:
        verifier = MegatronOutputVerifier(
            config.output.idxbin,
            verify_output(config),
            config.output.parquet,
            tok.path if config.verify.forbid_special_tokens else None,
        )
        out.append(("verify", [verifier], config.verify.tasks or max(1, min(config.run.tasks, 32))))
    if "combine" in stages and comb.enabled:
        merger = MegatronShardMerger(
            comb.data_config,
            combined_root(config),
            comb.target_size,
            overwrite=comb.overwrite,
            link_single_source=comb.link_single_source,
            lazy=True,
            idxbin_root=config.output.idxbin,
            name=comb.name,
        )
        out.append(("combine", [merger], comb.tasks or 32))
    if "validate" in stages and val.enabled and not validation_rescan_skipped(config):
        validator = MegatronShardValidator(
            validated_root(config),
            validation_output(config),
            tok.vocab_size or 1 << 31,
            tok.bos_id,
            tok.eos_id,
            tok.path if (val.decode_rate > 0 or val.num_decode_samples) else None,
            val.decode_rate,
            val.num_decode_samples,
            chunk_size=val.chunk_size,
            max_docs_per_shard=val.max_docs_per_shard,
            lazy=True,
            # only the shards this run wrote, listed by the combiner's plan or the tokenizer's manifests
            manifest_root=None if config.combine.enabled else config.output.idxbin,
            combine_plan=os.path.join(combined_root(config), "combine_plan.json") if config.combine.enabled else None,
        )
        out.append(("validate", [validator], val.tasks or 32))
    if "checks" in stages:
        out.append(("checks", [MegatronPipelineChecks(config)], 1))
    return out


def _stage_workers(config: MegatronTokenizeConfig, stage: str) -> int:
    return {
        "tokenize": config.run.workers,
        "verify": config.verify.workers,
        "combine": config.combine.workers,
        "validate": config.validate.workers,
        "checks": 1,
    }[stage]


def stage_dependencies(stages: list[str], parallel: bool) -> dict[str, list[str]]:
    """The stages each stage waits for, among ``stages``.

    ``parallel=False``: each waits for the one before. ``parallel=True`` (Slurm): only for the stages whose output it
    reads, so verify, combine (and validate without combine) all start when tokenize ends: verify and combine read
    the tokenizer output, validate reads the merged shards (or the tokenizer output), and checks reads every report.
    """
    if not parallel:
        return {stage: stages[i - 1 : i] for i, stage in enumerate(stages)}
    present = set(stages)
    deps: dict[str, list[str]] = {}
    for stage in stages:
        if stage in ("verify", "combine"):
            wanted = ["tokenize"]
        elif stage == "validate":
            wanted = ["combine"] if "combine" in present else ["tokenize"]
        elif stage == "checks":  # every stage nothing else waits for
            waited_for = {d for others in deps.values() for d in others}
            wanted = [other for other in stages if other != "checks" and other not in waited_for]
        else:
            wanted = []
        deps[stage] = [d for d in wanted if d in present]
    return deps


class MultiDependencySlurmExecutor(SlurmPipelineExecutor):
    """A `SlurmPipelineExecutor` that also waits (``afterok``) for ``extra_depends``, launching them first if needed.
    datatrove's executor takes a single ``depends``."""

    def __init__(self, *args, extra_depends: list[SlurmPipelineExecutor] | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.extra_depends = list(extra_depends or [])
        self.extra_depends_job_ids: list[str] = []

    def launch_job(self):
        for dep in self.extra_depends:
            if not dep.job_id:
                logger.info(f'Launching dependency job "{dep.job_name}"')
                dep.launch_job()
            if dep.job_id != -1:  # -1: every task already done
                self.extra_depends_job_ids.append(dep.job_id)
        self.extra_depends = []  # do not pickle the other executors with this one
        super().launch_job()

    @property
    def dependency(self) -> str:
        kind = "afterany" if self.run_on_dependency_fail else "afterok"
        extra = [f"{kind}:{job_id}" for job_id in self.extra_depends_job_ids]
        return ",".join([d for d in [super().dependency] if d] + extra)


def build_stage_executors(
    config: MegatronTokenizeConfig, executor: str | None = None, stages: tuple[str, ...] = STAGES
) -> list:
    """One executor per enabled stage. Locally each waits for the one before (run the last one to run them all); on
    Slurm each waits only for the stages it reads from (`stage_dependencies`), so verify and combine run together.

    Args:
        config: a validated config.
        executor: ``local`` or ``slurm`` (default: ``run.executor``).
        stages: stages to include.

    Returns:
        The executors, in order.
    """
    executor = executor or config.run.executor
    executors: list = []
    planned = stage_pipelines(config, stages, executor)
    deps = stage_dependencies([stage for stage, _, _ in planned], parallel=executor == "slurm")
    by_stage: dict[str, Any] = {}
    for stage, pipeline, tasks in planned:
        workers = _stage_workers(config, stage)
        logging_dir = stage_logging_dir(config, stage)
        waits_for = [by_stage[d] for d in deps[stage]]
        depends = waits_for[-1] if waits_for else None
        if executor == "local":
            from datatrove.executor import LocalPipelineExecutor

            executors.append(
                LocalPipelineExecutor(
                    pipeline,
                    tasks=tasks,
                    workers=local_workers(config, tasks, workers),
                    logging_dir=logging_dir,
                    depends=depends,
                )
            )
        elif executor == "slurm":
            sl, st = config.slurm, getattr(config.slurm, stage)
            executors.append(
                MultiDependencySlurmExecutor(
                    pipeline,
                    tasks=tasks,
                    time=st.time or sl.time,
                    partition=st.partition or sl.partition,
                    cpus_per_task=st.cpus_per_task or sl.cpus_per_task,
                    mem_per_cpu_gb=st.mem_per_cpu_gb or sl.mem_per_cpu_gb,
                    workers=workers,
                    job_name=f"{sl.job_name}_{stage}",
                    qos=sl.qos,
                    env_command=sl.env_command,
                    condaenv=sl.condaenv,
                    venv_path=sl.venv_path,
                    sbatch_args={**sl.sbatch_args, **(st.sbatch_args or {})},
                    srun_args=sl.srun_args or None,
                    max_array_size=sl.max_array_size,
                    depends=depends,
                    logging_dir=logging_dir,
                    slurm_logs_folder=os.path.join(sl.logs_folder, stage) if sl.logs_folder else None,
                    tasks_per_job=st.tasks_per_job or 1,
                    mail_user=sl.mail_user,
                    requeue=sl.requeue,
                    extra_depends=waits_for[:-1],
                )
            )
        else:
            raise ConfigError(f"unknown executor {executor!r}")
        by_stage[stage] = executors[-1]
    return executors


def main(argv: list[str] | None = None) -> int:
    """Command line entry point.

    ``--stage all`` (default) runs tokenize -> verify -> combine -> validate -> checks; with
    ``run.executor: slurm`` (or ``--executor slurm``) every stage is submitted as a Slurm job array that waits for
    the stages it reads from (verify and combine run at the same time), and the command returns once they are
    submitted. ``--stage tokenize`` runs only this node's tokenize tasks (one copy per node under ``srun``);
    ``--stage finish`` runs the other stages here.
    Exit code 0 = OK (or submitted), 1 = a check failed, 2 = bad config.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="YAML config")
    parser.add_argument("--set", dest="overrides", action="append", default=[], help="override, e.g. run.tasks=64")
    parser.add_argument("--stage", choices=("all", "tokenize", "finish"), default="all")
    parser.add_argument("--executor", choices=("local", "slurm"), default=None, help="default: run.executor")
    parser.add_argument("--node-rank", type=int, default=int(os.environ.get("SLURM_PROCID", 0)))
    parser.add_argument("--node-count", type=int, default=int(os.environ.get("SLURM_NTASKS", 1)))
    parser.add_argument("--check", action="store_true", help="only validate the config and load the tokenizer")
    args = parser.parse_args(argv)
    overrides = args.overrides + ([f"run.executor={args.executor}"] if args.executor else [])
    try:
        config = load_config(args.config, overrides)
        build_pipeline(config)[1].load_tokenizer()
    except (ConfigError, ValueError, OSError) as e:
        sys.stderr.write(f"config error: {e}\n")
        return 2
    if args.check:
        sys.stdout.write("config OK\n")
        return 0
    if args.stage == "tokenize":
        executor = build_executor(config, args.node_rank, args.node_count)
        if executor is None:
            sys.stdout.write(f"node {args.node_rank}: no tasks to run\n")
        else:
            executor.run()
        return 0
    if args.stage == "all" and args.node_count > 1 and config.run.executor == "local":
        sys.stderr.write(
            "--stage all runs on one node; use --stage tokenize on every node, then --stage finish once\n"
        )
        return 2
    stages = STAGES if args.stage == "all" else STAGES[1:]
    if args.stage == "finish" and config.run.executor == "slurm":
        sys.stderr.write("--stage finish runs here; use --executor local with it\n")
        return 2
    executors = build_stage_executors(config, stages=stages)
    try:
        if config.run.executor == "slurm":
            for ex in executors:  # each submits the jobs it waits for first; a submitted job has a job_id
                if ex.job_id is None:
                    ex.run()
        else:
            executors[-1].run()
    except Exception as e:  # a stage failed (the checks stage raises when a check fails)
        sys.stderr.write(f"{type(e).__name__}: {e}\nRESULT: FAIL\n")
        return 1
    if config.run.executor == "slurm":
        for ex in executors:
            sys.stdout.write(f"  {ex.job_name}: job {ex.job_id} ({ex.tasks} tasks) logs {ex.logging_dir.path}\n")
        sys.stdout.write(f"submitted; result: {config.output.idxbin}/pipeline_summary.json after the checks job\n")
        return 0
    sys.stdout.write(f"summary: {config.output.idxbin}/pipeline_summary.json\nRESULT: PASS\n")
    return 0


if __name__ == "__main__":
    # Run the imported module's main, not this copy (`python -m` loads this file as `__main__`): the Slurm executors
    # pickle the pipeline steps, and steps defined in `__main__` would be pickled by value, without the functions
    # they call (the checks job then fails with a NameError). Imported, they are pickled by reference.
    from datatrove.pipeline.tokens.megatron_config import main as _main

    sys.exit(_main())
