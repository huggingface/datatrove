"""Text parquet -> Megatron .bin/.idx, written with the datatrove blocks directly (like examples/tokenize_c4.py).

Stages, each one executor:
    1. tokenize  ParquetReader + MegatronTokenizer       -> <IDXBIN>/<bucket>/*.bin/.idx (+ tokenized parquet)
    2. verify    MegatronOutputVerifier                  -> <IDXBIN>/_verify/  (.bin/.idx vs parquet and manifests)
    3. combine   MegatronShardMerger       (optional)    -> <IDXBIN>_combined/ (merged shards)
    4. validate  MegatronShardValidator                  -> <shards>/_validation/ (every document)
    5. checks    MegatronPipelineChecks                  -> <IDXBIN>/pipeline_summary.json (passed: true/false)

On Slurm, verify and combine both start when tokenize ends; validate waits for combine; checks waits for verify and
validate. Locally the stages run one after another. The same pipeline from a YAML file: config.yaml in this folder.

    python examples/megatron_tokenize/tokenize_megatron.py                      # settings below
    python examples/megatron_tokenize/tokenize_megatron.py --executor local --input /data/text --idxbin /data/idxbin
"""

import argparse
import os

from datatrove.executor import LocalPipelineExecutor
from datatrove.pipeline.readers import ParquetReader
from datatrove.pipeline.tokens import EmptyTextAdapter, MegatronShardMerger, MegatronShardValidator, MegatronTokenizer
from datatrove.pipeline.tokens.megatron_config import (
    CombineConfig,
    InputConfig,
    MegatronPipelineChecks,
    MegatronTokenizeConfig,
    MultiDependencySlurmExecutor,
    OutputConfig,
    TokenizerConfig,
)
from datatrove.pipeline.tokens.megatron_verify import MegatronOutputVerifier


# ---------------------------------------------------------------- settings
INPUT = "/data/text/my_topic"  # text parquet: uuid, text, quality_label
IDXBIN = "/data/idxbin/my_topic"  # .bin/.idx output
PARQUET = "/data/tokenized/my_topic"  # tokenized parquet output (None = not written)
TOKENIZER = "/path/to/tokenizer.model"  # SentencePiece .model or HF tokenizer.json
VOCAB_SIZE, BOS_ID, EOS_ID = 256000, 1, 2
COMBINE = True  # merge the shards of each bucket
COMBINE_TARGET_SIZE = None  # e.g. "16GB"; None = one merged shard per bucket
TARGET_SHARD_SIZE = "20GB"  # max .bin per tokenizer shard

EXECUTOR = "slurm"  # slurm | local
TASKS = 140  # tokenize tasks (e.g. ~10 nodes x 14); keep it fixed when re-running
CHECK_TASKS = 32  # tasks of the verify, combine and validate stages
WORKERS = -1  # tasks at the same time (local: -1 = one per CPU; slurm: -1 = no limit)
CPUS_PER_TASK = 8  # slurm: CPUs per tokenize task (also its tokenizer threads)
PARTITION = "defq"
TIME = "24:00:00"
VENV = "/path/to/datadrove/.venv/bin/activate"  # environment the slurm jobs activate
JOB_NAME = "megatron"


def parse_args() -> argparse.Namespace:
    """Command-line overrides of the settings above."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", default=INPUT)
    parser.add_argument("--idxbin", default=IDXBIN)
    parser.add_argument("--parquet", default=PARQUET, help="'none' = no tokenized parquet")
    parser.add_argument("--tokenizer", default=TOKENIZER)
    parser.add_argument("--vocab-size", type=int, default=VOCAB_SIZE)
    parser.add_argument("--no-combine", dest="combine", action="store_false", default=COMBINE)
    parser.add_argument("--shard-size", default=TARGET_SHARD_SIZE, help="max .bin per tokenizer shard")
    parser.add_argument("--combine-target-size", default=COMBINE_TARGET_SIZE, help="max .bin per merged shard")
    parser.add_argument("--executor", choices=("slurm", "local"), default=EXECUTOR)
    parser.add_argument("--tasks", type=int, default=TASKS)
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--partition", default=PARTITION)
    parser.add_argument("--venv", default=VENV)
    args = parser.parse_args()
    args.parquet = None if str(args.parquet).lower() == "none" else args.parquet
    return args


def main() -> None:
    args = parse_args()
    combined = f"{args.idxbin.rstrip('/')}_combined"
    shards = combined if args.combine else args.idxbin  # what validate checks

    def executor(stage: str, pipeline: list, tasks: int, depends: list, cpus: int = 4):
        """One stage: a Slurm job array waiting (afterok) for ``depends``, or a local run."""
        logging_dir = os.path.join(args.idxbin, f"_datatrove_logs_{stage}")
        if args.executor == "local":
            return LocalPipelineExecutor(pipeline, tasks=tasks, workers=args.workers, logging_dir=logging_dir)
        return MultiDependencySlurmExecutor(
            pipeline,
            tasks=tasks,
            workers=args.workers,
            job_name=f"{JOB_NAME}_{stage}",
            partition=args.partition,
            time=TIME,
            cpus_per_task=cpus,
            mem_per_cpu_gb=4,
            venv_path=args.venv,
            logging_dir=logging_dir,
            depends=depends[-1] if depends else None,
            extra_depends=depends[:-1],
        )

    # 1. tokenize
    tokenize = executor(
        "tokenize",
        [
            ParquetReader(
                args.input,
                glob_pattern="**/*.parquet",
                text_key="text",
                id_key="uuid",
                adapter=EmptyTextAdapter(metadata_keys=["quality_label"]),
            ),
            MegatronTokenizer(
                output_folder=args.idxbin,
                parquet_folder=args.parquet,
                tokenizer_name_or_path=args.tokenizer,
                vocab_size=args.vocab_size,
                bos_id=BOS_ID,
                eos_id=EOS_ID,
                bos_token="<BOS>",  # HF tokenizer.json only: check these tokens have BOS_ID / EOS_ID
                eos_token="<EOS>",
                quality_key="quality_label",
                target_shard_size=args.shard_size,
                num_threads=CPUS_PER_TASK if args.executor == "slurm" else None,
            ),
        ],
        args.tasks,
        depends=[],
        cpus=CPUS_PER_TASK,
    )
    # 2. verify: .bin/.idx against the tokenized parquet and the manifests; no special ids inside documents
    verify = executor(
        "verify",
        [MegatronOutputVerifier(args.idxbin, os.path.join(args.idxbin, "_verify"), args.parquet, args.tokenizer)],
        min(args.tasks, CHECK_TASKS),
        depends=[tokenize],
    )
    stages = [tokenize, verify]
    # 3. combine (optional): plans from the tokenizer manifests when it starts
    if args.combine:
        combine = executor(
            "combine",
            [MegatronShardMerger(None, combined, args.combine_target_size, lazy=True, idxbin_root=args.idxbin)],
            CHECK_TASKS,
            depends=[tokenize],
        )
        stages.append(combine)
    # 4. validate: every document of the final shards
    validate = executor(
        "validate",
        [
            MegatronShardValidator(
                shards,
                os.path.join(shards, "_validation"),
                args.vocab_size,
                BOS_ID,
                EOS_ID,
                lazy=True,
                manifest_root=None if args.combine else args.idxbin,
                combine_plan=os.path.join(combined, "combine_plan.json") if args.combine else None,
            )
        ],
        CHECK_TASKS,
        depends=[combine if args.combine else tokenize],
    )
    stages.append(validate)
    # 5. checks: totals across the stages -> pipeline_summary.json; fails if any check fails
    summary = MegatronTokenizeConfig(
        input=InputConfig(path=args.input),
        output=OutputConfig(idxbin=args.idxbin, parquet=args.parquet),
        tokenizer=TokenizerConfig(path=args.tokenizer, vocab_size=args.vocab_size, bos_id=BOS_ID, eos_id=EOS_ID),
        combine=CombineConfig(enabled=args.combine, output=combined),
    )
    checks = executor("checks", [MegatronPipelineChecks(summary)], 1, depends=[verify, validate], cpus=1)
    stages.append(checks)

    for stage in stages:  # slurm: submits each job array (dependencies first); local: runs each stage in turn
        if args.executor == "local" or stage.job_id is None:
            stage.run()


if __name__ == "__main__":
    main()
