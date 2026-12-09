"""Text parquet -> Megatron .bin/.idx on Slurm, written with the datatrove blocks directly (like examples/tokenize_c4.py).

Stages, each one SlurmPipelineExecutor (one Slurm job array):
    1. tokenize  ParquetReader + MegatronTokenizer       -> <IDXBIN>/<bucket>/*.bin/.idx (+ tokenized parquet)
    2. verify    MegatronOutputVerifier                  -> <IDXBIN>/_verify/  (.bin/.idx vs parquet and manifests)
    3. combine   MegatronShardMerger       (optional)    -> <IDXBIN>_combined/ (merged shards)
    4. validate  MegatronShardValidator                  -> <shards>/_validation/ (every document)
    5. checks    MegatronPipelineChecks                  -> <IDXBIN>/pipeline_summary.json (passed: true/false)

verify and combine both start when tokenize ends, validate waits for combine, checks waits for verify and validate.
Run it on a login node; it returns once the jobs are submitted. The same pipeline from a YAML file: config.yaml here.

    python examples/megatron_tokenize/tokenize_megatron.py                      # settings below
    python examples/megatron_tokenize/tokenize_megatron.py --input /data/text --idxbin /data/idxbin --tasks 280
"""

import argparse
import os

from datatrove.executor.slurm import SlurmPipelineExecutor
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
COMBINE_TARGET_SIZE = "16GB"  # max .bin per merged shard; None = one merged shard per bucket
TARGET_SHARD_SIZE = "20GB"  # max .bin per tokenizer shard

TASKS = 140  # tokenize tasks (e.g. ~10 nodes x 14); keep it fixed when re-running
CHECK_TASKS = 32  # tasks of the verify, combine and validate stages
WORKERS = -1  # array tasks running at the same time (-1 = no limit)
CPUS_PER_TASK = 8  # CPUs per tokenize task (also its tokenizer threads)
PARTITION = "defq"
TIME = "24:00:00"
VENV = "/path/to/datadrove/.venv/bin/activate"  # environment the jobs activate (None = none)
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
    parser.add_argument("--tasks", type=int, default=TASKS)
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--partition", default=PARTITION)
    parser.add_argument("--venv", default=VENV, help="'none' = do not activate an environment")
    args = parser.parse_args()
    args.parquet = None if str(args.parquet).lower() == "none" else args.parquet
    args.venv = None if str(args.venv).lower() == "none" else args.venv
    return args


def main() -> None:
    args = parse_args()
    combined = f"{args.idxbin.rstrip('/')}_combined"
    shards = combined if args.combine else args.idxbin  # what validate checks
    slurm = {  # the same for every stage
        "workers": args.workers,
        "partition": args.partition,
        "time": TIME,
        "mem_per_cpu_gb": 4,
        "venv_path": args.venv,
    }

    # 1. tokenize
    tokenize = SlurmPipelineExecutor(
        job_name=f"{JOB_NAME}_tokenize",
        pipeline=[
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
                num_threads=CPUS_PER_TASK,
            ),
        ],
        tasks=args.tasks,
        cpus_per_task=CPUS_PER_TASK,
        logging_dir=os.path.join(args.idxbin, "_datatrove_logs_tokenize"),
        **slurm,
    )

    # 2. verify: .bin/.idx against the tokenized parquet and the manifests; no special ids inside documents
    verify = SlurmPipelineExecutor(
        job_name=f"{JOB_NAME}_verify",
        pipeline=[
            MegatronOutputVerifier(args.idxbin, os.path.join(args.idxbin, "_verify"), args.parquet, args.tokenizer)
        ],
        tasks=min(args.tasks, CHECK_TASKS),
        cpus_per_task=4,
        logging_dir=os.path.join(args.idxbin, "_datatrove_logs_verify"),
        depends=tokenize,
        **slurm,
    )

    # 3. combine (optional): plans from the tokenizer manifests when it starts
    if args.combine:
        combine = SlurmPipelineExecutor(
            job_name=f"{JOB_NAME}_combine",
            pipeline=[
                MegatronShardMerger(None, combined, args.combine_target_size, lazy=True, idxbin_root=args.idxbin)
            ],
            tasks=CHECK_TASKS,
            cpus_per_task=4,
            logging_dir=os.path.join(args.idxbin, "_datatrove_logs_combine"),
            depends=tokenize,  # runs at the same time as verify
            **slurm,
        )

    # 4. validate: every document of the final shards
    validate = SlurmPipelineExecutor(
        job_name=f"{JOB_NAME}_validate",
        pipeline=[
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
        tasks=CHECK_TASKS,
        cpus_per_task=4,
        logging_dir=os.path.join(args.idxbin, "_datatrove_logs_validate"),
        depends=combine if args.combine else tokenize,
        **slurm,
    )

    # 5. checks: totals across the stages -> pipeline_summary.json; the job fails if any check fails.
    # It waits for two jobs (validate and verify): SlurmPipelineExecutor takes one `depends`, so this stage uses
    # MultiDependencySlurmExecutor, a SlurmPipelineExecutor that also waits for `extra_depends`.
    summary = MegatronTokenizeConfig(
        input=InputConfig(path=args.input),
        output=OutputConfig(idxbin=args.idxbin, parquet=args.parquet),
        tokenizer=TokenizerConfig(path=args.tokenizer, vocab_size=args.vocab_size, bos_id=BOS_ID, eos_id=EOS_ID),
        combine=CombineConfig(enabled=args.combine, output=combined),
    )
    checks = MultiDependencySlurmExecutor(
        job_name=f"{JOB_NAME}_checks",
        pipeline=[MegatronPipelineChecks(summary)],
        tasks=1,
        cpus_per_task=1,
        logging_dir=os.path.join(args.idxbin, "_datatrove_logs_checks"),
        depends=validate,
        extra_depends=[verify],
        **{**slurm, "time": "02:00:00"},
    )

    # submits every job array: each executor first submits the ones it depends on
    checks.run()


if __name__ == "__main__":
    main()
