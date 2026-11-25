#!/bin/bash
#SBATCH --job-name=megatron_tokenize
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --time=24:00:00
# Alternative to run.executor: slurm, for clusters where you get whole nodes: one sbatch job with N nodes.
# 1. tokenize: one copy per node, each runs its share of run.tasks (from SLURM_PROCID / SLURM_NTASKS);
#    keep run.tasks the same when resubmitting, finished tasks are skipped.
# 2. finish, on this node: verify, combine (if combine.enabled), validate (if validate.enabled) and the checks;
#    <output.idxbin>/pipeline_summary.json. The job ends with the exit code of the checks.
# Usually simpler: set run.executor: slurm and run the config from a login node (one job array per stage).
#   CONFIG=/path/config.yaml TASKS=256 sbatch run.slurm
set -euo pipefail
CONFIG="${CONFIG:?set CONFIG=<config.yaml>}"
PYTHON="${PYTHON:-python}"
srun --ntasks="${SLURM_NNODES}" --ntasks-per-node=1 --kill-on-bad-exit=1 \
    "${PYTHON}" -m datatrove.pipeline.tokens.megatron_config --config "${CONFIG}" --stage tokenize \
        --set run.tasks="${TASKS:-${SLURM_NNODES}}" --set run.executor=local
"${PYTHON}" -m datatrove.pipeline.tokens.megatron_config --config "${CONFIG}" --stage finish \
    --set run.tasks="${TASKS:-${SLURM_NNODES}}" --set run.executor=local --node-rank 0 --node-count 1
