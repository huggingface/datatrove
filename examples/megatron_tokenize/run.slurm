#!/bin/bash
#SBATCH --job-name=megatron_tokenize
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --time=24:00:00
# One copy per node; each copy runs its share of run.tasks (from SLURM_PROCID / SLURM_NTASKS), then the output is
# checked once. Keep run.tasks the same when resubmitting: finished tasks are skipped.
#   CONFIG=/path/config.yaml TASKS=256 sbatch run.slurm
set -euo pipefail
CONFIG="${CONFIG:?set CONFIG=<config.yaml>}"
PYTHON="${PYTHON:-python}"
srun --ntasks="${SLURM_NNODES}" --ntasks-per-node=1 --kill-on-bad-exit=1 \
    "${PYTHON}" -m datatrove.pipeline.tokens.megatron_config --config "${CONFIG}" \
        --set run.tasks="${TASKS:-${SLURM_NNODES}}"
IDXBIN=$("${PYTHON}" -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['output']['idxbin'])" "${CONFIG}")
PARQUET=$("${PYTHON}" -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['output'].get('parquet') or '')" "${CONFIG}")
"${PYTHON}" -m datatrove.pipeline.tokens.megatron_verify --idxbin "${IDXBIN}" ${PARQUET:+--parquet "${PARQUET}"} \
    --out "${IDXBIN}/verify.json"
