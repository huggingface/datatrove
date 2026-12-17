"""A pipeline step that runs a command, e.g. to submit the next Slurm jobs from a job (one-command pipelines)."""

import os
import subprocess

from datatrove.data import DocumentsPipeline
from datatrove.pipeline.base import PipelineStep
from datatrove.utils.logging import logger


# kept even with clean_slurm_env: where sbatch/sinfo find the Slurm configuration (on "configless" clusters the
# compute nodes have no slurm.conf, and the job gets SLURM_CONF pointing to the node's cached copy)
KEEP = {"SLURM_CONF", "SLURM_CONFIG_DIR"}


class RunCommand(PipelineStep):
    """Runs a command (no documents in or out). The task fails if the command fails.

    Args:
        command: the program and its arguments, e.g. ["python", "script.py", "--config", "c.yaml"]
        timeout: seconds before the command is stopped (None: no limit)
        clean_slurm_env: run the command without this job's SLURM_* variables (and RUN_OFFSET), so that a pipeline
            it starts submits its own jobs instead of acting as a task of this one. SLURM_CONF is kept
    """

    type = "🔧 - TOOLS"
    name = "▶️ run command"

    def __init__(self, command: list[str], timeout: float | None = None, clean_slurm_env: bool = True):
        super().__init__()
        self.command = [str(part) for part in command]
        self.timeout = timeout
        self.clean_slurm_env = clean_slurm_env

    def run(self, data: DocumentsPipeline = None, rank: int = 0, world_size: int = 1) -> DocumentsPipeline:
        logger.info(f"running: {' '.join(self.command)}")
        with self.track_time("command"):
            env = dict(os.environ)
            if self.clean_slurm_env:
                env = {k: v for k, v in env.items() if k in KEEP or not (k.startswith("SLURM_") or k == "RUN_OFFSET")}
            result = subprocess.run(self.command, capture_output=True, text=True, timeout=self.timeout, env=env)
        for line in (result.stdout + result.stderr).splitlines():
            logger.info(line)
        if result.returncode != 0:
            raise RuntimeError(f"command failed with exit code {result.returncode}: {' '.join(self.command)}")
        self.stat_update("commands")
        if data:
            yield from data
