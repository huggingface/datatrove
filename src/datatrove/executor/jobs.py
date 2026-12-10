from __future__ import annotations

import hashlib
import json
import math
import os
import random
import sys
import tempfile
import time
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from copy import deepcopy
from typing import Any

import dill
from dill import CONTENTS_FMODE

from datatrove.executor.base import DistributedEnvVars, PipelineExecutor
from datatrove.io import DataFolderLike, _get_true_fs, get_datafolder
from datatrove.pipeline.base import PipelineStep
from datatrove.utils.logging import add_task_logger, close_task_logger, log_pipeline, logger
from datatrove.utils.stats import PipelineStats


# Set on each launched Job to tell the worker which slice of `ranks_to_run.json` it owns.
ARRAY_INDEX_ENV_VAR = "DATATROVE_JOB_ARRAY_INDEX"
# Set on the coordinator Job so it takes the launcher path instead of submitting another coordinator.
COORDINATOR_ENV_VAR = "DATATROVE_JOB_COORDINATOR"
# Mirror of huggingface_hub._jobs_api.TERMINAL_JOB_STAGES, duplicated to avoid importing a private symbol.
_TERMINAL_JOB_STAGES = ("COMPLETED", "ERROR", "CANCELED", "DELETED")
_SUCCESS_JOB_STAGE = "COMPLETED"
# Consecutive transient inspect_job failures tolerated per Job before aborting (~5 min at default 15s poll).
_MAX_INSPECT_FAILURES = 20


def _owns_label(run_id: str) -> str:
    """Label a coordinator Job carries for each stage it runs (keys allow letters, digits, ``-`` and ``_``)."""
    return f"datatrove_owns_{run_id}"


class JobsPipelineExecutor(PipelineExecutor):
    """Execute a pipeline on Hugging Face Jobs.

    **Experimental**: this executor is experimental — it may change, break, or be removed
    in future releases without the usual deprecation cycle.

    Fans a datatrove pipeline out across a pool of Hugging Face Jobs, mirroring
    :class:`~datatrove.executor.slurm.SlurmPipelineExecutor` but launching Jobs with
    ``huggingface_hub.run_uv_job`` instead of calling ``sbatch``.

    :meth:`run` is three-phase: when it detects it is running *inside* a launched worker Job
    (the ``DATATROVE_JOB_ARRAY_INDEX`` env var is set) it runs its assigned block of ranks;
    inside the coordinator Job (``DATATROVE_JOB_COORDINATOR`` set) it launches and supervises
    the worker Jobs; otherwise it submits that coordinator Job and returns. All coordination happens
    through the shared fsspec ``logging_dir`` (``executor.pik``, ``ranks_to_run.json``,
    ``completions/``, ``stats/``), so it MUST point to a *remote* folder that both the
    launching machine and the Jobs can read/write (e.g. ``hf://buckets/<user>/<bucket>/...``
    (huggingface_hub>=1.6.0), ``hf://datasets/<repo>`` or ``s3://<bucket>``).

    Each Job runs ``launch_pickled_pipeline <logging_dir>/executor.pik`` in a ``uv``
    environment built from ``dependencies``; that rehydrates this executor and calls
    :meth:`run`, which — with ``DATATROVE_JOB_ARRAY_INDEX`` set — runs the Job's block of
    ranks. Concurrency (Slurm's ``%workers`` array throttle) is enforced by the supervisor's polling
    loop, which keeps at most ``workers`` Jobs alive at a time.

    Because completion is tracked with ``completions/{rank:05d}`` marker files, reruns are
    idempotent: already-completed ranks are skipped and only the Jobs for the remaining
    ranks are relaunched. This replaces Slurm's requeue / ``SIGUSR1`` handling, which has no
    Jobs equivalent. Jobs still queued or running from a previous launch are a different matter:
    each launch rewrites ``executor.pik`` and ``ranks_to_run.json``, which those Jobs would then
    read with the array index of the launch that submitted them, so :meth:`run` refuses to launch
    while any of them is live. It also refuses while a coordinator that runs the same stage is live, which
    makes relaunching a script you already launched a no-op. Each coordinator Job is labelled with every
    stage it runs, so this holds across ``depends=`` chains: an upstream stage that another coordinator is
    already running is waited for, not launched a second time. The checks read Job labels, and the
    Hub offers no conditional submit: launching the same script twice at the same instant can still
    get two coordinators through.

    **Fire-and-forget**: :meth:`run` submits one small Job — the coordinator — and returns, so nothing
    has to stay alive on the machine you launched from (this is what ``sbatch`` gives Slurm). That Job
    loads ``executor.pik`` like any worker but takes the launcher path, so submitting, the ``workers``
    throttle, the ``depends=`` wait, the retries and the stats merge all happen there. :meth:`run`
    returns the coordinator's Job id; follow it with ``hf jobs logs -f <job id>``. A stage with
    ``depends=`` is carried by the coordinator of the stage downstream of it, so calling :meth:`run` on
    the last stage alone starts the whole chain, each stage launching once the one before it finished.
    Calling :meth:`run` on each stage in turn, as with Slurm, works too: a later stage waits for the
    coordinator already running an earlier one. To watch a run instead of walking away, call
    :meth:`launch_job` *instead of* :meth:`run`: identical supervision, in your process, and Ctrl-C aborts
    it. It refuses to start while a coordinator Job of the run is live.

    [!] do not call :meth:`launch_job` from inside a launched Job: only the coordinator Job (the one
        without ``DATATROVE_JOB_ARRAY_INDEX``) submits.

    Args:
        pipeline: a list of PipelineStep and/or custom functions with arguments
            (data: DocumentsPipeline, rank: int, world_size: int).
        tasks: total number of tasks (the world_size to shard the pipeline over).
        workers: how many Jobs to run simultaneously. -1 (default) launches them all at
            once. This is the equivalent of Slurm's ``%workers`` array throttle, enforced
            by the supervisor's polling loop.
        logging_dir: where to save logs, stats, completions and the pickled executor.
            Must resolve to a *remote* datatrove.io.DataFolder (``hf://`` or ``s3://``).
            An ``hf://`` repo/bucket is created automatically (private) if it doesn't exist
            yet; an ``s3://`` bucket must already exist.
        flavor: Hugging Face Jobs hardware flavor for each Job (default ``"cpu-basic"``).
        image: optional Docker image for the Jobs. Defaults to the huggingface_hub uv
            image. A custom image must have ``uv`` installed.
        dependencies: pip requirements installed in each Job's ``uv`` environment (passed
            as ``uv run --with``). Must include datatrove and anything your pipeline steps
            import (e.g. ``["datatrove[io]", "datasets"]``). Defaults to ``["datatrove[io]"]``.
            A coordinator Job installs those of every stage of its ``depends`` chain merged, since it
            must import all of them to load the pickled chain.
            The coordinator Job needs a datatrove release that has the coordinator Job.
            A release older than this executor dies at unpickle time (the class doesn't exist in its
            env). One that has the executor but not the coordinator Job still supervises, but it
            ignores ``DATATROVE_JOB_COORDINATOR``: the workers get no ``secrets``, and failed ranks
            of the last stage leave the coordinator Job COMPLETED instead of ERROR.
        timeout: per-Job timeout, as seconds (int) or a string like ``"2h"`` / ``"30m"``.
        tasks_per_job: how many datatrove tasks each Job runs. Reduces the number of Jobs
            launched (default 1).
        depends: another JobsPipelineExecutor that must finish before this one starts. A dependency
            another coordinator runs is trusted once nothing of it is live and its completion markers are
            all there. A failed rerun of it with ``skip_completed=False`` leaves the earlier run's markers in
            place, so start a chain you recompute that way from its last stage, where the coordinator sees
            the dependency's own result.
        skip_completed: whether to skip tasks completed in previous runs (default True).
        randomize_start_duration: max seconds to randomly delay the start of each task.
        python: Python version for the Job's ``uv`` environment (e.g. ``"3.12"``). Defaults
            to the launching interpreter's ``major.minor``: the executor is dill-pickled, and
            dill ships functions as *bytecode*, which is not portable across Python versions —
            a mismatched worker interpreter fails at unpickle time with a segfault rather
            than an error. Pass an explicit version only if the Job environment really should
            differ (and matches where the pickle is loaded).
        namespace: Hugging Face namespace to launch the Jobs under (defaults to the
            authenticated user).
        labels: extra labels attached to each Job.
        token: Hugging Face token. Defaults to the locally saved login. Passed to each Job
            as the ``HF_TOKEN`` secret so it can read/write the logging_dir.
        secrets: extra secrets passed to each Job (merged with the ``HF_TOKEN`` secret; under
            :meth:`run`, an ``HF_TOKEN`` key must match ``token`` / the local login, whereas
            :meth:`launch_job` lets it override the workers' ``HF_TOKEN``).
        env: extra environment variables set in each Job (e.g. vLLM/sglang tuning knobs).
            User keys override the executor's defaults (``HF_HUB_DISABLE_PROGRESS_BARS``,
            ``PYTHONUNBUFFERED``); ``DATATROVE_JOB_ARRAY_INDEX`` and ``DATATROVE_JOB_COORDINATOR`` are
            reserved and rejected.
            Unlike ``secrets``, these values are persisted (in the shared logging_dir's
            ``executor.json``/``executor.pik``) — use ``secrets`` for anything sensitive.
        max_retries: how many times to relaunch a Job that ends in a non-success state
            within a single run (default 1). Ranks still failed after that are logged and
            left incomplete and the coordinator Job ends as ERROR (:meth:`launch_job` logs them
            and returns ``False``); rerun to resume. A dependent executor (``depends=``) fails fast
            on them instead.
        poll_interval: seconds between polls of the running Jobs (default 15).
        run_on_dependency_fail: if a ``depends`` job finishes with failed (permanently incomplete) tasks,
            continue anyway instead of raising. Default False (fail fast, like Slurm's ``afterok``).
        coordinator_flavor: flavor of the single coordinator Job that :meth:`run` submits. It only
            submits Jobs and polls, so the cheapest flavor is the right default.
        coordinator_timeout: timeout of the coordinator Job (default ``"7d"``). It must outlive the
            Jobs it supervises, for every stage of a ``depends=`` chain; if it expires nothing is lost,
            just rerun to resume. ``None`` means no timeout — but an abandoned coordinator then idles
            forever, and idle Jobs are billed.
        job_name: name used for logging and as a Job label (default ``"data_processing"``).

    Example:
        ```python
        from datatrove.executor import JobsPipelineExecutor
        from datatrove.pipeline.readers import HuggingFaceDatasetReader
        from datatrove.pipeline.writers import ParquetWriter

        JobsPipelineExecutor(
            pipeline=[
                HuggingFaceDatasetReader("stanfordnlp/imdb", dataset_options={"split": "train"}),
                ParquetWriter("hf://datasets/<user>/imdb-processed/data"),
            ],
            tasks=10,
            workers=4,
            logging_dir="hf://datasets/<user>/imdb-processed/logs",
            dependencies=["datatrove[io]", "datasets"],
            flavor="cpu-basic",
        ).run()
        ```

        :meth:`run` returns as soon as the coordinator Job is submitted. To follow the run, watch it in
        the terminal and be able to abort it, call :meth:`launch_job` instead.
    """

    def __init__(
        self,
        pipeline: list[PipelineStep | Callable],
        tasks: int,
        workers: int = -1,
        logging_dir: DataFolderLike = None,
        flavor: str = "cpu-basic",
        image: str | None = None,
        dependencies: list[str] | None = None,
        timeout: int | float | str | None = None,
        tasks_per_job: int = 1,
        depends: "JobsPipelineExecutor | None" = None,
        skip_completed: bool = True,
        randomize_start_duration: int = 0,
        python: str | None = None,
        namespace: str | None = None,
        labels: dict[str, str] | None = None,
        token: str | None = None,
        secrets: dict[str, Any] | None = None,
        env: dict[str, str] | None = None,
        max_retries: int = 1,
        poll_interval: int = 15,
        run_on_dependency_fail: bool = False,
        coordinator_flavor: str = "cpu-basic",
        coordinator_timeout: int | float | str | None = "7d",
        job_name: str = "data_processing",
    ):
        logger.warning("JobsPipelineExecutor is experimental: it may change, break, or be removed in future releases.")
        super().__init__(pipeline, logging_dir, skip_completed, randomize_start_duration)
        if self.logging_dir.is_local():
            raise ValueError(
                "JobsPipelineExecutor requires a remote logging_dir (e.g. hf://datasets/<repo> or "
                "s3://<bucket>) that both the launching machine and the Jobs can access. Got a local "
                f"path: {self.logging_dir.path!r}."
            )
        if tasks_per_job < 1:
            raise ValueError(f"tasks_per_job must be >= 1, got {tasks_per_job}.")
        if workers != -1 and workers < 1:
            raise ValueError(f"workers must be -1 (unlimited) or >= 1, got {workers}.")
        if env and ARRAY_INDEX_ENV_VAR in env:
            raise ValueError(f"env must not set {ARRAY_INDEX_ENV_VAR}: it is reserved for task addressing.")
        if env and COORDINATOR_ENV_VAR in env:
            raise ValueError(f"env must not set {COORDINATOR_ENV_VAR}: it is reserved for the coordinator Job.")
        self.tasks = tasks
        self.workers = workers
        self.flavor = flavor
        self.image = image
        self.dependencies = dependencies if dependencies is not None else ["datatrove[io]"]
        self.timeout = timeout
        self.tasks_per_job = tasks_per_job
        self.depends = depends
        # Default to the coordinator's interpreter: dill serializes functions as
        # version-specific bytecode, so a worker on a different minor version dies
        # at unpickle time with a tracebackless segfault (exit 139).
        self.python = python if python is not None else f"{sys.version_info.major}.{sys.version_info.minor}"
        self.namespace = namespace
        self.labels = labels
        self.token = token
        self.secrets = secrets
        self.env = env
        self.max_retries = max_retries
        self.poll_interval = poll_interval
        self.run_on_dependency_fail = run_on_dependency_fail
        self.coordinator_flavor = coordinator_flavor
        self.coordinator_timeout = coordinator_timeout
        self.job_name = job_name
        self._launched = False

    def run(self) -> str | None:
        """Run the pipeline.

        Three-phase: inside a launched worker Job (``DATATROVE_JOB_ARRAY_INDEX`` set) run the block of
        ranks assigned to that Job; inside the coordinator Job (``DATATROVE_JOB_COORDINATOR`` set)
        launch and supervise the pool, and any ``depends`` chain before it; otherwise submit that
        coordinator Job and return.

        Returns:
            The coordinator Job's id when one is submitted (``None`` if one was already running, or if
            this call ran ranks / supervised them instead).
        """
        if ARRAY_INDEX_ENV_VAR in os.environ:
            self._run_array_index(int(os.environ[ARRAY_INDEX_ENV_VAR]))
        elif COORDINATOR_ENV_VAR in os.environ:
            self._restore_secrets_from_env()
            if not self._supervise():
                # exit non-zero so the coordinator Job ends as ERROR, not COMPLETED
                raise RuntimeError(f"'{self.job_name}' finished with failed tasks; rerun to resume.")
        else:
            return self._launch_coordinator_job()

    def _run_array_index(self, array_index: int):
        """Run the block of ranks assigned to one Job, identified by its array index."""
        with self.logging_dir.open("ranks_to_run.json", "r") as f:
            all_ranks = json.load(f)
        start = array_index * self.tasks_per_job
        if start >= len(all_ranks):
            logger.info(f"Array index {array_index} has no ranks to run.")
            return
        # deepcopy the pipeline before each rank so per-rank stats and step state don't accumulate
        # across ranks that share this Job's process (mirrors LocalPipelineExecutor's workers==1 path).
        base_pipeline = self.pipeline
        for i in range(start, min(start + self.tasks_per_job, len(all_ranks))):
            self.pipeline = deepcopy(base_pipeline)
            self._run_for_rank(all_ranks[i])

    def launch_job(self) -> bool:
        """Fan this executor out across a pool of Hugging Face Jobs from this process, waiting on them.

        An alternative to :meth:`run` for watching a run in your terminal (Ctrl-C aborts it), not a
        companion to it: it refuses to start while a coordinator Job of the run is live, or while
        leftover worker Jobs are, since both would rewrite the files those Jobs read.

        Returns:
            ``False`` if some rank is still incomplete after its retries, ``True`` otherwise.
        """
        self._validate_chain()
        if COORDINATOR_ENV_VAR not in os.environ and self._coordinator_already_live(self._resolve_token()):
            raise RuntimeError(
                f"A coordinator Job is already running '{self.job_name}'. Follow it with `hf jobs logs -f "
                f"<job id>`, or cancel it and its live worker Jobs to supervise from here."
            )
        return self._supervise()

    def _supervise(self) -> bool:
        """Pickle this executor and fan it out across a pool of Hugging Face Jobs, waiting on them.

        Runs inside the coordinator Job, or locally through :meth:`launch_job` once its check passed.

        Returns:
            ``False`` if some rank is still incomplete after its retries, ``True`` otherwise. The
            coordinator turns ``False`` into a failed Job, so ``hf jobs ps`` reports the run as ERROR.
        """
        assert not self.depends or isinstance(self.depends, JobsPipelineExecutor), (
            "depends= must be a JobsPipelineExecutor"
        )
        token = self._resolve_token()
        if self.depends:
            # launch any unlaunched dependency, then wait for its completions
            depends_launched_here = not self.depends._launched
            depends_succeeded = True
            if depends_launched_here:
                logger.info(f'Launching dependency job "{self.depends.job_name}"')
                # its result, not just completions/: markers from an earlier run can outlive a failed rerun
                depends_succeeded = self.depends._supervise()
            while True:
                # completions/ is written by the remote Jobs, so drop the launcher's cached directory
                # listing before checking — a long-lived HfFileSystem otherwise keeps serving a stale
                # (pre-completion) listing and we would never see the Jobs finish.
                self.depends.logging_dir.fs.invalidate_cache()
                incomplete = self.depends.get_incomplete_ranks(skip_completed=True)
                if depends_launched_here:
                    if not incomplete and depends_succeeded:
                        break
                    # _supervise() blocks, so the dependency has finished; any ranks still incomplete have
                    # failed (retries exhausted). Don't wait forever.
                    outcome = (
                        f"{len(incomplete)}/{self.depends.world_size} tasks still incomplete"
                        if incomplete
                        else "a failed rank, though the completion markers left by an earlier run are all there"
                    )
                    if self.run_on_dependency_fail:
                        logger.warning(
                            f"Dependency '{self.depends.job_name}' finished with {outcome}; continuing anyway "
                            f"(run_on_dependency_fail=True)."
                        )
                        break
                    raise RuntimeError(
                        f"Dependency job '{self.depends.job_name}' finished with {outcome}. Rerun to resume, "
                        f"raise max_retries, or set run_on_dependency_fail=True to continue anyway."
                    )
                # launched by another coordinator. Its completion markers can predate the attempt it runs now
                # (a rerun with skip_completed=False keeps them), so trust them only once nothing of it is live.
                if self._dependency_is_live(token):
                    logger.info(
                        f"Dependency job still running ({len(incomplete)}/{self.depends.world_size} tasks left). "
                        f"Waiting..."
                    )
                    time.sleep(2 * 60)
                    continue
                # nothing of it is live: its coordinator finished, failed or was cancelled. Re-read the markers,
                # which it may have written since the check above, rather than idle until coordinator_timeout.
                self.depends.logging_dir.fs.invalidate_cache()
                incomplete = self.depends.get_incomplete_ranks(skip_completed=True)
                if not incomplete:
                    break
                if self.run_on_dependency_fail:
                    logger.warning(
                        f"Dependency '{self.depends.job_name}' ended with {len(incomplete)} incomplete task(s); "
                        f"continuing anyway (run_on_dependency_fail=True)."
                    )
                    break
                # a rerun goes through the launch check, which sees nothing live and launches the dependency
                raise RuntimeError(
                    f"Dependency '{self.depends.job_name}' has {len(incomplete)}/{self.depends.world_size} tasks "
                    f"incomplete and no Job of it is live any more. Rerun to resume: completed ranks are skipped."
                )
            self.depends = None  # avoid pickling the dependency chain

        self._ensure_logging_dir_repo()
        # completions/ may have been written remotely since this fs instance last listed it (shared
        # fsspec instances, same-process reruns) — refresh before deciding what to (re)launch, as the
        # depends-wait loop and _merge_stats already do.
        self.logging_dir.fs.invalidate_cache()
        ranks_to_run = self.get_incomplete_ranks()
        if len(ranks_to_run) == 0:
            logger.info(f"Skipping launch of {self.job_name} as all {self.tasks} tasks have already been completed.")
            self._launched = True
            if not self.logging_dir.isfile("stats.json"):
                self._merge_stats()  # a previous coordinator may have died after the last rank completed
            return True

        if COORDINATOR_ENV_VAR not in os.environ:
            # launch_job() checked before waiting on any dependency, and supervises without a labelled
            # coordinator: re-check right before rewriting the files a coordinator launched meanwhile would use
            found = self._find_live_jobs(token, stages=[self])[self._run_id]
            if found["coordinator"] or found["worker"]:
                raise RuntimeError(
                    f"Another launch of '{self.job_name}' started while this one waited "
                    f"({', '.join(found['coordinator'] + found['worker'])}); stopping before submitting its Jobs."
                )

        # this launch rewrites per-rank stats, so the merged summary is out of date until its final merge: drop it
        # now, so a supervisor that dies before merging leaves stats.json missing (rebuilt on the next run, above)
        # instead of describing an earlier run
        if self.logging_dir.isfile("stats.json"):
            self.logging_dir.rm("stats.json")

        # pickle ourselves; each Job rehydrates this via `launch_pickled_pipeline` and calls run()
        executor = deepcopy(self)
        # never persist credentials into the (shared) logging_dir: the Jobs get HF_TOKEN and any user
        # secrets as Job secrets instead (see _submit_array_index)
        executor.token = None
        executor.secrets = None
        with self.logging_dir.open("executor.pik", "wb") as executor_f:
            dill.dump(executor, executor_f, fmode=CONTENTS_FMODE)
        self.save_executor_as_json()
        with self.logging_dir.open("ranks_to_run.json", "w") as ranks_to_run_file:
            # saved once to avoid races: array index i owns ranks_to_run[i*tasks_per_job:(i+1)*tasks_per_job]
            json.dump(ranks_to_run, ranks_to_run_file)

        nb_jobs = math.ceil(len(ranks_to_run) / self.tasks_per_job)
        max_concurrent = self.workers if self.workers != -1 else nb_jobs
        pik_path = self.logging_dir.resolve_paths("executor.pik")

        logger.info(
            f"Launching {nb_jobs} Hugging Face Job(s) for '{self.job_name}' ({len(ranks_to_run)} tasks, "
            f"{self.tasks_per_job} per job, up to {max_concurrent} concurrent) on flavor '{self.flavor}'."
        )
        self._launched = True
        failed = self._launch_and_wait(nb_jobs, pik_path, max_concurrent, token)
        if failed:
            # don't merge: with skip_completed=False, markers left by a previous run could mask
            # this run's failed ranks and produce a stats.json mixing old and new per-rank data
            return False
        self._merge_stats()
        return True

    def _launch_coordinator_job(self) -> str | None:
        """Submit the one Job that supervises the run remotely, then return (fire-and-forget).

        The coordinator Job rehydrates this executor exactly like a worker does, but without
        ``DATATROVE_JOB_ARRAY_INDEX`` it takes the launcher path — so the ``workers`` throttle, the
        ``depends`` chain, the retries and the stats merge all happen in the cloud and this process is
        free to exit. Rerunning the script stays idempotent, and a coordinator that dies leaves every
        completed rank untouched (rerun the script, or call :meth:`launch_job`).

        It installs the ``dependencies`` of every stage of the chain merged, because unpickling the
        chain imports each stage's pipeline classes — a coordinator light enough for the last stage
        alone would fail to load the pickle of a stage needing ``vllm`` or ``spacy``. A heavy image is
        still pulled onto the coordinator, as it runs on this stage's ``image``: two stages asking for
        different images cannot both be served, which is warned about.

        Returns:
            The Job id, or ``None`` when a coordinator for this run is already live.
        """
        from huggingface_hub import run_uv_job

        from datatrove.tools import launch_pickled_pipeline

        assert not self.depends or isinstance(self.depends, JobsPipelineExecutor), (
            "depends= must be a JobsPipelineExecutor"
        )
        token = self._resolve_token()
        secrets = {"HF_TOKEN": token, **self._chain_secrets()}  # raises on a clash, before any side effect
        self._validate_chain()
        images = {stage.image for stage in self._chain() if stage.image}
        if len(images) > 1:
            logger.warning(
                f"The stages of this chain ask for different images ({sorted(images)}), but the coordinator "
                f"runs on this stage's {self.image!r}. Give it dependencies that can import every stage, or "
                f"run the stages with separate `run()` calls."
            )
        if self._coordinator_already_live(token):
            self._launched = True
            return None
        self._ensure_logging_dir_repo()
        self._dump_coordinator_pickle()
        job = run_uv_job(
            launch_pickled_pipeline.__file__,  # same entrypoint as a worker: the env decides the role
            script_args=[self.logging_dir.resolve_paths("executor.pik")],
            dependencies=self._coordinator_dependencies,
            python=self.python,
            image=self.image,
            env={
                "HF_HUB_DISABLE_PROGRESS_BARS": "1",
                "PYTHONUNBUFFERED": "1",
                **(self.env or {}),
                # deliberately no DATATROVE_JOB_ARRAY_INDEX: this Job launches Jobs, it runs no rank
                COORDINATOR_ENV_VAR: "1",
            },
            secrets=secrets,
            flavor=self.coordinator_flavor,
            timeout=self.coordinator_timeout,
            labels={
                **self._run_labels,
                "datatrove_role": "coordinator",
                # every stage this coordinator runs, so a launcher of any of them can see it is taken
                **{_owns_label(stage._run_id): "1" for stage in self._owned_stages()},
            },
            namespace=self.namespace,
            token=token,
        )
        self._launched = True
        logger.info(
            f"Launched coordinator Job {job.id} ({job.url}) for '{self.job_name}' on flavor "
            f"'{self.coordinator_flavor}'. It submits and supervises the worker Jobs from there, so this "
            f"process can exit. Follow it with `hf jobs logs -f {job.id}`."
        )
        return job.id

    def _chain(self) -> Iterator["JobsPipelineExecutor"]:
        """This executor, then each ``depends`` stage upstream of it."""
        stage = self
        while stage is not None:
            yield stage
            stage = stage.depends

    def _owned_stages(self) -> list["JobsPipelineExecutor"]:
        """The stages a launch from here runs itself: this one, then each upstream one until another runs it."""
        owned = []
        for stage in self._chain():
            if stage is not self and stage._launched:
                break
            owned.append(stage)
        return owned

    def _validate_chain(self):
        """Reject ``depends=`` chains that one supervisor cannot run correctly, before any side effect."""
        stages = list(self._chain())
        pythons = {stage.python for stage in stages}
        if len(pythons) > 1:
            # one supervisor writes every stage's worker pickle with its own interpreter, and dill bytecode
            # does not load across Python versions: the workers would die at unpickle time
            raise ValueError(
                f"The stages of this depends= chain ask for different python versions ({sorted(pythons)}), "
                f"but one supervisor pickles them all. Use the same python for every stage."
            )
        namespaces = {stage.namespace for stage in stages}
        if len(namespaces) > 1:
            # the live-run check finds a coordinator through the namespace it runs in; with several, a
            # launcher of one stage could miss the coordinator of another that already runs it
            raise ValueError(
                f"The stages of this depends= chain use different namespaces ({sorted(map(str, namespaces))}). "
                f"Run every stage in the same namespace."
            )
        seen_dirs: dict[str, str] = {}
        for stage in stages:
            if stage._run_id in seen_dirs:
                raise ValueError(
                    f"The stages of this depends= chain share the same logging_dir ({stage.logging_dir.path!r} "
                    f"for {seen_dirs[stage._run_id]!r} and {stage.job_name!r}). Give each stage its own logging_dir."
                )
            seen_dirs[stage._run_id] = stage.job_name

    def _resolve_token(self) -> str:
        from huggingface_hub import get_token

        token = self.token or get_token()
        if token is None:
            raise ValueError(
                "No Hugging Face token found. Log in with `hf auth login` or pass token=... so the Jobs "
                "can read/write the logging_dir."
            )
        return token

    def _chain_secrets(self) -> dict[str, str]:
        """Secrets of every stage, so the coordinator can hand each stage its own.

        They all reach the coordinator as env vars, so one name cannot carry two values — including
        ``HF_TOKEN``: every stage's ``token=`` (or local login) and any ``HF_TOKEN`` secret must agree,
        because the coordinator Job has only one ``HF_TOKEN``.
        """
        from huggingface_hub import get_token

        secrets: dict[str, str] = {}
        for stage in self._chain():
            stage_secrets = dict(stage.secrets or {})
            token = stage.token or get_token()
            if token and "HF_TOKEN" in stage_secrets and stage_secrets["HF_TOKEN"] != token:
                raise ValueError(
                    f"Stage {stage.job_name!r} passes a different HF_TOKEN in secrets= than token= (or the local "
                    "login): the coordinator Job has only one HF_TOKEN. Use one token via token=... (without a "
                    "different HF_TOKEN in secrets=), or use launch_job()."
                )
            if token and "HF_TOKEN" not in stage_secrets:
                stage_secrets["HF_TOKEN"] = token
            for key, value in stage_secrets.items():
                if secrets.setdefault(key, value) != value:
                    if key == "HF_TOKEN":
                        raise ValueError(
                            "The stages of this depends= chain use different Hugging Face tokens (token=, an "
                            "HF_TOKEN secret, or else the local login), but a coordinator Job has only one. "
                            "Use the same token for every stage."
                        )
                    raise ValueError(f"Secret {key!r} has different values in two stages of the depends= chain.")
        return secrets

    def _dump_coordinator_pickle(self):
        """Write ``executor.pik`` for the coordinator Job: the whole ``depends`` chain, without credentials.

        The coordinator runs :meth:`_supervise`, which launches and waits on each upstream stage in
        order, exactly as a local :meth:`launch_job` does. Secret *names* are kept so the coordinator can
        read the values back from its own environment (they reach it as Job secrets).
        """
        executor = deepcopy(self)
        for stage in executor._chain():
            stage._secret_keys = sorted(stage.secrets or {})
            stage.token = None
            stage.secrets = None
        with self.logging_dir.open("executor.pik", "wb") as executor_f:
            dill.dump(executor, executor_f, fmode=CONTENTS_FMODE)

    def _restore_secrets_from_env(self):
        """Inside the coordinator Job: rebuild each stage's ``secrets`` from the Job's environment."""
        for stage in self._chain():
            keys = getattr(stage, "_secret_keys", [])
            stage.secrets = {key: os.environ[key] for key in keys if key in os.environ} or None

    @property
    def _coordinator_dependencies(self) -> list[str]:
        """The requirements of every stage of the chain, merged, so the coordinator can load them all."""
        merged: list[str] = []
        for stage in self._chain():
            merged += [requirement for requirement in stage.dependencies if requirement not in merged]
        return merged

    @property
    def _run_id(self) -> str:
        """Short hash identifying the run this stage belongs to.

        The ``logging_dir`` is what a run coordinates through, so its path is the identity. Unlike
        ``job_name`` and user labels, it cannot drift between two launches of the same run, and it
        survives the pickle unchanged.
        """
        return hashlib.sha1(self.logging_dir.path.encode()).hexdigest()[:12]

    @property
    def _run_labels(self) -> dict[str, str]:
        """Labels every Job of this stage carries, identifying the run it belongs to."""
        return {
            # user labels come first: the reserved keys below must survive them, or a relaunch could be
            # talked into labelling itself as another run and start a second coordinator
            **(self.labels or {}),
            "datatrove_job_name": self.job_name,
            "datatrove_logging_dir": self._run_id,
        }

    def _coordinator_already_live(self, token: str) -> bool:
        """Whether this stage is already running, planning around the rest of its chain; raises if unsafe.

        Walking from this stage upstream:

        - a live coordinator that runs this stage makes the launch a no-op: two would run the same ranks;
        - an upstream stage that a live coordinator runs (``a.run(); b.run()``, or a chain launched from a
          later stage) is left to it: this launch waits for it rather than launching it a second time;
        - live workers with no coordinator running their stage are left over from an earlier launch: a
          launch would rewrite the ``executor.pik`` and ``ranks_to_run.json`` they read, array index and
          all, sending them to the wrong ranks. Only cancelling them fixes it, so this says so and stops.

        An upstream stage nobody is running is launched here, even if this process launched it before:
        a coordinator that failed is not coming back.
        """
        live = self._find_live_jobs(token)
        for stage in self._chain():
            found = live[stage._run_id]
            if found["coordinator"]:
                if stage is self:
                    logger.warning(
                        f"A coordinator Job already runs '{self.job_name}' ({', '.join(found['coordinator'])}); "
                        f"not launching a second one, as two would run the same ranks. To relaunch, cancel it "
                        f"and its live worker Jobs (a relaunch refuses to start while they are live), one "
                        f"`hf jobs cancel <job id>` each: {', '.join(found['coordinator'] + found['worker'])}, "
                        f"plus the workers of any upstream stage it is running (`hf jobs ps`)."
                    )
                    return True
                logger.info(
                    f"'{stage.job_name}' is already running under coordinator Job {found['coordinator'][0]}; "
                    f"'{self.job_name}' will wait for it."
                )
                stage._launched = True
                break
            if found["worker"]:
                raise RuntimeError(
                    f"{len(found['worker'])} Job(s) of an earlier launch of '{stage.job_name}' are still live "
                    f"({', '.join(found['worker'])}). Wait for them, or cancel each with `hf jobs cancel "
                    f"<job id>` — ranks they already completed are skipped by the next launch anyway."
                )
            if stage is not self:
                stage._launched = False
        return False

    def _dependency_is_live(self, token: str) -> bool:
        """Whether any Job still works on ``depends``: a coordinator that runs it, or one of its workers.

        Called while waiting, where the safe answer to a failed listing is "still live": keep polling (the
        wait is bounded by ``coordinator_timeout``) rather than end a long wait on one Hub error.
        """
        try:
            found = self._find_live_jobs(token, stages=[self.depends])[self.depends._run_id]
        except RuntimeError as e:
            logger.warning(
                f"Could not check whether '{self.depends.job_name}' is still running ({e.__cause__!r}); waiting."
            )
            return True
        return bool(found["coordinator"] or found["worker"])

    def _find_live_jobs(self, token: str, stages: list | None = None) -> dict[str, dict[str, list[str]]]:
        """Not-yet-finished Jobs of each stage, by the stage's run id: the coordinators that run it, and its workers.

        Two launchers of one stage would launch the same ranks twice, and workers left over from an
        earlier launch would read a rewritten ``ranks_to_run.json`` — so a launch asks this first. Only
        the ``logging_dir`` hash identifies a stage: matching on ``job_name`` or user labels too would let
        a renamed relaunch slip past. A coordinator runs its own stage (``datatrove_logging_dir``) and
        every upstream stage it carries one ``datatrove_owns_<hash>`` label for.

        ``huggingface_hub`` >= 2.0 filters by label server-side and paginates, so two small requests per
        stage are enough (a chain runs in one namespace, see :meth:`_validate_chain`). The labels are still
        matched here, so a Hub that ignored the filter would only
        cost a bigger listing, never a wrong answer. Each listing is materialized inside the ``try``, as
        ``list_jobs`` is a lazy generator whose errors would otherwise escape it. Failing to list is fatal
        on purpose: guessing "nothing live" is the expensive failure here. Terminal stages are filtered
        here rather than with ``status=``, so that a stage the Hub later adds counts as live instead of
        quietly allowing a second launcher.
        """
        from huggingface_hub import list_jobs

        stages = list(self._chain()) if stages is None else stages
        queries = [
            {key: value}
            for stage in stages
            for key, value in (("datatrove_logging_dir", stage._run_id), (_owns_label(stage._run_id), "1"))
        ]
        try:
            listed = {
                job.id: job
                for labels in queries
                for job in list(list_jobs(labels=labels, namespace=self.namespace, token=token))
            }
        except Exception as e:
            raise RuntimeError(
                "Could not list Jobs to check whether this run is already live; refusing to launch, since "
                "a second launcher would run the same ranks twice. Try again, or check with `hf jobs ps`."
            ) from e
        live: dict[str, dict[str, list[str]]] = {stage._run_id: {"coordinator": [], "worker": []} for stage in stages}
        for job in listed.values():
            if getattr(job.status, "stage", None) in _TERMINAL_JOB_STAGES:
                continue
            labels = job.labels or {}
            is_coordinator = labels.get("datatrove_role") == "coordinator"
            for run_id, found in live.items():
                if labels.get("datatrove_logging_dir") == run_id:
                    found["coordinator" if is_coordinator else "worker"].append(job.id)
                elif is_coordinator and labels.get(_owns_label(run_id)) == "1":
                    found["coordinator"].append(job.id)
        return live

    def _ensure_logging_dir_repo(self):
        """Create the Hub repo/bucket backing an ``hf://`` logging_dir if it doesn't exist yet.

        The *output* repo auto-creates via its writer, but nothing creates the logging repo — without
        this, a fresh run crashes on the very first ``completions/`` listing with "repository not
        found". Non-hf filesystems (e.g. ``s3://``) are left untouched: the bucket must already exist.
        """
        from huggingface_hub import HfFileSystem, create_bucket, create_repo

        if not isinstance(_get_true_fs(self.logging_dir.fs), HfFileSystem):
            return
        # DirFileSystem stripped the protocol: "buckets/<ns>/<bucket>/..." or "[<type>s/]<ns>/<repo>[@rev]/..."
        parts = self.logging_dir.path.split("/")
        if parts[0] == "buckets":
            create_bucket("/".join(parts[1:3]), private=True, exist_ok=True, token=self.token)
        else:
            repo_type, offset = {"datasets": ("dataset", 1), "spaces": ("space", 1)}.get(parts[0], ("model", 0))
            repo_id = "/".join(parts[offset : offset + 2]).split("@", 1)[0]
            create_repo(repo_id, private=True, repo_type=repo_type, exist_ok=True, token=self.token)

    def save_executor_as_json(self, indent: int = 4):
        """Same as the base version, but never persists credentials into the (shared) logging_dir."""
        token, secrets = self.token, self.secrets
        self.token = self.secrets = None
        try:
            super().save_executor_as_json(indent=indent)
        finally:
            self.token, self.secrets = token, secrets

    def _submit_array_index(self, array_index: int, pik_path: str, token: str) -> str:
        """Launch a single Hugging Face Job for one array index; returns its job id."""
        from huggingface_hub import run_uv_job

        from datatrove.tools import launch_pickled_pipeline

        job = run_uv_job(
            launch_pickled_pipeline.__file__,  # uploaded + run as `uv run launch_pickled_pipeline.py <pik>`
            script_args=[pik_path],
            dependencies=self.dependencies,
            python=self.python,
            image=self.image,
            env={
                "HF_HUB_DISABLE_PROGRESS_BARS": "1",
                "PYTHONUNBUFFERED": "1",
                **(self.env or {}),
                # last so user env can never clobber task addressing (also rejected at init)
                ARRAY_INDEX_ENV_VAR: str(array_index),
            },
            secrets={"HF_TOKEN": token, **(self.secrets or {})},
            flavor=self.flavor,
            timeout=self.timeout,
            labels={
                **self._run_labels,
                "datatrove_role": "worker",
                "datatrove_array_index": str(array_index),
            },
            namespace=self.namespace,
            token=token,
        )
        logger.info(f"Launched array index {array_index} as Job {job.id} ({job.url}).")
        return job.id

    def _launch_and_wait(self, nb_jobs: int, pik_path: str, max_concurrent: int, token: str) -> list[int]:
        """Local window-manager: keep at most ``max_concurrent`` Jobs live until every index finishes.

        Returns the array indices that still failed after ``max_retries``.
        """
        from huggingface_hub import inspect_job
        from huggingface_hub.errors import HfHubHTTPError

        pending: deque[int] = deque(range(nb_jobs))
        running: dict[str, int] = {}  # job_id -> array_index
        retries: dict[int, int] = {}
        inspect_failures: dict[str, int] = {}
        failed: list[int] = []

        def fill():
            while pending and len(running) < max_concurrent:
                idx = pending.popleft()
                running[self._submit_array_index(idx, pik_path, token)] = idx

        fill()
        while running:
            time.sleep(self.poll_interval)
            for job_id in list(running):
                try:
                    job = inspect_job(job_id=job_id, namespace=self.namespace, token=token)
                except Exception as e:
                    if isinstance(e, (AttributeError, TypeError)):
                        raise
                    code = getattr(getattr(e, "response", None), "status_code", None)
                    if (
                        isinstance(e, HfHubHTTPError)
                        and code is not None
                        and 400 <= code < 500
                        and code not in (408, 429)
                    ):
                        raise
                    inspect_failures[job_id] = inspect_failures.get(job_id, 0) + 1
                    if inspect_failures[job_id] >= _MAX_INSPECT_FAILURES:
                        logger.error(
                            f"Could not inspect Job {job_id} (array index {running[job_id]}) "
                            f"{_MAX_INSPECT_FAILURES} times in a row ({e!r}); aborting supervision. "
                            f"Worker Job(s) may still be running: {', '.join(running)}."
                        )
                        raise
                    logger.warning(
                        f"Could not inspect Job {job_id} (array index {running[job_id]}) "
                        f"({inspect_failures[job_id]}/{_MAX_INSPECT_FAILURES}, {e!r}); will retry on next poll."
                    )
                    continue
                inspect_failures.pop(job_id, None)
                stage = job.status.stage
                if stage not in _TERMINAL_JOB_STAGES:
                    continue
                idx = running.pop(job_id)
                if stage == _SUCCESS_JOB_STAGE:
                    logger.info(f"Job {job_id} (array index {idx}) completed.")
                elif retries.get(idx, 0) < self.max_retries:
                    retries[idx] = retries.get(idx, 0) + 1
                    logger.warning(
                        f"Job {job_id} (array index {idx}) ended as {stage}; "
                        f"resubmitting ({retries[idx]}/{self.max_retries})."
                    )
                    pending.append(idx)
                else:
                    logger.error(
                        f"Job {job_id} (array index {idx}) failed as {stage} after {retries.get(idx, 0)} retries."
                    )
                    failed.append(idx)
            fill()

        if failed:
            logger.warning(
                f"{len(failed)} Job(s) failed after retries (array indices {failed}). Incomplete ranks will be "
                f"retried on the next run (completed ranks are skipped)."
            )
        return failed

    def _merge_stats(self):
        """Merge per-rank stats into ``stats.json`` once every task is complete."""
        # the Jobs wrote completions/ + stats/ remotely; refresh the launcher's cached listing first
        self.logging_dir.fs.invalidate_cache()
        # check the actual completion markers even when skip_completed=False
        incomplete = self.get_incomplete_ranks(range(self.world_size), skip_completed=True)
        if incomplete:
            logger.warning(
                f"{len(incomplete)}/{self.world_size} tasks still incomplete; not merging stats. Rerun to resume."
            )
            return
        total_stats = PipelineStats()
        for rank in range(self.world_size):
            with self.logging_dir.open(f"stats/{rank:05d}.json", "r") as f:
                total_stats += PipelineStats.from_json(json.load(f))
        with self.logging_dir.open("stats.json", "wt") as f:
            total_stats.save_to_disk(f)
        logger.success(total_stats.get_repr(f"All {self.world_size} tasks."))

    def _run_for_rank(self, rank: int, local_rank: int = 0, node_rank: int = -1) -> PipelineStats:
        """Run one rank, logging to a local tempdir and uploading the log to ``logging_dir`` on finish.

        Overrides the base method because the remote (object-store) ``logging_dir`` is a poor target for
        the incrementally-written task log; per-rank stats and the completion marker are still written
        straight to ``logging_dir``. Mirrors ``RayPipelineExecutor._run_for_rank``.
        """
        if self.is_rank_completed(rank):
            logger.info(f"Skipping {rank=} as it has already been completed.")
            return PipelineStats()

        self._set_distributed_environment(node_rank)
        if self.randomize_start_duration > 0:
            time.sleep(random.randint(0, self.randomize_start_duration))

        # log locally and upload the log to logging_dir once the pipeline finishes
        local_logs_dir = get_datafolder(f"{tempfile.gettempdir()}/datatrove_jobs_logs")
        logfile = add_task_logger(local_logs_dir, rank, local_rank, node_rank=node_rank)
        log_pipeline(self.pipeline)

        stats = PipelineStats()
        try:
            # pipe data from one step to the next
            pipelined_data = None
            for pipeline_step in self.pipeline:
                if callable(pipeline_step):
                    pipelined_data = pipeline_step(pipelined_data, rank, self.world_size)
                elif isinstance(pipeline_step, Sequence) and not isinstance(pipeline_step, str):
                    pipelined_data = pipeline_step
                else:
                    raise ValueError
            if pipelined_data:
                deque(pipelined_data, maxlen=0)

            logger.success(f"Processing done for {rank=}")

            stats = PipelineStats(self.pipeline)
            if node_rank <= 0:
                with self.logging_dir.open(f"stats/{rank:05d}.json", "w") as f:
                    stats.save_to_disk(f)
                logger.info(stats.get_repr(f"Task {rank}"))
                self.mark_rank_as_completed(rank)
        except Exception as e:
            logger.exception(e)
            raise e
        finally:
            close_task_logger(logfile)
            with (
                local_logs_dir.open(f"logs/task_{rank:05d}.log", "r") as f,
                self.logging_dir.open(f"logs/task_{rank:05d}.log", "w") as f_out,
            ):
                f_out.write(f.read())
        return stats

    def get_distributed_env(self, node_rank: int = -1) -> DistributedEnvVars:
        """Distributed env vars for the JOBS executor (each Job is a single node)."""
        return DistributedEnvVars(
            datatrove_node_ips="localhost",
            datatrove_cpus_per_task="-1",
            datatrove_mem_per_cpu="-1",
            datatrove_gpus_on_node="-1",
            datatrove_executor="JOBS",
        )

    @property
    def world_size(self) -> int:
        return self.tasks
