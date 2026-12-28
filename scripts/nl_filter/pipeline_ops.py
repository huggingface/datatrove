"""
Run bookkeeping for scripts/nl_filter/filter_nl_multilingual.py: where a batch's files go, the checks before
anything is submitted, the run manifest, and the batch report.

A batch is one run of the pipeline on one source: <SOURCE>/<run_name> (e.g. cc/batch_2026-12-16). Every file of a
batch carries both names, so sources and batches never overwrite or skip each other:
    filtered/<SOURCE>/<run>/<language>/      kept pages, before dedup
    removed/<SOURCE>/<run>/<reason>/...      dropped pages, by reason (url_dedup, exact_dedup, near_dedup: duplicates)
    minhash/<SOURCE>/<run>/<language>/       dedup work files (url/, exact/, signatures/, buckets/, remove_ids/)
    doc_extractor/<SOURCE>/<language>/<run>/ final pages (input of Run 2, the tokenization)
    logs/<SOURCE>/<run>/                     Slurm logs, stats, manifest.json, report.md
        filter/  launch/  finish/  dedup/<language>/<job>/
    minhash_index/<language>/                MinHash signatures of every batch so far (all sources)
    url_index/<language>/                    URL hashes of every batch so far
    exact_index/<language>/                  text hashes of every batch so far
    dedup.lock                               the batch that is deduplicating now (one at a time)
    history.jsonl                            one line per batch (updated by --report)
"""

import datetime
import gzip
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys

from loguru import logger

from datatrove.io import get_datafolder


NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
WEB, NON_WEB = "web", "non_web"
NON_WEB_FORMATS = ("jsonl", "parquet")
DEFAULT_GLOBS = {WEB: "**/*.warc*", "jsonl": "**/*.jsonl*", "parquet": "**/*.parquet"}
PACKAGES = ("datatrove", "trafilatura", "fasttext-numpy2-wheel", "pyarrow", "tldextract", "ftfy", "loguru")
GLOTLID_FILE = "cis-lmu_glotlid_model_v3.bin"


# ---------------------------------------------------------------- names and folders


def _name(config: dict, key: str, example: str, value: str | None = None) -> str:
    name = str(value if value is not None else config.get(key) or "").strip()
    if not NAME_RE.match(name):
        raise ValueError(f"{key} {name!r}: set a name like {example} (letters, digits, '.', '_', '-' only)")
    return name


def run_name(config: dict) -> str:
    """The name of this batch, e.g. batch_2026-12-16."""
    return _name(config, "run_name", "batch_2026-12-16")


def source_name(config: dict) -> str:
    """The name of the data source, e.g. cc. Its files are read from <root>/raw/<source>/."""
    return _name(config, "input.source", "cc", config["input"].get("source"))


def source_type(config: dict) -> str:
    """web: WARC files (html -> Trafilatura) | non_web: jsonl/parquet that already holds plain text."""
    kind = config["input"].get("type", WEB)
    if kind not in (WEB, NON_WEB):
        raise ValueError(f"input.type {kind!r}: use {WEB} or {NON_WEB}")
    if kind == NON_WEB and config["input"].get("format", "jsonl") not in NON_WEB_FORMATS:
        raise ValueError(f"input.format {config['input'].get('format')!r}: use one of {NON_WEB_FORMATS}")
    return kind


def input_folder(config: dict) -> str:
    """<root>/raw/<source>, or input.path when it is set."""
    if config["input"].get("path"):
        return config["input"]["path"]
    return f"{config['input']['root'].rstrip('/')}/raw/{source_name(config)}"


def input_glob(config: dict) -> str:
    if config["input"].get("glob"):
        return config["input"]["glob"]
    if source_type(config) == WEB:
        return DEFAULT_GLOBS[WEB]
    return DEFAULT_GLOBS[config["input"].get("format", "jsonl")]


def batch_paths(config: dict) -> dict[str, str]:
    """Every folder of this batch (see the module docstring)."""
    out, batch = config["output"].rstrip("/"), f"{source_name(config)}/{run_name(config)}"
    return {
        "output_root": out,
        "filtered": f"{out}/filtered/{batch}",
        "removed": f"{out}/removed/{batch}",
        "minhash": f"{out}/minhash/{batch}",
        "logs": f"{out}/logs/{batch}",
        "output": f"{out}/doc_extractor/{source_name(config)}",  # + /<language>/<run>
        "index": f"{out}/minhash_index",  # + /<language>
        "url_index": f"{out}/url_index",  # + /<language>
        "exact_index": f"{out}/exact_index",  # + /<language>
        "lock": f"{out}/dedup.lock",
        "history": f"{out}/history.jsonl",
    }


def index_name(config: dict) -> str:
    """Name of this batch's files in the MinHash index (unique across sources)."""
    return f"{source_name(config)}-{run_name(config)}"


# ---------------------------------------------------------------- batch lock


def read_lock(config: dict) -> dict | None:
    """The batch that holds the dedup lock, or None."""
    path = batch_paths(config)["lock"]
    if not os.path.isfile(path):
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {"source": "?", "run_name": "?", "note": f"unreadable lock file {path}"}


def acquire_lock(config: dict, force: bool = False) -> tuple[bool, str]:
    """Takes the dedup lock for this batch.

    Batches must be deduplicated one after the other: the indexes (minhash_index/, url_index/, exact_index/) get a
    batch's hashes only at the end of its dedup, so two batches at the same time would not see each other's pages.
    The same batch can take the lock again (resume).

    Args:
        force: take the lock even if another batch holds it

    Returns:
        (ok, message)
    """
    me = {"source": source_name(config), "run_name": run_name(config)}
    held = read_lock(config)
    if held and {k: held.get(k) for k in me} != me and not force:
        return False, (
            f"batch {held.get('source')}/{held.get('run_name')} is still deduplicating (lock {batch_paths(config)['lock']},"
            f" taken {held.get('created_at')}). Wait for it to finish (its report releases the lock), or, if it was"
            " stopped for good, add --force"
        )
    path = batch_paths(config)["lock"]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(
            {
                **me,
                "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                "host": socket.gethostname(),
                "taken_from": f"{held.get('source')}/{held.get('run_name')}" if held and force else None,
            },
            f,
            indent=2,
        )
    return True, f"dedup lock taken: {path}"


def release_lock(config: dict) -> bool:
    """Releases the dedup lock if this batch holds it. Returns True if it was released."""
    held = read_lock(config)
    if held and held.get("source") == source_name(config) and held.get("run_name") == run_name(config):
        os.remove(batch_paths(config)["lock"])
        return True
    return False


def add_job_ids(config: dict, jobs: dict[str, str]) -> None:
    """Records the Slurm job ids of this batch in the lock (to find them with squeue/sacct)."""
    path = batch_paths(config)["lock"]
    held = read_lock(config)
    if not held or held.get("source") != source_name(config) or held.get("run_name") != run_name(config):
        return
    held.setdefault("jobs", {}).update(jobs)
    with open(path, "w") as f:
        json.dump(held, f, indent=2)


# ---------------------------------------------------------------- checks before submitting


def _sinfo(args: list[str]) -> str | None:
    """Output of sinfo, or None if Slurm's commands are not available here."""
    if not shutil.which("sinfo"):
        return None
    result = subprocess.run(["sinfo", "-h", *args], capture_output=True, text=True, timeout=30)
    return result.stdout if result.returncode == 0 else ""


def low_memory_nodes(config: dict) -> list[tuple[str, int, int]]:
    """Nodes of the partition with free CPUs but not enough free memory (as the node itself reports it) for the
    tasks Slurm could put there: (node, free CPUs, free GB). Slurm here does not count memory, so it places tasks on
    nodes whose memory is held by other users' jobs, where our tasks ran ~100x slower. Nodes already excluded are
    left out. [] if sinfo is not available."""
    slurm = config["slurm"]
    out = _sinfo(["-N", "-p", slurm["partition"], "-o", "%n %C %e"]) if slurm.get("partition") else None
    excluded = set(str((slurm.get("sbatch_args") or {}).get("exclude", "")).split(",")) | set(
        slurm.get("avoid_nodes") or []
    )
    cpus, task_gb = (
        max(1, int(slurm.get("cpus_per_task") or 1)),
        slurm.get("mem_per_cpu_gb", 2) * (slurm.get("cpus_per_task") or 1),
    )
    found = {}
    for line in (out or "").splitlines():
        parts = line.split()
        if len(parts) < 3 or parts[0] in excluded:
            continue
        try:
            idle = int(parts[1].split("/")[1])
            free_gb = int(parts[2]) // 1024
        except (IndexError, ValueError):  # e.g. N/A
            continue
        fits = min(idle // cpus, int(slurm.get("tasks") or 1))  # tasks Slurm could put on this node
        if fits > 0 and free_gb < fits * task_gb:
            found[parts[0]] = (parts[0], idle, free_gb)
    return sorted(found.values())


def _writable(path: str) -> bool:
    """Can we create path (it, or its nearest existing parent, is writable)?"""
    while path and not os.path.exists(path):
        path = os.path.dirname(path.rstrip("/"))
    return bool(path) and os.access(path, os.W_OK)


def glotlid_path() -> str:
    from huggingface_hub import cached_assets_path

    return os.path.join(cached_assets_path("datatrove", "lid", "glotlid"), GLOTLID_FILE)


def decontam_index_status(config: dict) -> tuple[str, str]:
    """("ok" | "missing" | "stale", reason) of the decontamination index of the config. FileNotFoundError if a
    benchmark folder does not exist."""
    from datatrove.pipeline.decont.benchmark_decont import index_status

    decont = config["decontamination"]
    if not decont.get("benchmarks"):  # older configs: only the index, used as it is
        return "ok", "no benchmarks listed: the index is used as it is"
    return index_status(
        decont["benchmarks"], decont["index"], decont.get("ngram_size", 13), decont.get("max_count", 1000)
    )


PLACEHOLDER = "/path/to/"  # paths of the repo config that everyone must set to their own folders


def _strings(value: object, key: str = "") -> list[tuple[str, str]]:
    """Every string in a config, with its key path (e.g. slurm.venv_path, decontamination.benchmarks.1.path)."""
    if isinstance(value, dict):
        return [pair for k, v in value.items() for pair in _strings(v, f"{key}.{k}" if key else str(k))]
    if isinstance(value, list):
        return [pair for i, v in enumerate(value) for pair in _strings(v, f"{key}.{i}")]
    return [(key, value)] if isinstance(value, str) else []


def preflight(config: dict, check_slurm: bool = True) -> tuple[list[str], list[str], list[str]]:
    """Checks the config and the cluster before any job is submitted.

    Args:
        check_slurm: check the partition and nodes with sinfo. False in the launch job: they were checked when the
            batch was submitted, and sinfo may not work on a compute node

    Returns:
        (errors, warnings, notes): submitting is refused if there is any error
    """
    errors, warnings, notes = [], [], []
    decont_on = (config.get("decontamination") or {}).get("enabled", False)
    placeholders = [
        key
        for key, value in _strings(config)
        if PLACEHOLDER in value and (decont_on or not key.startswith("decontamination."))
    ]
    if placeholders:  # the example config of the repo, not edited yet
        message = f"replace the {PLACEHOLDER}... paths with your own folders: {', '.join(placeholders)}"
        return [message], warnings, notes
    try:
        run_name(config), source_name(config), source_type(config)
    except ValueError as e:
        return [str(e)], warnings, notes

    # input files
    folder, glob = input_folder(config), input_glob(config)
    files = []
    try:
        files = get_datafolder(folder).list_files(glob_pattern=glob)
    except Exception as e:  # e.g. missing folder, no access to s3
        errors.append(f"input: cannot list {folder}: {e}")
    if not files and not errors:
        errors.append(f"input: no files match {glob!r} in {folder}")
    tasks = config["slurm"]["tasks"]
    if files and tasks > len(files):
        warnings.append(f"slurm.tasks is {tasks} but there are only {len(files)} input files: extra tasks do nothing")

    # languages
    configs = config["language_configs"]
    decont = config.get("decontamination") or {}
    if decont.get("enabled"):
        if not decont.get("index"):
            errors.append("decontamination: needs index (and benchmarks), or decontamination.enabled: false")
        elif not decont.get("benchmarks"):  # older configs: only the index; whether it is up to date is unknown
            if not os.path.isfile(os.path.join(decont["index"], "index.json")):
                errors.append(
                    f"decontamination: no index at {decont['index']}, and no benchmarks to build it from: add"
                    " decontamination.benchmarks (see scripts/configs/filter_nl_multilingual.yaml)"
                )
            else:
                warnings.append(
                    f"decontamination: no benchmarks listed: using {decont['index']} as it is (cannot check it is up"
                    " to date). Add decontamination.benchmarks to keep it current"
                )
        else:
            try:
                status, reason = decontam_index_status(config)
            except FileNotFoundError as e:
                errors.append(
                    f"decontamination: {e}. Download the benchmarks (decontamination.download: true, or "
                    "scripts/nl_filter/download_benchmarks.py), or decontamination.enabled: false"
                )
            else:
                if status == "ok":
                    notes.append(f"decontamination index {decont['index']}: {reason}")
                else:
                    notes.append(
                        f"decontamination index {decont['index']}: {status} ({reason}): a Slurm job builds it"
                        " before the filter job starts"
                    )
    overrides = config.get("language_overrides")
    if overrides and not os.path.isdir(overrides):
        errors.append(f"language_overrides: folder {overrides} does not exist")
    if not os.path.isdir(configs):
        errors.append(f"language_configs: folder {configs} does not exist")
    else:
        missing = [lang for lang in config.get("languages") or [] if lang != "eng_Latn"]
        missing = [lang for lang in missing if not os.path.isfile(os.path.join(configs, f"{lang}.yml"))]
        if missing:
            errors.append(f"languages without a config in {configs}: {', '.join(missing)}")
    for label, target in (config.get("language_aliases") or {}).items():
        if config.get("languages") and target not in config["languages"]:
            warnings.append(f"language_aliases: {label} -> {target}, but {target} is not in languages (dropped)")

    # environment the jobs activate
    venv = config["slurm"].get("venv_path")
    if venv:
        if not os.path.isfile(venv):
            errors.append(f"slurm.venv_path: {venv} does not exist")
        elif not os.path.exists(os.path.join(os.path.dirname(venv), "python")):
            errors.append(f"slurm.venv_path: no python next to {venv}")
        if " " in venv:
            errors.append(f"slurm.venv_path has a space ({venv!r}): the Slurm script cannot activate it")

    # output
    if not _writable(config["output"]):
        errors.append(f"output: cannot write to {config['output']}")

    # GlotLID model: the jobs download it if it is missing, which needs internet on the compute nodes
    if not os.path.isfile(glotlid_path()):
        warnings.append(f"GlotLID model not cached at {glotlid_path()}: the jobs will try to download it (1.6 GB)")

    # Slurm partition and nodes
    slurm = config["slurm"]
    partition, nodelist = slurm.get("partition"), (slurm.get("sbatch_args") or {}).get("nodelist")
    states = _sinfo(["-p", partition, "-o", "%n %t"]) if partition and check_slurm else None
    if not check_slurm:
        notes.append("partition and nodes: not checked again (checked when the batch was submitted)")
    elif states is None:
        warnings.append("sinfo not available here: partition and nodes are not checked")
    elif not states.strip():
        errors.append(f"slurm.partition {partition!r}: not found (sinfo shows no nodes)")
    elif nodelist:
        nodes = _sinfo(["-n", nodelist, "-p", partition, "-o", "%n %t"]) or ""
        found = dict(line.split()[:2] for line in nodes.splitlines() if line.strip())
        if not found:
            errors.append(f"sbatch_args.nodelist {nodelist!r}: no such node in partition {partition}")
        else:
            bad = {node: state for node, state in found.items() if state.rstrip("*~#$@") in ("drain", "drng", "down")}
            if len(bad) == len(found):
                errors.append(f"sbatch_args.nodelist: every node is drained or down: {bad}")
            elif bad:
                warnings.append(f"sbatch_args.nodelist: some nodes are drained or down: {bad}")

    # nodes that look free but whose memory is held by other users' jobs (Slurm does not count memory here)
    if states and states.strip():
        low = low_memory_nodes(config)
        if low:
            listed = ", ".join(f"{node} ({gb} GB free)" for node, _, gb in low)
            what = (
                "excluded at submit" if slurm.get("avoid_low_memory_nodes", True) else "add them to slurm.avoid_nodes"
            )
            warnings.append(
                f"{len(low)} nodes with free CPUs but too little free memory for our tasks ({what}): {listed}"
            )

    # another batch deduplicating now? (submitting refuses it, unless --force)
    held = read_lock(config) if config.get("dedup", {}).get("enabled") else None
    if held and (held.get("source"), held.get("run_name")) != (source_name(config), run_name(config)):
        warnings.append(
            f"dedup lock held by batch {held.get('source')}/{held.get('run_name')} since {held.get('created_at')}"
        )

    # resuming?
    done = _completed(os.path.join(batch_paths(config)["logs"], "filter"))
    if done:
        notes.append(f"resuming batch {source_name(config)}/{run_name(config)}: {done} filter tasks already done")
    return errors, warnings, notes


# ---------------------------------------------------------------- manifest


def _git(repo: str, *args: str) -> str:
    try:
        return subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:
        return ""


def _versions() -> dict[str, str]:
    versions = {"python": platform.python_version()}
    for package in PACKAGES:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not installed"
    return versions


def _folder_hash(folder: str) -> str:
    digest = hashlib.sha256()
    for name in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
        digest.update(name.encode())
        with open(os.path.join(folder, name), "rb") as f:
            digest.update(f.read())
    return digest.hexdigest()


def _decontam_manifest(config: dict) -> dict | None:
    """Which benchmark index the batch used: its settings, size, benchmarks and a hash of its files."""
    decont = config.get("decontamination") or {}
    index = decont.get("index")
    if not decont.get("enabled") or not index or not os.path.isfile(os.path.join(index, "index.json")):
        return None
    with open(os.path.join(index, "index.json")) as f:
        info = json.load(f)
    digest = hashlib.sha256()
    for name in ("index.json", "hashes.npy", "benchmarks.npy"):
        digest.update(str(os.path.getsize(os.path.join(index, name))).encode())
    with open(os.path.join(index, "index.json"), "rb") as f:
        digest.update(f.read())
    return {
        "index": index,
        "fingerprint": digest.hexdigest(),
        "ngram_size": info["ngram_size"],
        "ngrams": info["ngrams"],
        "benchmarks": len(info["benchmarks"]),
        "max_removed_ratio": decont.get("max_removed_ratio", 0.5),
    }


def write_manifest(config: dict, config_path: str, action: str) -> str:
    """Saves what this submit used: config, code version, package versions, models and input files.

    One manifest per submit (logs/<SOURCE>/<run>/manifests/<time>_<action>.json; manifest.json is the latest),
    so a batch that was resumed or deduplicated later keeps the record of every step.

    Returns:
        the manifest's path
    """
    logs = batch_paths(config)["logs"]
    os.makedirs(os.path.join(logs, "manifests"), exist_ok=True)
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    folder, glob = input_folder(config), input_glob(config)
    datafolder = get_datafolder(folder)
    files = datafolder.list_files(glob_pattern=glob)
    sizes = [datafolder.size(f) for f in files]
    with open(os.path.join(logs, f"input_files_{action}.txt"), "w") as f:
        f.writelines(f"{name}\t{size}\n" for name, size in zip(files, sizes))
    model = glotlid_path()
    now = datetime.datetime.now(datetime.timezone.utc)
    manifest = {
        "action": action,
        "created_at": now.isoformat(timespec="seconds"),
        "command": " ".join(sys.argv),
        "host": socket.gethostname(),
        "source": source_name(config),
        "run_name": run_name(config),
        "config_file": os.path.abspath(config_path),
        "config": config,
        "code": {
            "repo": repo,
            "commit": _git(repo, "rev-parse", "HEAD"),
            "branch": _git(repo, "rev-parse", "--abbrev-ref", "HEAD"),
            "uncommitted_changes": [line for line in _git(repo, "status", "--porcelain").splitlines() if line],
        },
        "versions": _versions(),
        "models": {"glotlid": {"path": model, "bytes": os.path.getsize(model) if os.path.isfile(model) else None}},
        "language_configs_sha256": _folder_hash(config["language_configs"]),
        "language_overrides_sha256": _folder_hash(config["language_overrides"])
        if config.get("language_overrides")
        else None,
        "decontamination": _decontam_manifest(config),
        "input": {"folder": folder, "glob": glob, "files": len(files), "bytes": sum(sizes)},
    }
    path = os.path.join(logs, "manifests", f"{now:%Y%m%dT%H%M%SZ}_{action}.json")
    for target in (path, os.path.join(logs, "manifest.json")):
        with open(target, "w") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False, default=str)
    return path


# ---------------------------------------------------------------- report


def _completed(logging_dir: str) -> int:
    folder = os.path.join(logging_dir, "completions")
    return len(os.listdir(folder)) if os.path.isdir(folder) else 0


def job_status(logging_dir: str) -> dict:
    """Tasks of one job: how many, which are done, and the last error of the others."""
    try:
        with open(os.path.join(logging_dir, "executor.json")) as f:
            tasks = json.load(f)["tasks"]
    except (OSError, KeyError, ValueError):
        return {"submitted": False}
    done_dir = os.path.join(logging_dir, "completions")
    done = {int(name) for name in os.listdir(done_dir)} if os.path.isdir(done_dir) else set()
    unfinished = []
    for rank in sorted(set(range(tasks)) - done):
        log = os.path.join(logging_dir, "logs", f"task_{rank:05d}.log")
        error = ""
        if os.path.isfile(log):
            with open(log, errors="replace") as f:
                lines = [line.strip() for line in f if line.strip()]
            errors = [line for line in lines if "ERROR" in line or "Error" in line or "Traceback" in line]
            error = (errors or lines[-1:] or [""])[-1][:300]
        unfinished.append({"rank": rank, "log": log if os.path.isfile(log) else None, "last_error": error})
    return {"submitted": True, "tasks": tasks, "done": len(done), "unfinished": unfinished}


def merged_stats(logging_dir: str) -> list[dict]:
    """Stats of every step of a job, summed over its finished tasks: [{name, counts: {stat: total}}]."""
    files = []
    if os.path.isfile(os.path.join(logging_dir, "stats.json")):
        files = [os.path.join(logging_dir, "stats.json")]
    elif os.path.isdir(os.path.join(logging_dir, "stats")):
        files = sorted(
            os.path.join(logging_dir, "stats", name) for name in os.listdir(os.path.join(logging_dir, "stats"))
        )
    steps: list[dict] = []
    for path in files:
        with open(path) as f:
            for i, step in enumerate(json.load(f)):
                if i == len(steps):
                    steps.append({"name": step["name"], "counts": {}})
                counts = steps[i]["counts"]
                for key, value in step.get("stats", {}).items():
                    total = value.get("total", 0) if isinstance(value, dict) else value
                    if isinstance(total, (int, float)):
                        counts[key] = counts.get(key, 0) + total
    return steps


def _jsonl_lines(folder: str) -> int:
    total = 0
    for root, _, names in os.walk(folder):
        for name in names:
            if ".jsonl" in name:  # plain or gzip (removed_compression)
                opener = gzip.open if name.endswith(".gz") else open
                with opener(os.path.join(root, name), "rb") as f:
                    total += sum(1 for _ in f)
    return total


def _parquet_rows(folder: str) -> int:
    import pyarrow.parquet as pq

    total = 0
    for root, _, names in os.walk(folder):
        for name in names:
            if name.endswith(".parquet"):
                total += pq.read_metadata(os.path.join(root, name)).num_rows
    return total


DEDUP_REASONS = ("url_dedup", "exact_dedup", "near_dedup")  # removed/<SOURCE>/<run>/<reason>/<language>/
# after dedup: pages with benchmark text (cut or dropped), removed/<SOURCE>/<run>/decontam/<language>/
POST_REASONS = (*DEDUP_REASONS, "decontam")
DROPPED_PREFIX = "dropped/"  # filter job stats: dropped/<language>/<reason> (PerLanguageFilter)


def dedup_counts(config: dict, language: str) -> dict[str, int] | None:
    """Pages removed by each dedup reason, with benchmark text, and written, from the stats of the last dedup job of
    a language (minhash_4_filter: it re-applies the URL and exact dedup, then MinHash, decontamination, PII and
    the writer). None if that job has no stats yet."""
    steps = merged_stats(os.path.join(batch_paths(config)["logs"], "dedup", language, "minhash_4_filter"))
    if not steps:
        return None
    dedup = config.get("dedup") or {}
    exact_reasons = [
        reason
        for reason, on in (
            ("url_dedup", source_type(config) == WEB and dedup.get("url", True)),
            ("exact_dedup", dedup.get("exact", True)),
        )
        if on
    ]
    counts = {reason: 0 for reason in POST_REASONS}
    exact_filters = [s for s in steps if "exact-deduplication" in s["name"] and "total" in s["counts"]]
    if len(exact_filters) != len(exact_reasons):  # not the job this config builds: count the files instead
        return None
    for reason, step in zip(exact_reasons, exact_filters):
        counts[reason] = int(step["counts"].get("dropped", 0))
    for step in steps:
        c = step["counts"]
        if "MinHash stage 4" in step["name"]:
            counts["near_dedup"] = int(c.get("dropped", 0))
        elif "DECONT" in step["name"]:
            counts["decontam"] = int(c.get("dropped", 0) + c.get("cut", 0))
        elif "WRITER" in step["name"]:
            counts["output"] = int(c.get("total", 0))
    return counts if "output" in counts else None


def language_table(config: dict, filter_steps: list[dict]) -> list[dict]:
    """One row per language: kept by the filters, dropped by each reason, duplicates removed and final counts.

    From the job stats (the "kept_<language>" and "dropped/<language>/<reason>" counters of the filter job, and the
    last dedup job of each language). Batches run before those counters existed: the removed/ files are counted.
    """
    paths, run = batch_paths(config), run_name(config)
    kept = {}
    dropped: dict[str, dict[str, int]] = {}
    for step in filter_steps:
        for key, value in step["counts"].items():
            if key.startswith("kept_"):
                kept[key[len("kept_") :]] = int(value)
            elif key.startswith(DROPPED_PREFIX):
                lang, reason = key[len(DROPPED_PREFIX) :].split("/", 1)
                dropped.setdefault(lang, {})[reason] = int(value)
    if not dropped and os.path.isdir(paths["removed"]):
        for reason in sorted(os.listdir(paths["removed"])):
            folder = os.path.join(paths["removed"], reason)
            if reason in ("url", *POST_REASONS) or not os.path.isdir(folder):
                continue
            for lang in os.listdir(folder):
                dropped.setdefault(lang, {})[reason] = _jsonl_lines(os.path.join(folder, lang))
    rows = []
    for lang in sorted(set(kept) | set(dropped)):
        output = os.path.join(paths["output"], lang, run)
        deduplicated = os.path.isdir(os.path.join(paths["logs"], "dedup", lang, "minhash_4_filter", "completions"))
        row = {"language": lang, "kept": kept.get(lang, 0), "dropped": dropped.get(lang, {})}
        from_stats = dedup_counts(config, lang) if deduplicated else None
        if from_stats is not None:
            rows.append({**row, **from_stats})
            continue
        # None: this language was not deduplicated (yet); 0 after dedup when nothing was removed or is left
        for reason in POST_REASONS:
            folder = os.path.join(paths["removed"], reason, lang)
            row[reason] = _jsonl_lines(folder) if os.path.isdir(folder) else (0 if deduplicated else None)
        row["output"] = _parquet_rows(output) if os.path.isdir(output) else (0 if deduplicated else None)
        rows.append(row)
    return sorted(rows, key=lambda row: (-row["kept"], row["language"]))


def _jobs(config: dict) -> dict[str, dict]:
    """Status of the filter job, the launch job (if any) and every dedup job found in the logs."""
    logs = batch_paths(config)["logs"]
    jobs = {"filter": job_status(os.path.join(logs, "filter"))}
    if os.path.isdir(os.path.join(logs, "launch")):
        jobs["launch"] = job_status(os.path.join(logs, "launch"))
    dedup = os.path.join(logs, "dedup")
    for lang in sorted(os.listdir(dedup)) if os.path.isdir(dedup) else []:
        for job in sorted(os.listdir(os.path.join(dedup, lang))):
            if os.path.isdir(os.path.join(dedup, lang, job)):
                jobs[f"{lang}/{job}"] = job_status(os.path.join(dedup, lang, job))
    # a launch job that failed, after which the dedup jobs were submitted another way (--dedup-only, or re-running
    # the command once the filter job is done): it no longer matters
    launch = jobs.get("launch")
    if launch and launch.get("unfinished") and len(jobs) > 2:
        del jobs["launch"]
    return jobs


def build_report(config: dict, command: str) -> tuple[str, dict]:
    """The batch report (markdown) and its summary line for history.jsonl.

    Args:
        command: the command that submitted the batch (shown as the retry command)
    """
    paths, source, run = batch_paths(config), source_name(config), run_name(config)
    jobs = _jobs(config)
    steps = merged_stats(os.path.join(paths["logs"], "filter"))
    rows = language_table(config, steps)
    reasons = sorted({reason for row in rows for reason in row["dropped"]})
    documents = next((s["counts"].get("documents", 0) for s in steps if "READER" in s["name"]), 0)
    unfinished = {name: job for name, job in jobs.items() if job.get("submitted") and job["unfinished"]}
    has_dedup = any(row["output"] is not None for row in rows)

    lines = [
        f"# Batch report: {source} / {run}",
        "",
        f"Generated {datetime.datetime.now(datetime.timezone.utc):%Y-%m-%d %H:%M UTC}. "
        f"Manifest: `{os.path.join(paths['logs'], 'manifest.json')}`",
        "",
        "## Jobs",
        "",
        "| job | tasks done | status |",
        "|---|---|---|",
    ]
    groups: dict[str, list[dict]] = {}  # the filter job, then the dedup jobs of each language as one row
    for name, job in jobs.items():
        groups.setdefault(name if "/" not in name else f"dedup {name.split('/')[0]}", []).append(job)
    for name, group in groups.items():
        submitted = [job for job in group if job.get("submitted")]
        if not submitted:
            lines.append(f"| {name} | – | not submitted |")
            continue
        done, tasks = sum(job["done"] for job in submitted), sum(job["tasks"] for job in submitted)
        left = sum(len(job["unfinished"]) for job in submitted)
        status = "done" if not left else f"{left} unfinished (running or failed)"
        if name.startswith("dedup "):
            name = f"{name} ({len(submitted)} jobs)"
        lines.append(f"| {name} | {done}/{tasks} | {status} |")

    lines += ["", "## Filter steps (pages in and out)", "", "| step | in | kept | dropped |", "|---|---|---|---|"]
    for step in steps:
        counts = step["counts"]
        if "total" in counts or "documents" in counts:
            total = int(counts.get("total", counts.get("documents", 0)))
            lines.append(
                f"| {step['name']} | {total} | {int(counts.get('forwarded', total))} | {int(counts.get('dropped', 0))} |"
            )

    header = ["language", "kept by filters", *[f"dropped: {r}" for r in reasons]]
    if has_dedup:
        header += ["same URL", "same text", "near-duplicate", "benchmark text (cut or dropped)", "final"]
    lines += ["", "## Per language", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for row in rows:
        cells = [row["language"], str(row["kept"]), *[str(row["dropped"].get(r, 0)) for r in reasons]]
        if has_dedup:
            cells += [*[str(row[r] or 0) for r in POST_REASONS], str(row["output"] or 0)]
        lines.append("| " + " | ".join(cells) + " |")
    renamed = {  # language_aliases: pages GlotLID labelled e.g. anp_Deva, filtered as Hindi
        key[len("renamed_") :]: int(value)
        for step in steps
        for key, value in step["counts"].items()
        if key.startswith("renamed_")
    }
    if renamed:
        aliases = config.get("language_aliases") or {}
        lines += ["", "Counted above under another language (language_aliases), pages per GlotLID label:", ""]
        lines += [f"- {label} -> {aliases.get(label, '?')}: {n}" for label, n in sorted(renamed.items())]

    if unfinished:
        lines += ["", "## Unfinished tasks", ""]
        waiting = []  # tasks that have not started: waiting for their turn (or their job was cancelled)
        for name, job in unfinished.items():
            started = [task for task in job["unfinished"] if task["log"]]
            if len(started) < len(job["unfinished"]):
                waiting.append(f"`{name}` ({len(job['unfinished']) - len(started)})")
            for task in started[:20]:
                lines.append(f"- `{name}` task {task['rank']}: {task['last_error']} ({task['log']})")
            if len(started) > 20:
                lines.append(f"- `{name}`: {len(started) - 20} more")
        if waiting:
            lines.append(f"- not started yet (waiting in the queue, or cancelled): {', '.join(waiting)}")
        lines += [
            "",
            "If the jobs are no longer in `squeue`, retry with the same command (finished tasks are skipped):",
            "",
            f"    {command}",
        ]

    summary = {
        "source": source,
        "run_name": run,
        "report_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "status": "complete" if not unfinished and jobs["filter"].get("submitted") else "incomplete",
        "pages_read": int(documents),
        "kept_by_filters": sum(row["kept"] for row in rows),
        "languages_kept": sum(1 for row in rows if row["kept"]),
        **{f"{r}_removed": sum(row[r] or 0 for row in rows) for r in DEDUP_REASONS},
        "dedup_removed": sum(row[r] or 0 for row in rows for r in DEDUP_REASONS),
        "decontam_pages": sum(row["decontam"] or 0 for row in rows),
        "final": sum(row["output"] or 0 for row in rows) if has_dedup else None,
    }
    lines += ["", "## Summary", "", "```", json.dumps(summary, indent=2), "```", ""]
    return "\n".join(lines), summary


def write_report(config: dict, command: str) -> str:
    """Writes logs/<SOURCE>/<run>/report.md and updates history.jsonl (one line per batch).

    Returns:
        the report's path
    """
    paths = batch_paths(config)
    report, summary = build_report(config, command)
    os.makedirs(paths["logs"], exist_ok=True)
    path = os.path.join(paths["logs"], "report.md")
    with open(path, "w") as f:
        f.write(report)
    history = []
    if os.path.isfile(paths["history"]):
        with open(paths["history"]) as f:
            history = [json.loads(line) for line in f if line.strip()]
    key = (summary["source"], summary["run_name"])
    history = [entry for entry in history if (entry["source"], entry["run_name"]) != key] + [summary]
    with open(paths["history"], "w") as f:
        f.writelines(json.dumps(entry, ensure_ascii=False) + "\n" for entry in history)
    logger.info(f"report: {path}")
    return path


def _folder_size(folder: str) -> int:
    total = 0
    for root, _, names in os.walk(folder):
        for name in names:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return total


def clean_batch(config: dict, command: str, dry_run: bool = False) -> tuple[bool, list[str]]:
    """Deletes the work folders of a finished batch: filtered/<SOURCE>/<run>/ (pages before dedup) and
    minhash/<SOURCE>/<run>/ (signatures, buckets, clusters). Only when the batch report says complete; never
    touches doc_extractor/, removed/, logs/ or the indexes of the earlier batches (url_index/, exact_index/,
    minhash_index/). Returns (cleaned, messages)."""
    import shutil

    paths = batch_paths(config)
    status = build_report(config, command)[1]["status"]
    if status != "complete":
        return False, [f"not cleaned: the batch is {status} (see {command} --report)"]
    lock = read_lock(config)
    if lock and lock.get("run_name") == run_name(config) and lock.get("source") == source_name(config):
        return False, ["not cleaned: this batch still holds the dedup lock (its finish job has not run yet)"]
    messages = []
    for key in ("filtered", "minhash"):
        folder = paths[key]
        if not os.path.isdir(folder):
            messages.append(f"{folder}: already gone")
            continue
        size = _folder_size(folder)
        if not dry_run:
            shutil.rmtree(folder)
        messages.append(f"{'would delete' if dry_run else 'deleted'} {folder} ({size / 1e9:.2f} GB)")
    return True, messages
