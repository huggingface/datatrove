"""
Run 1 (processing) of the EKA pipeline, for all languages at once: filtering as in FineWeb 2
(https://github.com/huggingface/fineweb-2), then deduplication in each language. Run 2 is
scripts/megatron_tokenize/tokenize_megatron.py.

Input: <root>/raw/<SOURCE>/ (input.type web: WARC files, the html goes through Trafilatura; non_web: jsonl or
parquet that already holds plain text, which skips the URL filter and Trafilatura). Data comes in batches: every run
has a run_name (e.g. batch_2026-12-16), and all its files, logs and Slurm jobs carry <SOURCE>/<run_name>, so batches
and sources never overwrite or skip each other (folders: see scripts/nl_filter/pipeline_ops.py).

1. filter job: we get the text of every page and find its language with GlotLID; every page goes through the
   filters of its own language, with the thresholds of scripts/configs/fineweb2_languages/<language>_<script>.yml
   (english uses the FineWeb filters); ftfy, table artifacts       -> filtered/<SOURCE>/<run_name>/<language>/
2. dedup, for every language (small Slurm jobs, each one waits for the one before it):
   url_1, url_2     pages with the same URL: the longest one is kept (web only)
   exact_1, exact_2 pages with exactly the same text
   minhash_1..4     near-duplicates (FineWeb-2 MinHash settings), then pii removal (emails, ips, phone numbers)
   index            adds this batch's URL and text hashes to url_index/ and exact_index/
   With dedup.incremental every step also matches against all earlier batches (and sources): minhash_index/,
   url_index/, exact_index/                                    -> doc_extractor/<SOURCE>/<language>/<run_name>/
3. finish job (after all of them): writes the batch report and releases the dedup lock.
0. decontamination index job, only when needed: before submitting, the benchmark index is checked; if it is
   missing or out of date (benchmark files added, removed or changed), a one-task job builds it first and the
   filter job waits for it. decontamination.download: true also downloads the missing benchmarks first.

One command, run on the login node (it only submits Slurm jobs):
    python scripts/nl_filter/filter_nl_multilingual.py --config scripts/configs/filter_nl_multilingual.yaml
With languages: null the languages are only known after the filter job: a small launch job runs then and submits
the dedup jobs itself (dedup.launcher: true; this needs sbatch on the compute nodes). If it cannot, set
dedup.launcher: false and run, after the filter job, the same command with --dedup-only.
Re-running the same command resumes the batch: finished tasks are skipped.

Batches are deduplicated one at a time: a batch takes the lock <output>/dedup.lock and its finish job releases it
when everything is done. A second batch is refused meanwhile (--force takes the lock anyway).
Before submitting it checks the config and the cluster (input files, language configs, venv, output folder, GlotLID
model, partition and nodes, lock) and saves a manifest (config, code version, package versions, input files) in
logs/<SOURCE>/<run_name>/. Only the checks: --check.
Batch report (jobs, unfinished tasks with their errors, pages kept and dropped per language and reason), at any
time:  python scripts/nl_filter/filter_nl_multilingual.py --config ... --report
    -> logs/<SOURCE>/<run_name>/report.md, and a line per batch in history.jsonl

Next (Run 2): scripts/megatron_tokenize/tokenize_megatron.py --per-folder --id-key id --quality-key none
    --input <output>/doc_extractor/<SOURCE> --idxbin ...   (one Megatron dataset per language and batch)

Needs the word tokenizers of all languages: uv pip install -e ".[io,processing,multilingual]"
"""

import argparse
import os
import shutil
import sys

import yaml
from loguru import logger

from datatrove.executor.slurm import SlurmPipelineExecutor
from datatrove.pipeline.decont import BenchmarkDecontamination, BuildDecontIndex
from datatrove.pipeline.dedup import (
    ExactDedupBuildIndex,
    ExactDedupConfig,
    ExactDedupFilter,
    ExactDedupSignature,
    ExactFindDedups,
    MinhashDedupCluster,
    MinhashDedupFilter,
    MinhashDedupSignature,
    document_text,
    document_url,
    text_length_priority,
)
from datatrove.pipeline.dedup.minhash import MinhashConfig, MinhashDedupBuckets
from datatrove.pipeline.extractors import Trafilatura
from datatrove.pipeline.filters import LanguageFilter, PerLanguageFilter, URLFilter
from datatrove.pipeline.formatters import FTFYFormatter, PhoneFormatter, PIIFormatter, SymbolLinesFormatter
from datatrove.pipeline.readers import JsonlReader, ParquetReader, WarcReader
from datatrove.pipeline.run_command import RunCommand
from datatrove.pipeline.writers import JsonlWriter, ParquetWriter
from datatrove.utils.hashing import HashConfig


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # pipeline_ops.py sits next to this file
from pipeline_ops import (  # noqa: E402
    WEB,
    acquire_lock,
    add_job_ids,
    batch_paths,
    build_report,
    clean_batch,
    decontam_index_status,
    index_name,
    input_folder,
    input_glob,
    low_memory_nodes,
    preflight,
    release_lock,
    run_name,
    source_name,
    source_type,
    write_manifest,
    write_report,
)


# FineWeb-2's MinHash settings: 14 buckets x 8 hashes of 5-word n-grams
MINHASH = MinhashConfig(
    hash_config=HashConfig(hash_fc="xxhash", precision=64), num_buckets=14, hashes_per_bucket=8, n_grams=5
)
HASH = HashConfig(hash_fc="xxhash", precision=64)
# only_dedup_in_index=False: duplicates inside this batch are removed too, not only those of the earlier batches
URL_DEDUP = ExactDedupConfig(  # same URL: the longest page is kept
    content_getter=document_url, document_priority=text_length_priority, hash_config=HASH, only_dedup_in_index=False
)
TEXT_DEDUP = ExactDedupConfig(content_getter=document_text, hash_config=HASH, only_dedup_in_index=False)
PLACEHOLDER = "placeholder.parquet"  # empty file, see add_placeholders


# libraries that start one thread per CPU of the node (numpy/BLAS, torch, the word tokenizers): with many tasks
# on a node they fight for the CPUs. Each task gets as many threads as it has CPUs (slurm.threads_per_task)
THREAD_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "RAYON_NUM_THREADS",
)


def env_command(config: dict) -> str:
    """Run by every Slurm task before it starts: activate the venv and limit the threads of each task."""
    slurm = config["slurm"]
    threads = slurm.get("threads_per_task") or 1
    exports = " ".join(f"{name}={threads}" for name in THREAD_VARS)
    return f"source {slurm['venv_path']} && export {exports} TOKENIZERS_PARALLELISM=false"


def sbatch_args(config: dict) -> dict:
    """slurm.sbatch_args, with slurm.avoid_nodes (nodes known to be slow, e.g. busy with other users' jobs)
    added to its exclude list."""
    slurm = config["slurm"]
    args = dict(slurm.get("sbatch_args") or {})
    avoid = [node for node in slurm.get("avoid_nodes") or [] if node]
    if avoid:
        excluded = [node for node in str(args.get("exclude", "")).split(",") if node]
        args["exclude"] = ",".join(dict.fromkeys(excluded + avoid))
    return args


def slurm_args(config: dict) -> dict:
    slurm = config["slurm"]
    return {
        "workers": slurm["workers"],
        "partition": slurm["partition"],
        "env_command": env_command(config),  # activates the venv (slurm.venv_path), limits the threads
        # extra sbatch options, e.g. {"nodelist": "soketlab-slurm[042,081]"} to run only on those nodes
        "sbatch_args": sbatch_args(config),
    }


def dedup_tasks(config: dict, language: str) -> int:
    """Tasks of the dedup jobs that read the pages of one language. dedup.tasks: a number, or a map with a
    "default" and per-language numbers (e.g. {default: 10, eng_Latn: 200}); not set = slurm.tasks. Fewer tasks than
    the filter job is fine (a task then reads several files) and avoids thousands of near-empty tasks for small
    languages. Keep it the same when you re-run a batch: finished tasks are skipped by their number."""
    tasks = (config.get("dedup") or {}).get("tasks")
    if isinstance(tasks, dict):
        tasks = tasks.get(language, tasks.get("default"))
    return int(tasks or config["slurm"]["tasks"])


def removed_writer(config: dict, folder: str, output_filename: str) -> JsonlWriter:
    """Writer of the dropped pages (removed/). gzip by default (removed_compression: null = plain jsonl): the
    dropped pages are more than the kept ones. Read them with zcat, or gzip.open in python."""
    return JsonlWriter(folder, output_filename=output_filename, compression=config.get("removed_compression", "gzip"))


def dedup_enabled(config: dict) -> bool:
    return config.get("dedup", {}).get("enabled", False)


def incremental(config: dict) -> bool:
    """Deduplicate against the earlier batches too (default: yes)."""
    return config.get("dedup", {}).get("incremental", True)


def url_dedup_enabled(config: dict) -> bool:
    """URL dedup: web pages only (other sources have no URL). dedup.url: false turns it off."""
    return source_type(config) == WEB and config.get("dedup", {}).get("url", True)


def exact_dedup_enabled(config: dict) -> bool:
    return config.get("dedup", {}).get("exact", True)


def pii_steps(config: dict) -> list:
    """PII removal: emails and IP addresses, and phone numbers (Indian mobiles and landlines, any number with a +
    country code; pii.phones: false = off). Runs on the final pages: after dedup, or in the filter job without it."""
    return [PIIFormatter(), *([PhoneFormatter()] if config.get("pii", {}).get("phones", True) else [])]


def decontam_enabled(config: dict) -> bool:
    return bool((config.get("decontamination") or {}).get("enabled"))


def decontam_steps(config: dict, removed_folder: str, removed_name: str) -> list:
    """Benchmark decontamination (decontamination: in the yaml): cuts benchmark text out of the final pages, drops
    pages that are mostly benchmark text. What was removed goes to removed_folder. Runs before pii removal."""
    if not decontam_enabled(config):
        return []
    decont = config["decontamination"]
    return [
        BenchmarkDecontamination(
            decont["index"],
            max_removed_ratio=decont.get("max_removed_ratio", 0.5),
            removed_writer=removed_writer(config, removed_folder, removed_name),
        )
    ]


def build_decont_index_executor(config: dict) -> SlurmPipelineExecutor:
    """A one-task job that (re)builds the decontamination index (decontamination.index) from the benchmark folders.
    Submitted only when the index is missing or out of date; the filter job (or the dedup jobs) wait for it, so
    every page is checked against the full, current benchmarks. decontamination.build: {cpus, time}."""
    paths, slurm, decont = batch_paths(config), config["slurm"], config["decontamination"]
    build = decont.get("build") or {}
    cpus = int(build.get("cpus", 32))
    logs = f"{paths['logs']}/decont_index"
    done = os.path.join(logs, "completions")
    if os.path.isdir(done):  # submitted because the index is not up to date: it must run again
        shutil.rmtree(done)
    return SlurmPipelineExecutor(
        job_name=f"{slurm['job_name']}_{source_name(config)}_{run_name(config)}_decont_index",
        pipeline=[
            BuildDecontIndex(
                decont["benchmarks"],
                decont["index"],
                n=decont.get("ngram_size", 13),
                max_count=decont.get("max_count", 1000),
                workers=cpus,
            )
        ],
        tasks=1,
        time=build.get("time", "04:00:00"),
        cpus_per_task=cpus,
        mem_per_cpu_gb=int(build.get("mem_per_cpu_gb", 4)),  # about 40 GB at most for ~1,500 benchmarks
        logging_dir=logs,
        **slurm_args(config),
    )


def download_benchmarks(config: dict) -> list[str]:
    """decontamination.download: true: downloads the benchmarks of decontamination.download_list (default
    scripts/configs/decontam_benchmarks.yaml) that are not there yet, into the benchmark folder of their group
    (the decontamination.benchmarks entry whose folder is named benchmarks_indic / benchmarks_extra). Runs on the
    login node (the compute nodes may have no internet). Returns the errors."""
    import download_benchmarks as dl

    decont = config["decontamination"]
    benchmarks = dl.load_list(decont.get("download_list") or dl.DEFAULT_LIST)
    targets = {os.path.basename(os.path.normpath(b["path"])): b["path"] for b in decont.get("benchmarks") or []}
    errors = []
    for group in sorted({b["group"] for b in benchmarks} - set(targets)):
        errors.append(
            f"decontamination.download: no benchmark folder for {group}: add {{path: <folder>/{group}, name_by: folder}}"
            " to decontamination.benchmarks"
        )
    for entry in benchmarks:
        if entry["group"] not in targets or os.path.isdir(os.path.join(targets[entry["group"]], entry["name"])):
            continue
        out = os.path.dirname(os.path.normpath(targets[entry["group"]]))
        logger.info(f"downloading benchmark {entry['name']} ({entry['repo']})")
        record = dl.download(entry, out)
        if "error" in record:
            errors.append(f"benchmark {entry['name']}: {record['error']}")
    return errors


def job_python(config: dict) -> str:
    """The python of the venv the jobs activate (for the launch and finish jobs)."""
    venv = config["slurm"].get("venv_path")
    return os.path.join(os.path.dirname(venv), "python") if venv else sys.executable


def build_reader(config: dict) -> list:
    """The first steps: read the pages and get their text (the type selector of the EKA filtering stage).

    web: WARC files -> URL filter -> Trafilatura (html -> text). non_web: jsonl/parquet that already holds plain
    text (books, wikipedia, ...): read as it is. Every page gets metadata["source"]."""
    inp, source = config["input"], source_name(config)
    common = {
        "glob_pattern": input_glob(config),
        "limit": inp.get("limit", -1),  # max documents per task, -1 = all (use a small number to test)
        "default_metadata": {"source": source},
    }
    if source_type(config) != WEB:
        reader = ParquetReader if inp.get("format", "jsonl") == "parquet" else JsonlReader
        return [
            reader(
                input_folder(config), text_key=inp.get("text_key", "text"), id_key=inp.get("id_key", "id"), **common
            )
        ]
    return [
        WarcReader(input_folder(config), **common),
        URLFilter(exclusion_writer=removed_writer(config, f"{batch_paths(config)['removed']}/url", "${rank}.jsonl")),
        Trafilatura(favour_precision=True),
    ]


def build_executor(config: dict, depends: SlurmPipelineExecutor | None = None) -> SlurmPipelineExecutor:
    """The filter job: pages -> text -> language -> that language's filters -> parquet per language. depends: the
    decontamination index job, if one runs."""
    paths, run, slurm = batch_paths(config), run_name(config), config["slurm"]
    removed = paths["removed"]
    if dedup_enabled(config):  # filtered/<SOURCE>/<run>/<language>/<rank>.parquet
        kept, kept_name = paths["filtered"], "${language}_${language_script}/${rank}.parquet"
    else:  # no dedup: straight to doc_extractor/<SOURCE>/<language>/<run>/<rank>.parquet
        kept, kept_name = paths["output"], "${language}_${language_script}/" + run + "/${rank}.parquet"

    return SlurmPipelineExecutor(
        job_name=f"{slurm['job_name']}_{source_name(config)}_{run}",
        pipeline=[
            *build_reader(config),
            # GlotLID only labels the language and script (e.g. hin + Deva), it does not remove anything
            LanguageFilter(backend="glotlid", label_only=True),
            # the filters of each page's language
            PerLanguageFilter(
                config_folder=config["language_configs"],
                languages=config["languages"],
                # e.g. anp_Deva -> hin_Deva: GlotLID often labels Hindi as a close Hindi-belt language
                language_aliases=config.get("language_aliases"),
                # tuned values (e.g. Indic) laid over the FineWeb-2 ones, the adult and gambling filters and the
                # script check
                override_folder=config.get("language_overrides"),
                adult_filter=config.get("adult_filter", False),
                gambling_filter=config.get("gambling_filter", False),
                min_script_share=config.get("min_script_share"),
                exclusion_writer=removed_writer(
                    config,
                    removed,
                    # reason/language/file, e.g. removed/<SOURCE>/<run>/gopher_qual/hin_Deva/00000.jsonl.gz
                    "${filter_reason}/${language}_${language_script}/${rank}.jsonl",
                ),
            ),
            FTFYFormatter(),  # fix encoding issues. Important in a multilingual setting
            # with dedup, pii removal runs after it (on the final pages): see build_dedup_executors
            *(
                []
                if dedup_enabled(config)
                else [
                    *decontam_steps(config, f"{removed}/decontam", "${language}_${language_script}/${rank}.jsonl"),
                    *pii_steps(config),
                ]
            ),
            SymbolLinesFormatter(symbols_to_remove=["|"], replace_char="\n"),  # fix trafilatura table artifacts
            ParquetWriter(kept, output_filename=kept_name),  # one folder per language
        ],
        tasks=slurm["tasks"],  # keep the same number when you re-run: finished tasks are skipped
        time=slurm["time"],
        cpus_per_task=slurm["cpus_per_task"],
        mem_per_cpu_gb=slurm["mem_per_cpu_gb"],
        logging_dir=f"{paths['logs']}/filter",  # stats.json: how many documents went in and out of every step
        depends=depends,
        **slurm_args(config),
    )


def build_dedup_executors(
    config: dict, language: str, depends: SlurmPipelineExecutor | None = None
) -> list[SlurmPipelineExecutor]:
    """Dedup of one language: filtered/<SOURCE>/<run>/<language>/ -> doc_extractor/<SOURCE>/<language>/<run>/.

    Jobs, each waits for the one before it (logs in logs/<SOURCE>/<run>/dedup/<language>/<job>/):
        url_1_signatures, url_2_find       same URL (web only), the longest page is kept
        exact_1_signatures, exact_2_find   same text
        minhash_1_signatures .. minhash_4_filter   near-duplicates (FineWeb-2), then benchmark decontamination, then
                                           pii removal, then the output
        index                              (incremental) adds this batch to url_index/ and exact_index/
    The jobs that read the pages all read filtered/<language>/ with the same number of tasks, and drop the
    duplicates found so far again (cheap: only ids are loaded), so a task's documents are numbered the same way in
    every job. Dropped pages are written once: removed/<SOURCE>/<run>/{url_dedup,exact_dedup,near_dedup}/<language>/.
    With dedup.incremental, every step also matches against the earlier batches (minhash_index/, url_index/,
    exact_index/ of this language)."""
    paths, slurm, dedup, run = batch_paths(config), config["slurm"], config["dedup"], run_name(config)
    filtered, work = f"{paths['filtered']}/{language}", f"{paths['minhash']}/{language}"
    logs, removed = f"{paths['logs']}/dedup/{language}", paths["removed"]
    name = f"{slurm['job_name']}_{source_name(config)}_{run}_{language}"
    finders = dedup.get("exact_finder_tasks", 1)  # tasks of the url_2/exact_2 jobs (one hash range each)
    use_index = incremental(config)
    # the same number of tasks for every job that reads the pages: they must read the files in the same way
    per_file = {
        "tasks": dedup_tasks(config, language),
        "time": slurm["time"],
        "cpus_per_task": slurm["cpus_per_task"],
        "mem_per_cpu_gb": slurm["mem_per_cpu_gb"],
    }
    finder = {"tasks": finders, "time": slurm["time"], "cpus_per_task": 1, "mem_per_cpu_gb": slurm["mem_per_cpu_gb"]}

    def job(short: str, folder: str, pipeline: list, after: SlurmPipelineExecutor | None, **resources):
        return SlurmPipelineExecutor(
            job_name=f"{name}_{short}",
            pipeline=pipeline,
            logging_dir=f"{logs}/{folder}",
            depends=after,
            **resources,
            **slurm_args(config),
        )

    def reader():
        return ParquetReader(filtered, glob_pattern="*.parquet")

    def find(kind: str, dedup_config: ExactDedupConfig):
        index = {"index_folder": f"{paths[kind + '_index']}/{language}", "skip_index_name": index_name(config)}
        return ExactFindDedups(
            data_folder=f"{work}/{kind}/signatures",
            output_folder=f"{work}/{kind}/duplicates",
            config=dedup_config,
            **(index if use_index else {}),
        )

    # the exact dedup steps found so far: (kind, config, reason). Re-applied in the later jobs
    found: list[tuple[str, ExactDedupConfig, str]] = []
    written: set[str] = set()  # reasons whose dropped pages are already written

    def drop_found() -> list:
        steps = []
        for kind, dedup_config, reason in found:
            writer = None
            if reason not in written:
                writer = removed_writer(config, f"{removed}/{reason}/{language}", "${rank}.jsonl")
                written.add(reason)
            steps.append(
                ExactDedupFilter(data_folder=f"{work}/{kind}/duplicates", config=dedup_config, exclusion_writer=writer)
            )
        return steps

    jobs, last, index_steps = [], depends, []
    for kind, dedup_config, reason, enabled in (
        ("url", URL_DEDUP, "url_dedup", url_dedup_enabled(config)),
        ("exact", TEXT_DEDUP, "exact_dedup", exact_dedup_enabled(config)),
    ):
        if not enabled:
            continue
        signatures = job(
            f"{kind}1",
            f"{kind}_1_signatures",
            [
                reader(),
                *drop_found(),
                ExactDedupSignature(f"{work}/{kind}/signatures", config=dedup_config, finder_workers=finders),
            ],
            last,
            **per_file,
        )
        last = job(f"{kind}2", f"{kind}_2_find", [find(kind, dedup_config)], signatures, **finder)
        jobs += [signatures, last]
        found.append((kind, dedup_config, reason))
        index_steps.append(
            ExactDedupBuildIndex(
                f"{work}/{kind}/signatures",
                f"{paths[kind + '_index']}/{language}",
                index_name=index_name(config),
                config=dedup_config,
            )
        )

    minhash = f"{work}/minhash"
    signatures = job(  # 1. a MinHash signature for every page
        "mh1",
        "minhash_1_signatures",
        [
            reader(),
            *drop_found(),
            # language: the word splitter used to make the n-grams
            MinhashDedupSignature(output_folder=f"{minhash}/signatures", config=MINHASH, language=language),
        ],
        last,
        **per_file,
    )
    buckets = job(  # 2. pairs of near-duplicate pages, bucket by bucket
        "mh2",
        "minhash_2_buckets",
        [
            MinhashDedupBuckets(
                input_folder=f"{minhash}/signatures",
                output_folder=f"{minhash}/buckets",
                config=MINHASH,
                **(
                    {
                        "index_folder": f"{paths['index']}/{language}",  # signatures of the earlier batches
                        "only_dedup_in_index": False,  # also duplicates inside this batch
                        "create_index_name": index_name(config),  # add this batch to the index
                    }
                    if use_index
                    else {}
                ),
            )
        ],
        signatures,
        tasks=MINHASH.num_buckets * dedup["tasks_per_bucket"],
        time=slurm["time"],
        cpus_per_task=dedup["bucket_cpus_per_task"],
        mem_per_cpu_gb=slurm["mem_per_cpu_gb"],
    )
    clusters = job(  # 3. group the duplicates, choose the pages to remove (one task)
        "mh3",
        "minhash_3_clusters",
        [
            MinhashDedupCluster(
                input_folder=f"{minhash}/buckets", output_folder=f"{minhash}/remove_ids", config=MINHASH
            )
        ],
        buckets,
        tasks=1,
        time=dedup["cluster_time"],
        cpus_per_task=dedup["cluster_cpus_per_task"],
        mem_per_cpu_gb=dedup["cluster_mem_per_cpu_gb"],  # all duplicate pairs of the language are in memory
    )
    remove = job(  # 4. drop the duplicates, remove pii, write the result
        "mh4",
        "minhash_4_filter",
        [
            reader(),
            *drop_found(),
            MinhashDedupFilter(
                input_folder=f"{minhash}/remove_ids",
                exclusion_writer=removed_writer(config, f"{removed}/near_dedup/{language}", "${rank}.jsonl"),
            ),
            *decontam_steps(config, f"{removed}/decontam/{language}", "${rank}.jsonl"),
            *pii_steps(config),
            ParquetWriter(f"{paths['output']}/{language}/{run}"),
        ],
        clusters,
        **per_file,
    )
    jobs += [signatures, buckets, clusters, remove]
    if use_index and index_steps:  # after the find jobs: this batch must not match itself
        jobs.append(
            job("index", "index", index_steps, last, tasks=1, time=slurm["time"], cpus_per_task=1, mem_per_cpu_gb=4)
        )
    return jobs


def build_launch_executor(config: dict, config_path: str, filter_job: SlurmPipelineExecutor) -> SlurmPipelineExecutor:
    """With languages: null: a one-task job that runs after the filter job and submits the dedup jobs of every
    language it found (this script with --dedup-only). Needs sbatch on the compute nodes."""
    paths, slurm = batch_paths(config), config["slurm"]
    command = [
        job_python(config),
        os.path.abspath(__file__),
        "--config",
        os.path.abspath(config_path),
        "--dedup-only",
        "--launched",  # run by the launch job: no sinfo check on the compute node
    ]
    return SlurmPipelineExecutor(
        job_name=f"{slurm['job_name']}_{source_name(config)}_{run_name(config)}_launch",
        pipeline=[RunCommand(command, timeout=3600)],
        tasks=1,
        time="01:00:00",
        cpus_per_task=1,
        mem_per_cpu_gb=4,
        logging_dir=f"{paths['logs']}/launch",
        depends=filter_job,
        **slurm_args(config),
    )


def build_finish_executor(config: dict, config_path: str, job_ids: list[str]) -> SlurmPipelineExecutor:
    """A one-task job that runs when all the given jobs have ended (done or failed): writes the batch report and,
    if every job is done, releases the dedup lock (this script with --finish)."""
    paths, slurm = batch_paths(config), config["slurm"]
    command = [job_python(config), os.path.abspath(__file__), "--config", os.path.abspath(config_path), "--finish"]
    finish_logs = f"{paths['logs']}/finish"
    done = os.path.join(finish_logs, "completions")
    if os.path.isdir(done):  # it runs again on every (re)submit: the report must be written again
        shutil.rmtree(done)
    return SlurmPipelineExecutor(
        job_name=f"{slurm['job_name']}_{source_name(config)}_{run_name(config)}_finish",
        pipeline=[RunCommand(command, timeout=3600)],
        tasks=1,
        time="01:00:00",
        cpus_per_task=1,
        mem_per_cpu_gb=4,
        logging_dir=finish_logs,
        depends_job_id=":".join(job_ids) or None,
        run_on_dependency_fail=True,  # afterany: also when a job failed, so the report shows it
        **slurm_args(config),
    )


def build_executors(
    config: dict,
    dedup_languages: list[str] | None = None,
    config_path: str | None = None,
    build_index: bool = False,
) -> list[SlurmPipelineExecutor]:
    """Every Slurm job in the order they run (the finish job is added by main, once the others have job ids).

    dedup_languages given: only their dedup jobs (the filter job is done). Otherwise: the filter job, then the dedup
    jobs of the config languages; with languages: null, the launch job instead (dedup.launcher, needs config_path).
    build_index: first a job that builds the decontamination index; the filter job (or the dedup jobs) wait for it."""
    index_job = [build_decont_index_executor(config)] if build_index and decontam_enabled(config) else []
    after = index_job[0] if index_job else None
    if dedup_languages is not None:
        return index_job + [
            ex for language in dedup_languages for ex in build_dedup_executors(config, language, depends=after)
        ]
    executors = [*index_job, build_executor(config, depends=after)]
    filter_job = executors[-1]
    if dedup_enabled(config) and config["languages"]:
        for language in config["languages"]:
            executors += build_dedup_executors(config, language, depends=filter_job)
    elif dedup_enabled(config) and config["dedup"].get("launcher", True) and config_path:
        executors.append(build_launch_executor(config, config_path, filter_job))
    return executors


def add_placeholders(executors: list[SlurmPipelineExecutor]) -> None:
    """Put an empty parquet file in the folder every dedup job reads (filtered/<SOURCE>/<run>/<language>/).

    A reader stops with "No files found" on an empty folder, so a language with no kept pages would make its dedup
    jobs fail. With this file they just read 0 pages (and write nothing to output/)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    empty = pa.table({"text": pa.array([], pa.string()), "id": pa.array([], pa.string())})
    for executor in executors:
        reader = executor.pipeline[0] if executor.pipeline else None
        if isinstance(reader, ParquetReader):
            with reader.data_folder.open(PLACEHOLDER, "wb") as f:
                pq.write_table(empty, f)


def load_config(path: str) -> dict:
    with open(path) as f:
        config = yaml.safe_load(f)
    # a relative language_configs path is taken from the folder of the yaml file, so it works from any folder
    folder = os.path.dirname(os.path.abspath(path))
    config["language_configs"] = os.path.join(folder, config["language_configs"])
    if config.get("language_overrides"):
        config["language_overrides"] = os.path.join(folder, config["language_overrides"])
    return config


def check(config: dict, check_slurm: bool = True) -> bool:
    """Runs the checks before submitting and logs what they found. Returns False if there is an error."""
    errors, warnings, notes = preflight(config, check_slurm=check_slurm)
    for note in notes:
        logger.info(note)
    for warning in warnings:
        logger.warning(warning)
    for error in errors:
        logger.error(error)
    if not errors:
        logger.info("checks passed")
    return not errors


def languages_found(config: dict) -> list[str]:
    """The language folders the filter job wrote (filtered/<SOURCE>/<run>/<language>/)."""
    filtered = batch_paths(config)["filtered"]
    if not os.path.isdir(filtered):
        raise SystemExit(f"{filtered} does not exist: run the filter job of this batch first")
    return sorted(d for d in os.listdir(filtered) if os.path.isdir(os.path.join(filtered, d)))


def filter_done(config: dict) -> bool:
    """Are all the tasks of the filter job done?"""
    logs = os.path.join(batch_paths(config)["logs"], "filter")
    done = os.path.join(logs, "completions")
    return os.path.isdir(done) and len(os.listdir(done)) >= config["slurm"]["tasks"]


def finish(config: dict, command: str) -> None:
    """The finish job: write the report; release the dedup lock if every job of the batch is done."""
    path = write_report(config, command)
    status = build_report(config, command)[1]["status"]
    if status == "complete":
        if release_lock(config):
            logger.info("batch complete: dedup lock released")
        if config.get("clean_when_done"):  # delete filtered/ and minhash/ of this batch
            for message in clean_batch(config, command)[1]:
                logger.info(message)
    else:
        logger.warning(f"batch incomplete: the dedup lock is kept. See {path}, then re-run: {command}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--config", required=True, help="YAML config, e.g. scripts/configs/filter_nl_multilingual.yaml"
    )
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--dedup-only",
        action="store_true",
        help="only submit the dedup jobs, for every language folder in <output>/filtered/<SOURCE>/<run_name>/",
    )
    action.add_argument("--check", action="store_true", help="only run the checks, submit nothing")
    action.add_argument("--report", action="store_true", help="write the batch report, submit nothing")
    action.add_argument(
        "--clean",
        action="store_true",
        help="delete the work folders of this finished batch (filtered/ and minhash/; the output, removed/, logs and"
        " the dedup indexes are kept). Refused if the batch is not complete",
    )
    action.add_argument("--finish", action="store_true", help=argparse.SUPPRESS)  # run by the finish job
    parser.add_argument("--dry-run", action="store_true", help="with --clean: only show what would be deleted")
    parser.add_argument("--force", action="store_true", help="take the dedup lock even if another batch holds it")
    parser.add_argument("--launched", action="store_true", help=argparse.SUPPRESS)  # set by the launch job
    args = parser.parse_args()
    config = load_config(args.config)
    try:
        paths = batch_paths(config)
        source_type(config)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    # the command to submit (or resume) this batch, shown in the report
    command = f"python {os.path.abspath(__file__)} --config {os.path.abspath(args.config)}"

    if args.report:
        print(open(write_report(config, command)).read())
        return
    if args.finish:
        finish(config, command)
        return
    if args.clean:
        cleaned, messages = clean_batch(config, command, dry_run=args.dry_run)
        for message in messages:
            print(message)
        if not cleaned:
            raise SystemExit(1)
        return
    if decontam_enabled(config) and config["decontamination"].get("download") and not args.launched:
        errors = download_benchmarks(config)
        for error in errors:
            logger.error(error)
        if errors:
            raise SystemExit("not submitted: benchmarks could not be downloaded (see above)")
    if not check(config, check_slurm=not args.launched):
        raise SystemExit("not submitted: fix the errors above")
    if args.check:
        return

    if dedup_enabled(config) and incremental(config):  # one batch deduplicates at a time
        ok, message = acquire_lock(config, force=args.force)
        if not ok:
            raise SystemExit(f"not submitted: {message}")
        logger.info(message)

    dedup_languages = None
    if args.dedup_only:
        if not dedup_enabled(config):
            raise SystemExit("--dedup-only needs dedup.enabled: true")
        dedup_languages = languages_found(config)
    elif dedup_enabled(config) and not config["languages"]:
        if filter_done(config):  # resuming: the languages are known, submit their dedup jobs from here
            dedup_languages = languages_found(config)
            logger.info(f"filter job done: submitting the dedup jobs of {len(dedup_languages)} languages")
        elif config["dedup"].get("launcher", True):
            logger.info("languages: null: a launch job will submit the dedup jobs when the filter job is done")
        else:
            logger.info("languages: null: the dedup jobs are not submitted now. When the filter job is done, run")
            logger.info(f"    {command} --dedup-only")
    if config["slurm"].get("avoid_low_memory_nodes", True):  # nodes busy with other users' jobs, see preflight
        low = [node for node, _, _ in low_memory_nodes(config)]
        if low:
            config["slurm"]["avoid_nodes"] = [*(config["slurm"].get("avoid_nodes") or []), *low]
            logger.info(f"not running on {len(low)} nodes with too little free memory: {','.join(low)}")
    # the decontamination index: built (in a Slurm job, before the filter job) if missing or out of date. Not from
    # the launch job: the index was checked when the batch was submitted
    build_index = decontam_enabled(config) and not args.launched and decontam_index_status(config)[0] != "ok"
    manifest = write_manifest(config, args.config, "dedup" if dedup_languages is not None else "filter")
    logger.info(f"manifest: {manifest}")
    executors = build_executors(config, dedup_languages, args.config, build_index=build_index)
    add_placeholders(executors)
    for executor in executors:  # each one first submits the job it waits for; a submitted job has a job_id
        if executor.job_id is None:
            executor.run()
    launching = any(executor.job_name.endswith("_launch") for executor in executors)
    if not launching:  # the launch job submits the finish job itself, with the dedup jobs
        # the finish job waits for the last job of every chain (skipped jobs, already done, have job_id -1)
        chains = [executor for executor in executors if not executor.job_name.endswith("_decont_index")]
        last = [
            executor
            for executor in chains
            if executor.job_name.endswith(("_mh4", "_index")) or (len(chains) == 1 and dedup_languages is None)
        ]
        ids = [str(executor.job_id) for executor in last if executor.job_id not in (None, -1)]
        executors.append(build_finish_executor(config, args.config, ids))
        executors[-1].run()
    add_job_ids(config, {executor.job_name: str(executor.job_id) for executor in executors})
    for executor in executors:
        logger.info(f"{executor.job_name}: job {executor.job_id} ({executor.world_size} tasks)")
    logger.info(f"result: {paths['output']}/<language>/{run_name(config)}/*.parquet")
    logger.info(f"report (written by the finish job; or at any time): {command} --report")


if __name__ == "__main__":
    main()
