"""
This file runs the filtering of FineWeb 2 (https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) for all languages
at once (code: https://github.com/huggingface/fineweb-2), then removes near-duplicates in each language. It is Run 1
(processing) of the EKA pipeline; Run 2 is scripts/megatron_tokenize/tokenize_megatron.py.

Input: <root>/raw/<SOURCE>/ (input.type web: WARC files, the html goes through Trafilatura; non_web: jsonl or
parquet that already holds plain text, which skips the URL filter and Trafilatura). Data comes in batches: every run
has a run_name (e.g. batch_2026-12-16), and all its files, logs and Slurm jobs carry <SOURCE>/<run_name>, so batches
and sources never overwrite or skip each other (folders: see scripts/nl_filter/pipeline_ops.py).

1. filter job: we get the text of every page and find its language with GlotLID; every page goes through the
   filters of its own language, with the thresholds of scripts/configs/fineweb2_languages/<language>_<script>.yml
   (english uses the FineWeb filters); final touches: ftfy, pii removal (emails, ips, phone numbers), table artifacts
   -> filtered/<SOURCE>/<run_name>/<language>/*.parquet   (output/... directly if dedup is off)
2. dedup: for every language, MinHash deduplication as in FineWeb-2 (4 Slurm jobs, each one waits for the one
   before it). With dedup.incremental, the batch is also deduplicated against every earlier batch: the MinHash
   index minhash_index/<language>/ keeps the signatures of all batches so far (and gets this batch's)
                                                                 -> output/<SOURCE>/<language>/<run_name>/*.parquet
   Run the batches one after the other: two batches deduplicated at the same time do not see each other.

Run it on the login node, it only submits the Slurm jobs (the dedup jobs wait for the filter job):
    python scripts/nl_filter/filter_nl_multilingual.py --config scripts/configs/filter_nl_multilingual.yaml
Before submitting it checks the config and the cluster (input files, language configs, venv, output folder, GlotLID
model, partition and nodes) and saves a manifest (config, code version, package versions, input files) in
logs/<SOURCE>/<run_name>/. Only the checks: --check.
With languages: null (all languages) the languages are only known once the filter job is done: then run, after it,
    python scripts/nl_filter/filter_nl_multilingual.py --config ... --dedup-only
Batch report (jobs, unfinished tasks with their errors, pages kept and dropped per language and reason), at any
time:  python scripts/nl_filter/filter_nl_multilingual.py --config ... --report
    -> logs/<SOURCE>/<run_name>/report.md, and a line per batch in history.jsonl

Next: scripts/megatron_tokenize/tokenize_megatron.py --per-folder --id-key id --quality-key none
    --input <output>/output/<SOURCE> --idxbin ...   (one Megatron dataset per language and batch)

Needs the word tokenizers of all languages: uv pip install -e ".[io,processing,multilingual]"
"""

import argparse
import os
import sys

import yaml
from loguru import logger

from datatrove.executor.slurm import SlurmPipelineExecutor
from datatrove.pipeline.dedup import MinhashDedupCluster, MinhashDedupFilter, MinhashDedupSignature
from datatrove.pipeline.dedup.minhash import MinhashConfig, MinhashDedupBuckets
from datatrove.pipeline.extractors import Trafilatura
from datatrove.pipeline.filters import LanguageFilter, PerLanguageFilter, URLFilter
from datatrove.pipeline.formatters import FTFYFormatter, PhoneFormatter, PIIFormatter, SymbolLinesFormatter
from datatrove.pipeline.readers import JsonlReader, ParquetReader, WarcReader
from datatrove.pipeline.writers import JsonlWriter, ParquetWriter
from datatrove.utils.hashing import HashConfig


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # pipeline_ops.py sits next to this file
from pipeline_ops import (  # noqa: E402
    WEB,
    batch_paths,
    index_name,
    input_folder,
    input_glob,
    preflight,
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
PLACEHOLDER = "placeholder.parquet"  # empty file, see add_placeholders


def slurm_args(config: dict) -> dict:
    slurm = config["slurm"]
    return {
        "workers": slurm["workers"],
        "partition": slurm["partition"],
        "venv_path": slurm["venv_path"],  # python environment the slurm jobs activate
        # extra sbatch options, e.g. {"nodelist": "soketlab-slurm[042,081]"} to run only on those nodes
        "sbatch_args": slurm.get("sbatch_args") or {},
    }


def dedup_enabled(config: dict) -> bool:
    return config.get("dedup", {}).get("enabled", False)


def incremental(config: dict) -> bool:
    """Deduplicate against the earlier batches too (default: yes)."""
    return config.get("dedup", {}).get("incremental", True)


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
        URLFilter(
            exclusion_writer=JsonlWriter(
                f"{batch_paths(config)['removed']}/url",
                output_filename="${rank}.jsonl",
                compression=None,  # plain jsonl, no gzip
            )
        ),
        Trafilatura(favour_precision=True),
    ]


def build_executor(config: dict) -> SlurmPipelineExecutor:
    """The filter job: pages -> text -> language -> that language's filters -> parquet per language."""
    paths, run, slurm = batch_paths(config), run_name(config), config["slurm"]
    removed = paths["removed"]
    if dedup_enabled(config):  # filtered/<SOURCE>/<run>/<language>/<rank>.parquet
        kept, kept_name = paths["filtered"], "${language}_${language_script}/${rank}.parquet"
    else:  # no dedup: straight to output/<SOURCE>/<language>/<run>/<rank>.parquet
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
                exclusion_writer=JsonlWriter(
                    removed,
                    # reason/language/file, e.g. removed/<SOURCE>/<run>/gopher_qual/hin_Deva/00000.jsonl
                    output_filename="${filter_reason}/${language}_${language_script}/${rank}.jsonl",
                    compression=None,
                ),
            ),
            FTFYFormatter(),  # fix encoding issues. Important in a multilingual setting
            PIIFormatter(),  # remove PII: emails and IP addresses
            # phone numbers (Indian mobiles and landlines, any number with a + country code). pii.phones: false = off
            *([PhoneFormatter()] if config.get("pii", {}).get("phones", True) else []),
            SymbolLinesFormatter(symbols_to_remove=["|"], replace_char="\n"),  # fix trafilatura table artifacts
            ParquetWriter(kept, output_filename=kept_name),  # one folder per language
        ],
        tasks=slurm["tasks"],  # keep the same number when you re-run: finished tasks are skipped
        time=slurm["time"],
        cpus_per_task=slurm["cpus_per_task"],
        mem_per_cpu_gb=slurm["mem_per_cpu_gb"],
        logging_dir=f"{paths['logs']}/filter",  # stats.json: how many documents went in and out of every step
        **slurm_args(config),
    )


def build_dedup_executors(
    config: dict, language: str, depends: SlurmPipelineExecutor | None = None
) -> list[SlurmPipelineExecutor]:
    """MinHash dedup of one language (FineWeb-2 settings): filtered/<SOURCE>/<run>/<language>/ ->
    output/<SOURCE>/<language>/<run>/.
    The 4 jobs: signatures -> buckets -> clusters -> remove the duplicates; each waits for the one before.
    With dedup.incremental, the buckets job also matches against minhash_index/<language>/ (all earlier batches)
    and adds this batch's signatures to it."""
    paths, slurm, dedup, run = batch_paths(config), config["slurm"], config["dedup"], run_name(config)
    filtered, minhash = f"{paths['filtered']}/{language}", f"{paths['minhash']}/{language}"
    logs = f"{paths['logs']}/{language}"
    name = f"{slurm['job_name']}_{source_name(config)}_{run}_{language}"
    # the same number of tasks for jobs 1 and 4: they must read the files in the same way
    tasks = {"tasks": slurm["tasks"], "time": slurm["time"], "mem_per_cpu_gb": slurm["mem_per_cpu_gb"]}

    def reader():
        return ParquetReader(filtered, glob_pattern="*.parquet")

    signatures = SlurmPipelineExecutor(  # 1. a MinHash signature for every page
        job_name=f"{name}_mh1",
        pipeline=[
            reader(),
            # language: the word splitter used to make the n-grams
            MinhashDedupSignature(output_folder=f"{minhash}/signatures", config=MINHASH, language=language),
        ],
        cpus_per_task=slurm["cpus_per_task"],
        logging_dir=f"{logs}/minhash_1_signatures",
        depends=depends,
        **tasks,
        **slurm_args(config),
    )
    buckets = SlurmPipelineExecutor(  # 2. pairs of near-duplicate pages, bucket by bucket
        job_name=f"{name}_mh2",
        pipeline=[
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
                    if incremental(config)
                    else {}
                ),
            )
        ],
        tasks=MINHASH.num_buckets * dedup["tasks_per_bucket"],
        time=slurm["time"],
        cpus_per_task=dedup["bucket_cpus_per_task"],
        mem_per_cpu_gb=slurm["mem_per_cpu_gb"],
        logging_dir=f"{logs}/minhash_2_buckets",
        depends=signatures,
        **slurm_args(config),
    )
    clusters = SlurmPipelineExecutor(  # 3. group the duplicates, choose the pages to remove (one task)
        job_name=f"{name}_mh3",
        pipeline=[
            MinhashDedupCluster(
                input_folder=f"{minhash}/buckets", output_folder=f"{minhash}/remove_ids", config=MINHASH
            )
        ],
        tasks=1,
        time=dedup["cluster_time"],
        cpus_per_task=dedup["cluster_cpus_per_task"],
        mem_per_cpu_gb=dedup["cluster_mem_per_cpu_gb"],  # all duplicate pairs of the language are in memory
        logging_dir=f"{logs}/minhash_3_clusters",
        depends=buckets,
        **slurm_args(config),
    )
    remove = SlurmPipelineExecutor(  # 4. drop the duplicates, write the result
        job_name=f"{name}_mh4",
        pipeline=[
            reader(),
            MinhashDedupFilter(
                input_folder=f"{minhash}/remove_ids",
                exclusion_writer=JsonlWriter(
                    f"{paths['removed']}/dedup/{language}", output_filename="${rank}.jsonl", compression=None
                ),
            ),
            ParquetWriter(f"{paths['output']}/{language}/{run}"),
        ],
        cpus_per_task=slurm["cpus_per_task"],
        logging_dir=f"{logs}/minhash_4_filter",
        depends=clusters,
        **tasks,
        **slurm_args(config),
    )
    return [signatures, buckets, clusters, remove]


def build_executors(config: dict, dedup_languages: list[str] | None = None) -> list[SlurmPipelineExecutor]:
    """Every Slurm job in the order they run: the filter job, then the 4 dedup jobs of each language
    (config languages, or dedup_languages). With dedup_languages, only the dedup jobs (the filter job is done)."""
    if dedup_languages is not None:
        return [ex for language in dedup_languages for ex in build_dedup_executors(config, language)]
    executors = [build_executor(config)]
    if dedup_enabled(config) and config["languages"]:
        for language in config["languages"]:
            executors += build_dedup_executors(config, language, depends=executors[0])
    return executors


def add_placeholders(executors: list[SlurmPipelineExecutor]) -> None:
    """Put an empty parquet file in the folder every dedup job reads (filtered/<SOURCE>/<run>/<language>/).

    A reader stops with "No files found" on an empty folder, so a language with no kept pages would make its dedup
    jobs fail. With this file they just read 0 pages (and write nothing to output/)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    empty = pa.table({"text": pa.array([], pa.string()), "id": pa.array([], pa.string())})
    for executor in executors:
        reader = executor.pipeline[0]
        if isinstance(reader, ParquetReader):
            with reader.data_folder.open(PLACEHOLDER, "wb") as f:
                pq.write_table(empty, f)


def load_config(path: str) -> dict:
    with open(path) as f:
        config = yaml.safe_load(f)
    # a relative language_configs path is taken from the folder of the yaml file, so it works from any folder
    config["language_configs"] = os.path.join(os.path.dirname(os.path.abspath(path)), config["language_configs"])
    return config


def check(config: dict) -> bool:
    """Runs the checks before submitting and logs what they found. Returns False if there is an error."""
    errors, warnings, notes = preflight(config)
    for note in notes:
        logger.info(note)
    for warning in warnings:
        logger.warning(warning)
    for error in errors:
        logger.error(error)
    if not errors:
        logger.info("checks passed")
    return not errors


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
    args = parser.parse_args()
    config = load_config(args.config)
    try:
        paths = batch_paths(config)
        source_type(config)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    command = f"python {' '.join(sys.argv)}"

    if args.report:
        print(open(write_report(config, command.replace(" --report", ""))).read())
        return
    if not check(config):
        raise SystemExit("not submitted: fix the errors above")
    if args.check:
        return

    dedup_languages = None
    if args.dedup_only:
        if not dedup_enabled(config):
            raise SystemExit("--dedup-only needs dedup.enabled: true")
        filtered = paths["filtered"]
        if not os.path.isdir(filtered):
            raise SystemExit(f"{filtered} does not exist: run the filter job of this batch first")
        dedup_languages = sorted(d for d in os.listdir(filtered) if os.path.isdir(os.path.join(filtered, d)))
    elif dedup_enabled(config) and not config["languages"]:
        logger.info("languages: null: the dedup jobs are not submitted now. When the filter job is done, run this")
        logger.info("again with --dedup-only to deduplicate every language it found.")
    manifest = write_manifest(config, args.config, "dedup" if args.dedup_only else "filter")
    logger.info(f"manifest: {manifest}")
    executors = build_executors(config, dedup_languages)
    add_placeholders(executors)
    for executor in executors:  # each one first submits the job it waits for; a submitted job has a job_id
        if executor.job_id is None:
            executor.run()
    for executor in executors:
        logger.info(f"{executor.job_name}: job {executor.job_id} ({executor.world_size} tasks)")
    logger.info(f"result: {paths['output']}/<language>/{run_name(config)}/*.parquet")
    logger.info(f"report when the jobs are done: {command} --report")


if __name__ == "__main__":
    main()
