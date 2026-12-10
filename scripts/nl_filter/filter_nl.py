"""FineWeb base processing on Slurm: WARC -> filters -> jsonl (examples/fineweb.py, first stage; no deduplication).

    WarcReader -> URLFilter -> Trafilatura -> LanguageFilter -> GopherRepetitionFilter -> GopherQualityFilter
    -> C4QualityFilter -> FineWebQualityFilter -> JsonlWriter

Every filter writes the documents it drops to its own folder, so nothing is lost:

    <output>/output/                   kept documents (jsonl.gz)
    <output>/removed/1_url/            dropped by URLFilter
    <output>/removed/2_non_english/    dropped by LanguageFilter, one folder per language
    <output>/removed/3_gopher_rep/     dropped by GopherRepetitionFilter
    <output>/removed/4_gopher_qual/    dropped by GopherQualityFilter
    <output>/removed/5_c4/             dropped by C4QualityFilter
    <output>/removed/6_fineweb_qual/   dropped by FineWebQualityFilter
    <output>/logs/                     datatrove logs; logs/stats.json = documents in/out per step

Settings: scripts/configs/filter_nl.yaml. Run it on the login node (it only submits the Slurm job):

    python scripts/nl_filter/filter_nl.py --config scripts/configs/filter_nl.yaml
"""

import argparse

import yaml

from datatrove.executor.slurm import SlurmPipelineExecutor
from datatrove.pipeline.extractors import Trafilatura
from datatrove.pipeline.filters import (
    C4QualityFilter,
    FineWebQualityFilter,
    GopherQualityFilter,
    GopherRepetitionFilter,
    LanguageFilter,
    URLFilter,
)
from datatrove.pipeline.readers import WarcReader
from datatrove.pipeline.writers.jsonl import JsonlWriter


def build_executor(config: dict) -> SlurmPipelineExecutor:
    out = config["output"].rstrip("/")
    removed = f"{out}/removed"
    slurm = config["slurm"]

    return SlurmPipelineExecutor(
        job_name=slurm["job_name"],
        pipeline=[
            WarcReader(
                config["input"]["path"],
                glob_pattern=config["input"]["glob"],
                limit=config["input"]["limit"],
            ),
            URLFilter(exclusion_writer=JsonlWriter(f"{removed}/1_url")),
            Trafilatura(favour_precision=True),
            LanguageFilter(
                languages=config["languages"],
                exclusion_writer=JsonlWriter(
                    f"{removed}/2_non_english",
                    output_filename="${language}/${rank}.jsonl.gz",  # one folder per language
                ),
            ),
            GopherRepetitionFilter(exclusion_writer=JsonlWriter(f"{removed}/3_gopher_rep")),
            GopherQualityFilter(exclusion_writer=JsonlWriter(f"{removed}/4_gopher_qual")),
            C4QualityFilter(
                filter_no_terminal_punct=False,
                exclusion_writer=JsonlWriter(f"{removed}/5_c4"),
            ),
            FineWebQualityFilter(exclusion_writer=JsonlWriter(f"{removed}/6_fineweb_qual")),
            JsonlWriter(f"{out}/output"),
        ],
        tasks=slurm["tasks"],
        workers=slurm["workers"],
        time=slurm["time"],
        partition=slurm["partition"],
        cpus_per_task=slurm["cpus_per_task"],
        mem_per_cpu_gb=slurm["mem_per_cpu_gb"],
        venv_path=slurm["venv_path"],
        logging_dir=f"{out}/logs",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="YAML config, e.g. scripts/configs/filter_nl.yaml")
    with open(parser.parse_args().config) as f:
        config = yaml.safe_load(f)
    build_executor(config).run()


if __name__ == "__main__":
    main()
