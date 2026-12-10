"""Text parquet/jsonl -> FineWeb filters -> filtered parquet, on Slurm (like examples/fineweb.py, without the text
extraction and the deduplication). Settings: scripts/configs/filter_nl.yaml.

    URLFilter -> LanguageFilter -> GopherRepetitionFilter -> GopherQualityFilter -> C4QualityFilter -> FineWebQualityFilter

Output: <output>/kept/*.parquet (input columns + language, language_score), <output>/removed/<n>_<filter>/ (dropped
documents), <output>/logs/stats.json (counts per filter, written by the stats job after the filter job).
Run it on a login node; it returns once the jobs are submitted.

    python scripts/nl_filter/filter_nl.py --config scripts/configs/filter_nl.yaml
"""

import argparse

import yaml

from datatrove.executor.slurm import SlurmPipelineExecutor
from datatrove.pipeline.filters import (
    C4QualityFilter,
    FineWebQualityFilter,
    GopherQualityFilter,
    GopherRepetitionFilter,
    LanguageFilter,
    URLFilter,
)
from datatrove.pipeline.readers import JsonlReader, ParquetReader
from datatrove.pipeline.writers import JsonlWriter, ParquetWriter


def build_executor(cfg: dict) -> SlurmPipelineExecutor:
    inp, out, flt, slurm = cfg["input"], cfg["output"].rstrip("/"), cfg["filters"], cfg["slurm"]
    id_key, text_key = inp.get("id_key", "uuid"), inp.get("text_key", "text")

    def removed(name):  # where a filter writes the documents it drops
        return JsonlWriter(f"{out}/removed/{name}") if cfg.get("write_removed", True) else None

    def to_row(self, doc):  # kept parquet: the input columns again (ready for examples/megatron_tokenize)
        return {id_key: doc.id, text_key: doc.text, **doc.metadata}

    reader = ParquetReader if inp.get("format", "parquet") == "parquet" else JsonlReader
    filters = {
        "url": lambda: URLFilter(exclusion_writer=removed("1_url")),
        "language": lambda: LanguageFilter(
            languages=flt.get("languages", ["en"]),
            language_threshold=flt.get("language_threshold", 0.65),
            exclusion_writer=removed("2_language"),
        ),
        "gopher_repetition": lambda: GopherRepetitionFilter(exclusion_writer=removed("3_gopher_rep")),
        "gopher_quality": lambda: GopherQualityFilter(exclusion_writer=removed("4_gopher_qual")),
        "c4": lambda: C4QualityFilter(filter_no_terminal_punct=False, exclusion_writer=removed("5_c4")),
        "fineweb_quality": lambda: FineWebQualityFilter(exclusion_writer=removed("6_fineweb_qual")),
    }
    return SlurmPipelineExecutor(
        job_name=slurm.get("job_name", "nl_filter"),
        pipeline=[
            reader(
                inp["path"],
                glob_pattern=inp.get("glob", "**/*.parquet"),
                text_key=text_key,
                id_key=id_key,
                limit=inp.get("limit", -1),
            ),
            *[make() for name, make in filters.items() if flt.get(name, True)],
            ParquetWriter(f"{out}/kept", output_filename="${rank}.parquet", adapter=to_row),
        ],
        tasks=slurm["tasks"],
        workers=slurm.get("workers", -1),
        cpus_per_task=slurm.get("cpus_per_task", 2),
        mem_per_cpu_gb=slurm.get("mem_per_cpu_gb", 4),
        partition=slurm["partition"],
        time=slurm.get("time", "24:00:00"),
        venv_path=slurm.get("venv_path"),
        logging_dir=f"{out}/logs",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    with open(parser.parse_args().config) as f:
        build_executor(yaml.safe_load(f)).run()


if __name__ == "__main__":
    main()
