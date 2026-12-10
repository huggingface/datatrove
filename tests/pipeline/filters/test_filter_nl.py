import gzip
import importlib.util
import io
import os
import shutil
import tempfile
import unittest

import yaml

from datatrove.executor.local import LocalPipelineExecutor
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

from ...utils import require_fasttext, require_nltk, require_tldextract, require_trafilatura


ROOT = os.path.join(os.path.dirname(__file__), "../../..")
SCRIPT = os.path.join(ROOT, "scripts/nl_filter/filter_nl.py")
CONFIG = os.path.join(ROOT, "scripts/configs/filter_nl.yaml")

GOOD = (
    "The river runs through the old town and past the market square, where people meet every morning. "
    "Local farmers sell fresh fruit, bread and cheese there, and the stalls stay open until noon. "
    "In the afternoon the square is quiet again, and children play near the fountain while their parents rest. "
    "The town council has kept the market in the same place for more than three hundred years. "
    "Visitors often say that this is the best way to see how the people of the region live and work. "
    "Many of the buildings around the square were built in the seventeenth century and are still in use today."
)
PAGES = {  # url -> page text; only the first one should be kept
    "https://example.org/good": GOOD,
    "https://www.pornhub.com/x": GOOD,  # 1_url
    "https://example.org/fr": "Ceci est un texte en français. Il parle de la ville de Paris et de son histoire. " * 20,
    "https://example.org/rep": "buy now buy now buy now cheap cheap cheap. " * 200,  # 3_gopher_rep
}


def load_script():
    spec = importlib.util.spec_from_file_location("filter_nl", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_config(**changes) -> dict:
    with open(CONFIG) as f:
        config = yaml.safe_load(f)
    config.update(changes)
    return config


def write_warc(path: str) -> None:
    """A small WARC file with one HTML page per entry of PAGES."""
    from warcio.statusandheaders import StatusAndHeaders
    from warcio.warcwriter import WARCWriter

    with open(path, "wb") as f:
        writer = WARCWriter(f, gzip=True)
        for url, text in PAGES.items():
            html = f"<html><head><title>Page</title></head><body><article><p>{text}</p></article></body></html>"
            headers = StatusAndHeaders("200 OK", [("Content-Type", "text/html; charset=utf-8")], protocol="HTTP/1.1")
            record = writer.create_warc_record(
                url, "response", payload=io.BytesIO(html.encode()), http_headers=headers
            )
            writer.write_record(record)


class TestFilterNlPipeline(unittest.TestCase):
    def test_pipeline_matches_fineweb(self):
        executor = load_script().build_executor(load_config(output="/out/"))
        self.assertEqual(
            [type(step) for step in executor.pipeline],
            [
                WarcReader,
                URLFilter,
                Trafilatura,
                LanguageFilter,
                GopherRepetitionFilter,
                GopherQualityFilter,
                C4QualityFilter,
                FineWebQualityFilter,
                JsonlWriter,
            ],
        )
        steps = executor.pipeline
        self.assertFalse(steps[6].filter_no_terminal_punct)  # as in FineWeb
        self.assertEqual(steps[-1].output_folder.path, "/out/output")
        self.assertEqual(executor.logging_dir.path, "/out/logs")
        self.assertEqual((executor.world_size, executor.partition), (140, "defq"))

    def test_intermediate_folders(self):
        steps = load_script().build_executor(load_config(output="/out")).pipeline
        folders = [step.exclusion_writer.output_folder.path for step in steps if hasattr(step, "exclusion_writer")]
        self.assertEqual(
            folders,
            [
                "/out/removed/1_url",
                "/out/removed/2_non_english",
                "/out/removed/3_gopher_rep",
                "/out/removed/4_gopher_qual",
                "/out/removed/5_c4",
                "/out/removed/6_fineweb_qual",
            ],
        )


@require_trafilatura
@require_nltk
@require_fasttext
@require_tldextract
class TestFilterNlRun(unittest.TestCase):
    """The script's pipeline, run locally on a small WARC file."""

    def test_run(self):
        import json

        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        os.makedirs(f"{tmp}/warc/seg/warc")
        write_warc(f"{tmp}/warc/seg/warc/test.warc.gz")

        config = load_config(output=f"{tmp}/out")
        config["input"]["path"] = f"{tmp}/warc"
        pipeline = load_script().build_executor(config).pipeline
        LocalPipelineExecutor(pipeline, tasks=1, logging_dir=f"{tmp}/out/logs").run()

        def urls(path):
            with gzip.open(path, "rt") as f:
                return [json.loads(line)["metadata"]["url"] for line in f]

        self.assertEqual(urls(f"{tmp}/out/output/00000.jsonl.gz"), ["https://example.org/good"])
        self.assertEqual(urls(f"{tmp}/out/removed/1_url/00000.jsonl.gz"), ["https://www.pornhub.com/x"])
        self.assertEqual(urls(f"{tmp}/out/removed/2_non_english/fr/00000.jsonl.gz"), ["https://example.org/fr"])
        self.assertEqual(urls(f"{tmp}/out/removed/3_gopher_rep/00000.jsonl.gz"), ["https://example.org/rep"])


if __name__ == "__main__":
    unittest.main()
