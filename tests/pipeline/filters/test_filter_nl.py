import importlib.util
import os
import shutil
import tempfile
import unittest

import yaml

from datatrove.executor.local import LocalPipelineExecutor
from datatrove.pipeline.filters import (
    C4QualityFilter,
    FineWebQualityFilter,
    GopherQualityFilter,
    GopherRepetitionFilter,
    LanguageFilter,
    URLFilter,
)
from datatrove.pipeline.readers import ParquetReader
from datatrove.pipeline.writers import ParquetWriter

from ...utils import require_fasttext, require_nltk, require_pyarrow, require_tldextract


ROOT = os.path.join(os.path.dirname(__file__), "../../..")
SCRIPT = os.path.join(ROOT, "scripts/nl_filter/filter_nl.py")
CONFIG = os.path.join(ROOT, "scripts/configs/filter_nl.yaml")

GOOD = (
    "The river runs through the old town and past the market square, where people meet every morning. "
    "Local farmers sell fresh fruit, bread and cheese there, and the stalls stay open until noon. "
    "In the afternoon the square is quiet again, and children play near the fountain while their parents rest. "
    "The town council has kept the market in the same place for more than three hundred years. "
    "Visitors often say that this is the best way to see how the people of the region live and work. "
    "Many of the buildings around the square were built in the seventeenth century and are still in use today. "
)
BAD = [
    "Ceci est un texte en français. Il parle de la ville de Paris et de son histoire. " * 20,
    "buy now buy now buy now cheap cheap cheap\n" * 200,
    "Too short text here.",
    "Lorem ipsum dolor sit amet, consectetur adipiscing elit. " * 40,
]
ALL_FILTERS = [
    URLFilter,
    LanguageFilter,
    GopherRepetitionFilter,
    GopherQualityFilter,
    C4QualityFilter,
    FineWebQualityFilter,
]


def load_script():
    spec = importlib.util.spec_from_file_location("filter_nl", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def config(**changes):
    with open(CONFIG) as f:
        cfg = yaml.safe_load(f)
    cfg.update(changes)
    return cfg


class TestFilterNl(unittest.TestCase):
    def test_pipeline_from_yaml(self):
        ex = load_script().build_executor(config(output="/out/"))
        steps = ex.pipeline
        self.assertIsInstance(steps[0], ParquetReader)
        self.assertEqual([type(s) for s in steps[1:-1]], ALL_FILTERS)
        self.assertFalse(steps[5].filter_no_terminal_punct)  # as in FineWeb
        self.assertEqual(steps[1].exclusion_writer.output_folder.path, "/out/removed/1_url")
        self.assertIsInstance(steps[-1], ParquetWriter)
        self.assertEqual(steps[-1].output_folder.path, "/out/kept")
        self.assertEqual((ex.world_size, ex.partition, ex.logging_dir.path), (140, "defq", "/out/logs"))

    def test_disable_filters(self):
        cfg = config(output="/out", write_removed=False)
        cfg["filters"].update(url=False, c4=False)
        steps = load_script().build_executor(cfg).pipeline
        self.assertEqual(
            [type(s) for s in steps[1:-1]],
            [LanguageFilter, GopherRepetitionFilter, GopherQualityFilter, FineWebQualityFilter],
        )
        self.assertTrue(all(s.exclusion_writer is None for s in steps[1:-1]))


@require_pyarrow
@require_nltk
@require_fasttext
@require_tldextract
class TestFilterNlRun(unittest.TestCase):
    """The script's pipeline, run locally on documents that the filters should drop."""

    def test_run(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        os.makedirs(f"{tmp}/input")
        rows = [{"uuid": f"good-{i}", "url": f"https://example.org/{i}", "text": GOOD} for i in range(3)]
        rows += [{"uuid": f"bad-{i}", "url": f"https://example.org/b{i}", "text": t} for i, t in enumerate(BAD)]
        rows.append({"uuid": "bad-url", "url": "https://www.pornhub.com/x", "text": GOOD})
        pq.write_table(pa.Table.from_pylist(rows), f"{tmp}/input/part_0.parquet")

        cfg = config(output=f"{tmp}/out")
        cfg["input"]["path"] = f"{tmp}/input"
        pipeline = load_script().build_executor(cfg).pipeline
        LocalPipelineExecutor(pipeline, tasks=1, logging_dir=f"{tmp}/out/logs").run()

        kept = pq.read_table(f"{tmp}/out/kept").to_pylist()
        self.assertEqual(sorted(r["uuid"] for r in kept), ["good-0", "good-1", "good-2"])
        self.assertTrue(all(r["language"] == "en" and r["url"].startswith("https://example.org") for r in kept))
        for folder in ("1_url", "2_language"):
            self.assertTrue(os.listdir(f"{tmp}/out/removed/{folder}"))


if __name__ == "__main__":
    unittest.main()
