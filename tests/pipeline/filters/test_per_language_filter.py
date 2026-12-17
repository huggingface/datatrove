import gzip
import importlib.util
import os
import shutil
import tempfile
import unittest

import yaml

from datatrove.data import Document
from datatrove.pipeline.extractors import Trafilatura
from datatrove.pipeline.filters import (
    C4QualityFilter,
    FineWebQualityFilter,
    GopherQualityFilter,
    GopherRepetitionFilter,
    LambdaFilter,
    LanguageFilter,
    PerLanguageFilter,
    URLFilter,
)
from datatrove.pipeline.formatters import FTFYFormatter, PhoneFormatter, PIIFormatter, SymbolLinesFormatter
from datatrove.pipeline.readers import JsonlReader, ParquetReader, WarcReader
from datatrove.pipeline.writers import JsonlWriter, ParquetWriter

from ...utils import require_nltk


ROOT = os.path.join(os.path.dirname(__file__), "../../..")
CONFIGS = os.path.join(ROOT, "scripts/configs/fineweb2_languages")
SCRIPT = os.path.join(ROOT, "scripts/nl_filter/filter_nl_multilingual.py")
SCRIPT_CONFIG = os.path.join(ROOT, "scripts/configs/filter_nl_multilingual.yaml")


def doc(lang_script: str, score: float = 1.0, text: str = "some text") -> Document:
    lang, script = lang_script.split("_")
    return Document(text=text, id="1", metadata={"language": lang, "language_script": script, "language_score": score})


@require_nltk
class TestPerLanguageFilter(unittest.TestCase):
    def test_fineweb2_language_uses_its_config(self):
        filters = PerLanguageFilter(CONFIGS).get_filters("hin_Deva")
        with open(f"{CONFIGS}/hin_Deva.yml") as f:
            config = yaml.safe_load(f)
        self.assertEqual(
            [name for name, _ in filters], ["language_score", "gopher_rep", "fineweb_qual", "gopher_qual"]
        )
        self.assertEqual(
            [type(f) for _, f in filters],
            [LambdaFilter, GopherRepetitionFilter, FineWebQualityFilter, GopherQualityFilter],
        )
        gopher_rep, fineweb_qual, gopher_qual = (f for _, f in filters[1:])
        self.assertEqual(gopher_rep.dup_line_frac, config["dup_line_frac"])
        self.assertEqual(gopher_rep.dup_para_frac, 0)  # disabled in FineWeb-2
        self.assertEqual(fineweb_qual.line_punct_thr, config["line_punct_thr"])
        self.assertEqual(fineweb_qual.char_duplicates_ratio, 0.1)
        self.assertEqual(gopher_qual.stop_words, set(config["stopwords"]))
        self.assertEqual(gopher_qual.language, "hin_Deva")

    def test_english_uses_fineweb_filters(self):
        filters = PerLanguageFilter(CONFIGS).get_filters("eng_Latn")
        self.assertIn(C4QualityFilter, [type(f) for _, f in filters])
        self.assertFalse(dict(filters)["c4"].filter_no_terminal_punct)

    def test_missing_config_folder_fails(self):
        with self.assertRaises(FileNotFoundError):
            PerLanguageFilter("/no/such/folder")

    def test_drop_reasons(self):
        step = PerLanguageFilter(CONFIGS, languages=["hin_Deva", "xyz_Latn"])
        self.assertEqual(step.filter(doc("tel_Telu")), (False, "not_selected"))
        self.assertEqual(step.filter(doc("xyz_Latn")), (False, "no_config"))
        with open(f"{CONFIGS}/hin_Deva.yml") as f:
            min_score = yaml.safe_load(f)["language_score"]
        self.assertEqual(step.filter(doc("hin_Deva", score=min_score - 0.01)), (False, "language_score"))
        # a 2-word text: the first quality filter in the FineWeb-2 order (gopher_rep) drops it
        self.assertEqual(step.filter(doc("hin_Deva", text="बहुत छोटा")), (False, "gopher_rep"))

    def test_language_aliases(self):
        """GlotLID often labels Hindi as Angika (anp_Deva): with an alias the page is treated as Hindi."""
        step = PerLanguageFilter(CONFIGS, languages=["hin_Deva"], language_aliases={"anp_Deva": "hin_Deva"})
        with open(f"{CONFIGS}/hin_Deva.yml") as f:
            min_score = yaml.safe_load(f)["language_score"]
        page = doc("anp_Deva", score=min_score - 0.01)
        self.assertEqual(step.filter(page), (False, "language_score"))  # Hindi's minimum score is used
        self.assertEqual(
            (page.metadata["language"], page.metadata["language_script"], page.metadata["glotlid_language"]),
            ("hin", "Deva", "anp_Deva"),
        )
        self.assertEqual(
            PerLanguageFilter(CONFIGS, languages=["hin_Deva"]).filter(doc("anp_Deva")), (False, "not_selected")
        )
        with self.assertRaises(ValueError):
            PerLanguageFilter(CONFIGS, language_aliases={"anp_Deva": "hindi"})

    def test_dropped_documents_saved_by_reason_and_language(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        step = PerLanguageFilter(
            CONFIGS,
            languages=["hin_Deva"],
            exclusion_writer=JsonlWriter(
                tmp, output_filename="${filter_reason}/${language}_${language_script}/${rank}.jsonl.gz"
            ),
        )
        self.assertEqual(list(step.run([doc("tel_Telu"), doc("hin_Deva", score=0.1)])), [])
        for folder in ("not_selected/tel_Telu", "language_score/hin_Deva"):
            with gzip.open(f"{tmp}/{folder}/00000.jsonl.gz", "rt") as f:
                self.assertEqual(len(f.readlines()), 1)


class TestFilterNlMultilingualScript(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location("filter_nl_multilingual", SCRIPT)
        self.script = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.script)
        with open(SCRIPT_CONFIG) as f:
            self.config = yaml.safe_load(f)
        self.config["output"] = "/out"
        self.config["run_name"] = "b1"
        self.config["input"]["source"] = "cc"
        self.config["language_configs"] = os.path.abspath(CONFIGS)

    def test_pipeline(self):
        executor = self.script.build_executor(self.config)
        self.assertEqual(
            [type(step) for step in executor.pipeline],
            [
                WarcReader,
                URLFilter,
                Trafilatura,
                LanguageFilter,
                PerLanguageFilter,
                FTFYFormatter,
                PIIFormatter,
                PhoneFormatter,
                SymbolLinesFormatter,
                ParquetWriter,
            ],
        )
        lid, per_language = executor.pipeline[3], executor.pipeline[4]
        self.assertEqual((lid.backend, lid.label_only), ("glotlid", True))
        self.assertEqual(per_language.config_folder, os.path.abspath(CONFIGS))
        self.assertEqual(per_language.language_aliases["anp_Deva"], "hin_Deva")
        self.assertEqual(per_language.exclusion_writer.output_folder.path, "/out/removed/cc/b1")
        self.assertEqual(executor.pipeline[1].exclusion_writer.output_folder.path, "/out/removed/cc/b1/url")
        self.assertEqual(executor.pipeline[-1].output_folder.path, "/out/filtered/cc/b1")  # dedup writes output/
        self.assertEqual(executor.logging_dir.path, "/out/logs/cc/b1/filter")
        self.assertEqual(executor.job_name, "nl_filter_multilingual_cc_b1")
        self.config["pii"] = {"phones": False}
        self.assertNotIn(PhoneFormatter, [type(step) for step in self.script.build_executor(self.config).pipeline])
        self.config["dedup"]["enabled"] = False
        writer = self.script.build_executor(self.config).pipeline[-1]
        self.assertEqual(writer.output_folder.path, "/out/output/cc")
        self.assertEqual(writer.output_filename.template, "${language}_${language_script}/b1/${rank}.parquet")

    def test_run_name_required(self):
        for bad in (None, "", "a/b", "a b", "${rank}"):
            self.config["run_name"] = bad
            with self.assertRaises(ValueError):
                self.script.build_executor(self.config)
        self.config["run_name"] = "b1"
        for bad in (None, "", "a/b", ".hidden"):
            self.config["input"]["source"] = bad
            with self.assertRaises(ValueError):
                self.script.build_executor(self.config)

    def test_batches_do_not_clash(self):
        """two batches into one output folder: different files, logs and job names"""
        self.config["languages"] = ["hin_Deva"]
        first = self.script.build_executors(self.config)
        self.config["run_name"] = "b2"
        second = self.script.build_executors(self.config)
        for a, b in zip(first, second):
            self.assertNotEqual(a.logging_dir.path, b.logging_dir.path)
            self.assertNotEqual(a.job_name, b.job_name)
        self.assertEqual(second[1].pipeline[0].data_folder.path, "/out/filtered/cc/b2/hin_Deva")
        self.assertEqual(second[4].pipeline[-1].output_folder.path, "/out/output/cc/hin_Deva/b2")

    def test_dedup_jobs(self):
        self.config["languages"] = ["hin_Deva", "eng_Latn"]
        executors = self.script.build_executors(self.config)
        names = [ex.job_name for ex in executors]
        self.assertEqual(
            names,
            ["nl_filter_multilingual_cc_b1"]
            + [
                f"nl_filter_multilingual_cc_b1_{lang}_mh{i}" for lang in ("hin_Deva", "eng_Latn") for i in (1, 2, 3, 4)
            ],
        )
        for start in (1, 5):  # each language: mh1 waits for the filter job, then each job for the one before it
            chain = [executors[0]] + executors[start : start + 4]
            for before, after in zip(chain, chain[1:]):
                self.assertIs(after.depends, before)
        hindi = executors[1:5]
        self.assertEqual(hindi[0].pipeline[0].data_folder.path, "/out/filtered/cc/b1/hin_Deva")
        self.assertEqual(hindi[0].pipeline[1].language, "hin_Deva")
        self.assertEqual(hindi[1].world_size, 14 * self.config["dedup"]["tasks_per_bucket"])
        self.assertEqual(hindi[2].world_size, 1)
        self.assertEqual(hindi[3].pipeline[-1].output_folder.path, "/out/output/cc/hin_Deva/b1")
        self.assertEqual(hindi[3].pipeline[1].exclusion_writer.output_folder.path, "/out/removed/cc/b1/dedup/hin_Deva")
        # incremental: the buckets job matches against all earlier batches and adds this one to the index
        buckets = hindi[1].pipeline[0]
        self.assertEqual(buckets.index_folder.path, "/out/minhash_index/hin_Deva")
        self.assertEqual((buckets.create_index_name, buckets.only_dedup_in_index), ("cc-b1", False))
        self.config["dedup"]["incremental"] = False
        self.assertIsNone(self.script.build_executors(self.config)[2].pipeline[0].index_folder)
        # --dedup-only: only the dedup jobs of the given languages, no dependency on a filter job
        only = self.script.build_executors(self.config, dedup_languages=["tel_Telu"])
        self.assertEqual(
            [ex.job_name for ex in only], [f"nl_filter_multilingual_cc_b1_tel_Telu_mh{i}" for i in (1, 2, 3, 4)]
        )
        self.assertIsNone(only[0].depends)

    def test_sbatch_args(self):
        self.config["languages"] = ["hin_Deva"]
        self.config["slurm"]["sbatch_args"] = {"nodelist": "node[1-2]"}
        for executor in self.script.build_executors(self.config):
            self.assertEqual(executor._sbatch_args, {"nodelist": "node[1-2]"})

    def test_all_languages_submits_no_dedup_jobs(self):
        self.config["languages"] = None  # unknown until the filter job is done: --dedup-only later
        self.assertEqual(len(self.script.build_executors(self.config)), 1)

    def test_sources_do_not_clash(self):
        """two sources with the same run_name: different files, logs, jobs and index names"""
        self.config["languages"] = ["hin_Deva"]
        first = self.script.build_executors(self.config)
        self.config["input"]["source"] = "news"
        second = self.script.build_executors(self.config)
        for a, b in zip(first, second):
            self.assertNotEqual(a.logging_dir.path, b.logging_dir.path)
            self.assertNotEqual(a.job_name, b.job_name)
        self.assertEqual(second[2].pipeline[0].create_index_name, "news-b1")
        self.assertEqual(second[2].pipeline[0].index_folder.path, "/out/minhash_index/hin_Deva")  # shared index

    def test_input_folder_and_source_metadata(self):
        del self.config["input"]["path"]
        self.config["input"]["root"] = "/data/eka"
        reader = self.script.build_executor(self.config).pipeline[0]
        self.assertEqual(reader.data_folder.path, "/data/eka/raw/cc")
        self.assertEqual(reader.default_metadata, {"source": "cc"})
        self.config["input"]["path"] = "/elsewhere"  # path wins over root/raw/source
        self.assertEqual(self.script.build_executor(self.config).pipeline[0].data_folder.path, "/elsewhere")

    def test_type_selector(self):
        """non_web: plain text files skip the URL filter and Trafilatura; the rest of the pipeline is the same"""
        self.config["input"].update(type="non_web", format="parquet", glob=None, text_key="content")
        steps = self.script.build_executor(self.config).pipeline
        self.assertEqual([type(step) for step in steps[:3]], [ParquetReader, LanguageFilter, PerLanguageFilter])
        self.assertEqual((steps[0].glob_pattern, steps[0].text_key), ("**/*.parquet", "content"))
        self.config["input"]["format"] = "jsonl"
        self.assertIsInstance(self.script.build_executor(self.config).pipeline[0], JsonlReader)
        for key, bad in (("type", "pdf"), ("format", "csv")):
            self.config["input"][key] = bad
            with self.assertRaises(ValueError):
                self.script.build_executor(self.config)
            self.config["input"].update(type="non_web", format="jsonl")

    def test_placeholders(self):
        import pyarrow.parquet as pq

        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        self.config.update(output=tmp, languages=["tam_Taml"])
        executors = self.script.build_executors(self.config)
        self.script.add_placeholders(executors)
        self.assertEqual(pq.read_table(f"{tmp}/filtered/cc/b1/tam_Taml/placeholder.parquet").num_rows, 0)


if __name__ == "__main__":
    unittest.main()
