import gzip
import importlib.util
import os
import shutil
import tempfile
import unittest
from unittest import mock

import yaml

from datatrove.data import Document
from datatrove.pipeline.decont import BenchmarkDecontamination
from datatrove.pipeline.dedup import (
    ExactDedupBuildIndex,
    ExactDedupFilter,
    ExactDedupSignature,
    MinhashDedupFilter,
    document_text,
    document_url,
)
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
from datatrove.pipeline.run_command import RunCommand
from datatrove.pipeline.writers import JsonlWriter, ParquetWriter

from ...utils import require_nltk


ROOT = os.path.join(os.path.dirname(__file__), "../../..")
CONFIGS = os.path.join(ROOT, "scripts/configs/fineweb2_languages")
OVERRIDES = os.path.join(ROOT, "scripts/configs/indic_overrides")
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
        # counted per language and reason, for the batch report
        for key in ("tel_Telu/not_selected", "xyz_Latn/no_config", "hin_Deva/language_score", "hin_Deva/gopher_rep"):
            self.assertEqual(step.stats[f"dropped/{key}"].total, 1, key)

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
        self.config["language_overrides"] = os.path.abspath(OVERRIDES)
        # the tests do not depend on the settings of the run in the yaml
        self.config["slurm"]["job_name"] = "nl_filter_multilingual"
        self.config["dedup"].pop("tasks", None)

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
                SymbolLinesFormatter,  # with dedup, PII is masked after it (in the minhash_4 job)
                ParquetWriter,
            ],
        )
        lid, per_language = executor.pipeline[3], executor.pipeline[4]
        self.assertEqual((lid.backend, lid.label_only), ("glotlid", True))
        self.assertEqual(per_language.config_folder, os.path.abspath(CONFIGS))
        self.assertEqual(per_language.language_aliases["anp_Deva"], "hin_Deva")
        self.assertEqual(per_language.exclusion_writer.output_folder.path, "/out/removed/cc/b1")
        self.assertEqual(executor.pipeline[1].exclusion_writer.output_folder.path, "/out/removed/cc/b1/url")
        self.assertEqual(executor.pipeline[-1].output_folder.path, "/out/filtered/cc/b1")  # dedup writes the output
        self.assertEqual(executor.logging_dir.path, "/out/logs/cc/b1/filter")
        self.assertEqual(executor.job_name, "nl_filter_multilingual_cc_b1")
        # no dedup: the filter job removes benchmark text, masks PII and writes the output
        self.config["dedup"]["enabled"] = False
        steps = self.script.build_executor(self.config).pipeline
        self.assertEqual(
            [type(step) for step in steps[6:10]],
            [BenchmarkDecontamination, PIIFormatter, PhoneFormatter, SymbolLinesFormatter],
        )
        self.assertEqual(steps[6].removed_writer.output_folder.path, "/out/removed/cc/b1/decontam")
        self.assertEqual(steps[6].index_folder, self.config["decontamination"]["index"])
        self.config["decontamination"]["enabled"] = False
        self.assertNotIn(
            BenchmarkDecontamination, [type(step) for step in self.script.build_executor(self.config).pipeline]
        )
        self.config["pii"] = {"phones": False}
        self.assertNotIn(PhoneFormatter, [type(step) for step in self.script.build_executor(self.config).pipeline])
        writer = self.script.build_executor(self.config).pipeline[-1]
        self.assertEqual(writer.output_folder.path, "/out/doc_extractor/cc")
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
        self.assertEqual(second[8].pipeline[-1].output_folder.path, "/out/doc_extractor/cc/hin_Deva/b2")

    def test_dedup_jobs(self):
        self.config["languages"] = ["hin_Deva", "eng_Latn"]
        executors = self.script.build_executors(self.config)
        jobs = ("url1", "url2", "exact1", "exact2", "mh1", "mh2", "mh3", "mh4", "index")
        self.assertEqual(
            [ex.job_name for ex in executors],
            ["nl_filter_multilingual_cc_b1"]
            + [f"nl_filter_multilingual_cc_b1_{lang}_{job}" for lang in ("hin_Deva", "eng_Latn") for job in jobs],
        )
        for start in (1, 10):  # each language: url1 waits for the filter job, then each job for the one before it
            chain = [executors[0]] + executors[start : start + 8]
            for before, after in zip(chain, chain[1:]):
                self.assertIs(after.depends, before)
            self.assertIs(executors[start + 8].depends, executors[start + 3])  # index: after the exact find job
        hindi = dict(zip(jobs, executors[1:10]))
        dedup = "/out/minhash/cc/b1/hin_Deva"
        # every job that reads the pages reads the same folder with the same tasks
        for job in ("url1", "exact1", "mh1", "mh4"):
            self.assertEqual(hindi[job].pipeline[0].data_folder.path, "/out/filtered/cc/b1/hin_Deva")
            self.assertEqual(hindi[job].world_size, self.config["slurm"]["tasks"])
        # same URL, then same text, then near-duplicates; dropped pages written once per reason
        self.assertEqual([type(s) for s in hindi["url1"].pipeline], [ParquetReader, ExactDedupSignature])
        self.assertEqual(hindi["url1"].pipeline[1].config.content_getter, document_url)
        self.assertEqual(
            [type(s) for s in hindi["exact1"].pipeline], [ParquetReader, ExactDedupFilter, ExactDedupSignature]
        )
        self.assertEqual(hindi["exact1"].pipeline[2].config.content_getter, document_text)
        excluded = [
            (job, step.exclusion_writer.output_folder.path)
            for job in jobs
            for step in hindi[job].pipeline
            if getattr(step, "exclusion_writer", None)
        ]
        self.assertEqual(
            excluded,
            [
                ("exact1", "/out/removed/cc/b1/url_dedup/hin_Deva"),
                ("mh1", "/out/removed/cc/b1/exact_dedup/hin_Deva"),
                ("mh4", "/out/removed/cc/b1/near_dedup/hin_Deva"),
            ],
        )
        self.assertEqual(
            [type(s) for s in hindi["mh4"].pipeline],
            [
                ParquetReader,
                ExactDedupFilter,
                ExactDedupFilter,
                MinhashDedupFilter,
                BenchmarkDecontamination,  # benchmark text out, before PII masking
                PIIFormatter,
                PhoneFormatter,
                ParquetWriter,
            ],
        )
        self.assertEqual(hindi["mh1"].pipeline[3].language, "hin_Deva")
        self.assertEqual(hindi["mh2"].world_size, 14 * self.config["dedup"]["tasks_per_bucket"])
        self.assertEqual(hindi["mh3"].world_size, 1)
        self.assertEqual(hindi["mh4"].pipeline[-1].output_folder.path, "/out/doc_extractor/cc/hin_Deva/b1")
        self.assertEqual(hindi["mh4"].logging_dir.path, "/out/logs/cc/b1/dedup/hin_Deva/minhash_4_filter")
        # incremental: every step matches against all earlier batches; the index job adds this one
        buckets = hindi["mh2"].pipeline[0]
        self.assertEqual(buckets.index_folder.path, "/out/minhash_index/hin_Deva")
        self.assertEqual((buckets.create_index_name, buckets.only_dedup_in_index), ("cc-b1", False))
        for job, kind in (("url2", "url"), ("exact2", "exact")):
            find = hindi[job].pipeline[0]
            self.assertEqual(find.index_folder.path, f"/out/{kind}_index/hin_Deva")
            self.assertEqual((find.skip_index_name, find.config.only_dedup_in_index), ("cc-b1", False))
            self.assertEqual(find.data_folder.path, f"{dedup}/{kind}/signatures")
        index = hindi["index"]
        self.assertEqual([type(s) for s in index.pipeline], [ExactDedupBuildIndex, ExactDedupBuildIndex])
        self.assertEqual(
            [(s.output_folder.path, s.index_name) for s in index.pipeline],
            [("/out/url_index/hin_Deva", "cc-b1"), ("/out/exact_index/hin_Deva", "cc-b1")],
        )
        self.assertEqual(index.world_size, 1)
        self.config["dedup"]["incremental"] = False
        hindi = self.script.build_executors(self.config)[1:9]  # no index job
        self.assertEqual(len(self.script.build_executors(self.config)), 1 + 2 * 8)
        self.assertIsNone(hindi[1].pipeline[0].index_folder)
        self.assertIsNone(hindi[5].pipeline[0].index_folder)
        # --dedup-only: only the dedup jobs of the given languages, no dependency on a filter job
        only = self.script.build_executors(self.config, dedup_languages=["tel_Telu"])
        self.assertEqual(only[0].job_name, "nl_filter_multilingual_cc_b1_tel_Telu_url1")
        self.assertIsNone(only[0].depends)

    def test_decont_index_job(self):
        """Index missing or out of date: a job builds it first, and the filter job (or the dedup jobs) wait for it."""
        from datatrove.pipeline.decont import BuildDecontIndex

        self.config["languages"] = ["hin_Deva"]
        self.config["decontamination"]["enabled"] = True
        executors = self.script.build_executors(self.config, build_index=True)
        index_job, filter_job = executors[0], executors[1]
        self.assertEqual(index_job.job_name, "nl_filter_multilingual_cc_b1_decont_index")
        self.assertIsInstance(index_job.pipeline[0], BuildDecontIndex)
        self.assertEqual(index_job.world_size, 1)
        self.assertEqual(index_job.pipeline[0].index_folder, self.config["decontamination"]["index"])
        self.assertIs(filter_job.depends, index_job)
        self.assertIs(executors[2].depends, filter_job)  # the dedup jobs still wait for the filter job
        only = self.script.build_executors(self.config, dedup_languages=["hin_Deva"], build_index=True)
        self.assertIs(only[1].depends, only[0])
        # up to date, or decontamination off: no index job
        self.assertIsNone(self.script.build_executors(self.config)[0].depends)
        self.config["decontamination"]["enabled"] = False
        self.assertNotIn("decont_index", self.script.build_executors(self.config, build_index=True)[0].job_name)

    def test_download_benchmarks(self):
        """decontamination.download: true gets the benchmarks that are not there yet, into the folder of their group."""
        import download_benchmarks as dl

        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        os.makedirs(f"{tmp}/benchmarks_indic/MILU")  # already there: not downloaded again
        self.config["decontamination"]["benchmarks"] = [{"path": f"{tmp}/benchmarks_indic/", "name_by": "folder"}]
        got = []
        with mock.patch.object(dl, "download", side_effect=lambda entry, out: got.append((entry["name"], out)) or {}):
            errors = self.script.download_benchmarks(self.config)
        names = {name for name, _ in got}
        self.assertIn("IndicQA", names)
        self.assertNotIn("MILU", names)
        self.assertNotIn("SQuAD", names)  # benchmarks_extra has no folder in the config: an error says so
        self.assertEqual({out for _, out in got}, {tmp})
        self.assertTrue(any("benchmarks_extra" in e for e in errors), errors)
        with mock.patch.object(dl, "download", return_value={"error": "gated"}):
            self.assertTrue(any("gated" in e for e in self.script.download_benchmarks(self.config)))

    def test_dedup_options(self):
        self.config["languages"] = ["hin_Deva"]
        names = lambda: [ex.job_name.rsplit("_", 1)[1] for ex in self.script.build_executors(self.config)[1:]]  # noqa: E731
        self.config["dedup"]["url"] = False
        self.assertEqual(names(), ["exact1", "exact2", "mh1", "mh2", "mh3", "mh4", "index"])
        self.config["dedup"].update(url=True, exact=False)
        self.assertEqual(names(), ["url1", "url2", "mh1", "mh2", "mh3", "mh4", "index"])
        self.config["dedup"].update(exact=True)
        self.config["input"].update(type="non_web", format="jsonl", glob=None)  # no URL: no URL dedup
        self.assertEqual(names(), ["exact1", "exact2", "mh1", "mh2", "mh3", "mh4", "index"])
        self.config["dedup"]["exact_finder_tasks"] = 4
        executors = self.script.build_executors(self.config)
        self.assertEqual(executors[2].world_size, 4)
        self.assertEqual(executors[1].pipeline[-1].finder_workers, 4)

    def test_launch_and_finish_jobs(self):
        self.config["languages"] = None  # unknown until the filter job is done: a launch job submits the dedup
        executors = self.script.build_executors(self.config, config_path="/cfg/run.yaml")
        self.assertEqual([ex.job_name for ex in executors][1], "nl_filter_multilingual_cc_b1_launch")
        launch = executors[1]
        self.assertIs(launch.depends, executors[0])
        self.assertIsInstance(launch.pipeline[0], RunCommand)
        self.assertEqual(launch.pipeline[0].command[-4:], ["--config", "/cfg/run.yaml", "--dedup-only", "--launched"])
        self.assertEqual(
            launch.pipeline[0].command[0], os.path.join(os.path.dirname(self.config["slurm"]["venv_path"]), "python")
        )
        self.config["dedup"]["launcher"] = False
        self.assertEqual(len(self.script.build_executors(self.config, config_path="/cfg/run.yaml")), 1)
        finish = self.script.build_finish_executor(self.config, "/cfg/run.yaml", ["11", "12"])
        self.assertEqual(finish.dependency, "afterany:11:12")
        self.assertEqual(finish.pipeline[0].command[-1], "--finish")
        self.assertEqual(finish.logging_dir.path, "/out/logs/cc/b1/finish")

    def test_sbatch_args(self):
        self.config["languages"] = ["hin_Deva"]
        self.config["slurm"]["sbatch_args"] = {"nodelist": "node[1-2]"}
        self.config["slurm"]["avoid_nodes"] = []
        for executor in self.script.build_executors(self.config):
            self.assertEqual(executor._sbatch_args, {"nodelist": "node[1-2]"})

    def test_dedup_tasks(self):
        self.config["languages"] = ["eng_Latn", "hin_Deva"]
        self.config["slurm"]["tasks"] = 1000
        self.config["dedup"]["tasks"] = {"default": 10, "eng_Latn": 200}
        executors = self.script.build_executors(self.config)
        self.assertEqual(executors[0].world_size, 1000)  # the filter job: one task per file
        sizes = {}
        for executor in executors[1:]:
            language = "eng_Latn" if "_eng_Latn_" in executor.job_name else "hin_Deva"
            if executor.job_name.split("_")[-1] in ("url1", "exact1", "mh1", "mh4"):  # the jobs that read the pages
                sizes.setdefault(language, set()).add(executor.world_size)
        self.assertEqual(sizes, {"eng_Latn": {200}, "hin_Deva": {10}})
        self.config["dedup"]["tasks"] = 50
        self.assertEqual(self.script.dedup_tasks(self.config, "hin_Deva"), 50)
        del self.config["dedup"]["tasks"]
        self.assertEqual(self.script.dedup_tasks(self.config, "hin_Deva"), 1000)

    def test_avoid_nodes_added_to_exclude(self):
        self.config["languages"] = ["hin_Deva"]
        self.config["slurm"]["sbatch_args"] = {"exclude": "node1,node2"}
        self.config["slurm"]["avoid_nodes"] = ["node2", "node3"]
        for executor in self.script.build_executors(self.config):
            self.assertEqual(executor._sbatch_args, {"exclude": "node1,node2,node3"})
        self.config["slurm"]["sbatch_args"] = {}
        self.assertEqual(self.script.sbatch_args(self.config), {"exclude": "node2,node3"})

    def test_threads_limited_in_every_job(self):
        self.config["languages"] = ["hin_Deva"]
        self.config["slurm"]["threads_per_task"] = 1
        venv = self.config["slurm"]["venv_path"]
        for executor in self.script.build_executors(self.config):
            script = executor.get_launch_file_contents({}, "run")
            self.assertIn(f"source {venv} && export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1", script)
            self.assertIn("TOKENIZERS_PARALLELISM=false", script)

    def test_removed_pages_gzip(self):
        self.config["languages"] = ["hin_Deva"]
        executors = self.script.build_executors(self.config)
        writers = [
            getattr(step, name)
            for executor in executors
            for step in executor.pipeline
            for name in ("exclusion_writer", "removed_writer")
            if getattr(step, name, None) is not None
        ]
        self.assertGreaterEqual(len(writers), 4)  # url filter, language filters, dedup, near dedup (+ decontam)
        for writer in writers:
            self.assertEqual(writer.compression, "gzip")
            self.assertTrue(writer.output_filename.template.endswith(".jsonl.gz"))
        self.config["removed_compression"] = None
        writer = self.script.build_executor(self.config).pipeline[1].exclusion_writer
        self.assertIsNone(writer.compression)
        self.assertTrue(writer.output_filename.template.endswith(".jsonl"))

    def test_sources_do_not_clash(self):
        """two sources with the same run_name: different files, logs, jobs and index names"""
        self.config["languages"] = ["hin_Deva"]
        first = self.script.build_executors(self.config)
        self.config["input"]["source"] = "news"
        second = self.script.build_executors(self.config)
        for a, b in zip(first, second):
            self.assertNotEqual(a.logging_dir.path, b.logging_dir.path)
            self.assertNotEqual(a.job_name, b.job_name)
        self.assertEqual(second[6].pipeline[0].create_index_name, "news-b1")
        self.assertEqual(second[6].pipeline[0].index_folder.path, "/out/minhash_index/hin_Deva")  # shared index
        self.assertEqual(second[4].pipeline[0].index_folder.path, "/out/exact_index/hin_Deva")
        self.assertEqual(second[9].pipeline[0].index_name, "news-b1")

    def test_input_folder_and_source_metadata(self):
        self.config["input"].pop("path", None)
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
