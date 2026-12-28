import gzip
import importlib.util
import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

import pyarrow as pa
import pyarrow.parquet as pq
import yaml


ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
OPS = os.path.join(ROOT, "scripts/nl_filter/pipeline_ops.py")
SCRIPT_CONFIG = os.path.join(ROOT, "scripts/configs/filter_nl_multilingual.yaml")
CONFIGS = os.path.join(ROOT, "scripts/configs/fineweb2_languages")


def load_ops():
    spec = importlib.util.spec_from_file_location("pipeline_ops", OPS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class OpsTestCase(unittest.TestCase):
    def setUp(self):
        self.ops = load_ops()
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        with open(SCRIPT_CONFIG) as f:
            self.config = yaml.safe_load(f)
        raw = os.path.join(self.tmp, "root/raw/cc/seg0/warc")
        os.makedirs(raw)
        for i in range(2):
            with gzip.open(os.path.join(raw, f"{i}.warc.gz"), "wb") as f:
                f.write(b"x")
        venv = os.path.join(self.tmp, "venv/bin")
        os.makedirs(venv)
        for name in ("activate", "python"):
            open(os.path.join(venv, name), "w").close()
        self.config["input"] = {"root": f"{self.tmp}/root", "source": "cc", "type": "web", "limit": -1}
        self.config.update(output=f"{self.tmp}/out", run_name="b1", language_configs=os.path.abspath(CONFIGS))
        self.config["language_overrides"] = os.path.abspath(os.path.join(CONFIGS, "../indic_overrides"))
        self.config["decontamination"]["enabled"] = False  # no benchmark index in tests unless a test builds one
        self.config["slurm"].update(tasks=2, venv_path=f"{venv}/activate", sbatch_args={})
        # no Slurm commands in tests unless a test says otherwise
        patcher = mock.patch.object(self.ops, "_sinfo", return_value=None)
        patcher.start()
        self.addCleanup(patcher.stop)


class TestPreflight(OpsTestCase):
    def test_repo_config_paths_must_be_replaced(self):
        with open(SCRIPT_CONFIG) as f:
            config = yaml.safe_load(f)
        errors, _, _ = self.ops.preflight(config, check_slurm=False)
        self.assertEqual(len(errors), 1)
        for key in ("input.root", "output", "slurm.venv_path", "decontamination.index"):
            self.assertIn(key, errors[0])
        # decontamination off: its paths are not used, so they may stay
        config["decontamination"]["enabled"] = False
        self.assertNotIn("decontamination.index", self.ops.preflight(config, check_slurm=False)[0][0])

    def test_decontamination_index(self):
        bench = f"{self.tmp}/bench"
        self.config["decontamination"].update(
            enabled=True, index=f"{self.tmp}/index", benchmarks=[{"path": bench, "name_by": "folder"}]
        )
        # no benchmark folder: refused, with how to get the benchmarks
        errors, _, _ = self.ops.preflight(self.config)
        self.assertTrue(any("download" in e for e in errors), errors)
        # benchmarks there, no index: not an error, a job builds it
        os.makedirs(f"{bench}/QA")
        with open(f"{bench}/QA/test.jsonl", "w") as f:
            f.write(
                json.dumps({"question": "one two three four five six seven eight nine ten eleven twelve x"}) + "\n"
            )
        errors, _, notes = self.ops.preflight(self.config)
        self.assertEqual(errors, [])
        self.assertTrue(any("missing" in n and "builds it" in n for n in notes), notes)
        self.assertEqual(self.ops.decontam_index_status(self.config)[0], "missing")
        from datatrove.pipeline.decont import rebuild_index

        rebuild_index(self.config["decontamination"]["benchmarks"], f"{self.tmp}/index")
        self.assertEqual(self.ops.decontam_index_status(self.config)[0], "ok")
        self.assertTrue(any("up to date" in n for n in self.ops.preflight(self.config)[2]))
        # older configs with only the index: used as it is, with a warning
        del self.config["decontamination"]["benchmarks"]
        errors, warnings, _ = self.ops.preflight(self.config)
        self.assertEqual(errors, [])
        self.assertTrue(any("no benchmarks listed" in w for w in warnings), warnings)
        self.assertEqual(self.ops.decontam_index_status(self.config)[0], "ok")
        self.config["decontamination"]["index"] = f"{self.tmp}/none"
        self.assertTrue(any("no index" in e for e in self.ops.preflight(self.config)[0]))

    def test_good_config(self):
        errors, warnings, notes = self.ops.preflight(self.config)
        self.assertEqual(errors, [])
        self.assertTrue(any("sinfo" in w for w in warnings))
        self.assertEqual(notes, [])

    def test_errors(self):
        cases = {
            "no files": lambda c: c["input"].update(glob="*.nothing"),
            "missing config": lambda c: c.update(languages=["hin_Deva", "xxx_Latn"]),
            "venv": lambda c: c["slurm"].update(venv_path=f"{self.tmp}/missing/activate"),
            "space": lambda c: c["slurm"].update(venv_path=f"{self.tmp}/a b/activate"),
            "bad name": lambda c: c.update(run_name="a/b"),
        }
        for name, change in cases.items():
            with self.subTest(name):
                config = json.loads(json.dumps(self.config))
                change(config)
                errors, _, _ = self.ops.preflight(config)
                self.assertTrue(errors, name)

    def test_more_tasks_than_files(self):
        self.config["slurm"]["tasks"] = 5
        _, warnings, _ = self.ops.preflight(self.config)
        self.assertTrue(any("only 2 input files" in w for w in warnings))

    def test_launch_job_does_not_check_slurm(self):
        """sinfo may show nothing on a compute node: the launch job does not check the partition again"""
        with mock.patch.object(self.ops, "_sinfo", return_value="") as sinfo:
            errors, warnings, notes = self.ops.preflight(self.config, check_slurm=False)
        self.assertEqual(errors, [])
        sinfo.assert_not_called()
        self.assertTrue(any("not checked again" in note for note in notes))

    def test_partition_and_nodes(self):
        self.config["slurm"]["sbatch_args"] = {"nodelist": "node1"}
        answers = {
            "partition missing": ["", ""],
            "node missing": ["node1 idle\n", "", ""],
            "node drained": ["node1 drain\n", "node1 drain\n", ""],
        }
        for name, outputs in answers.items():
            with self.subTest(name), mock.patch.object(self.ops, "_sinfo", side_effect=outputs):
                errors, _, _ = self.ops.preflight(self.config)
                self.assertTrue(errors, name)
        with mock.patch.object(self.ops, "_sinfo", side_effect=["node1 idle\n", "node1 idle\n", ""]):
            self.assertEqual(self.ops.preflight(self.config)[0], [])

    def test_low_memory_nodes_warned(self):
        # tasks of 2 CPUs x 8 GB = 16 GB, 2 tasks: a node with free CPUs needs up to 32 GB free
        self.config["slurm"].update(avoid_nodes=["n4"], cpus_per_task=2, mem_per_cpu_gb=8, tasks=2)
        sinfo = (
            "n1 208/16/0/224 40960\n"  # 40 GB free: ok
            "n2 64/160/0/224 8468\n"  # 8 GB free: too little
            "n3 224/0/0/224 1000\n"  # no free CPU: Slurm puts nothing there
            "n4 0/224/0/224 100\n"  # already avoided
            "n5 223/1/0/224 100\n"  # 1 free CPU: a 2-CPU task does not fit
        )
        with mock.patch.object(self.ops, "_sinfo", return_value=sinfo):
            self.assertEqual(self.ops.low_memory_nodes(self.config), [("n2", 160, 8)])
            _, warnings, _ = self.ops.preflight(self.config)
        self.assertTrue(
            any("1 nodes with free CPUs but too little free memory" in w and "n2 (8 GB free)" in w for w in warnings)
        )

    def test_resume_note(self):
        os.makedirs(f"{self.tmp}/out/logs/cc/b1/filter/completions")
        open(f"{self.tmp}/out/logs/cc/b1/filter/completions/00000", "w").close()
        _, _, notes = self.ops.preflight(self.config)
        self.assertTrue(any("1 filter tasks already done" in n for n in notes))


class TestManifest(OpsTestCase):
    def test_manifest(self):
        path = self.ops.write_manifest(self.config, SCRIPT_CONFIG, "filter")
        with open(path) as f:
            manifest = json.load(f)
        self.assertEqual((manifest["source"], manifest["run_name"], manifest["action"]), ("cc", "b1", "filter"))
        self.assertEqual(manifest["input"]["files"], 2)
        self.assertEqual(len(manifest["code"]["commit"]), 40)
        self.assertIn("datatrove", manifest["versions"])
        self.assertEqual(len(manifest["language_configs_sha256"]), 64)
        logs = f"{self.tmp}/out/logs/cc/b1"
        self.assertTrue(os.path.isfile(f"{logs}/manifest.json"))
        with open(f"{logs}/input_files_filter.txt") as f:
            self.assertEqual(len(f.readlines()), 2)


class TestLock(OpsTestCase):
    def test_one_batch_at_a_time(self):
        ok, _ = self.ops.acquire_lock(self.config)
        self.assertTrue(ok)
        self.assertTrue(self.ops.acquire_lock(self.config)[0])  # the same batch again (resume)
        self.ops.add_job_ids(self.config, {"filter": "11"})
        other = {**self.config, "run_name": "b2"}
        ok, message = self.ops.acquire_lock(other)
        self.assertFalse(ok)
        self.assertIn("cc/b1 is still deduplicating", message)
        errors, warnings, _ = self.ops.preflight(other)
        self.assertTrue(any("dedup lock held by batch cc/b1" in w for w in warnings))
        self.assertFalse(self.ops.release_lock(other))  # not its lock
        self.assertTrue(self.ops.acquire_lock(other, force=True)[0])
        lock = self.ops.read_lock(self.config)
        self.assertEqual((lock["run_name"], lock["taken_from"]), ("b2", "cc/b1"))
        self.assertTrue(self.ops.release_lock(other))
        self.assertIsNone(self.ops.read_lock(self.config))


class TestReport(OpsTestCase):
    def make_batch(self):
        """the files of a batch: a filter job of 2 tasks (one failed), dedup of hin_Deva, dropped pages"""
        logs, out = f"{self.tmp}/out/logs/cc/b1", f"{self.tmp}/out"
        for job, tasks, done in (("filter", 2, [0]), ("dedup/hin_Deva/minhash_4_filter", 2, [0, 1])):
            os.makedirs(f"{logs}/{job}/completions")
            os.makedirs(f"{logs}/{job}/logs")
            os.makedirs(f"{logs}/{job}/stats")
            with open(f"{logs}/{job}/executor.json", "w") as f:
                json.dump({"tasks": tasks}, f)
            for rank in done:
                open(f"{logs}/{job}/completions/{rank:05d}", "w").close()
        with open(f"{logs}/filter/logs/task_00001.log", "w") as f:
            f.write("starting\nERROR boom: out of memory\n")
        stats = [
            {"name": "📖 - READER: 🕷 Warc", "stats": {"documents": 10}},
            {
                "name": "🔻 - FILTER: per-language",
                "stats": {"total": 8, "forwarded": 3, "dropped": 5, "kept_hin_Deva": 3},
            },
        ]
        with open(f"{logs}/filter/stats/00000.json", "w") as f:
            json.dump(stats, f)
        for reason, lang, n in (("gopher_qual", "hin_Deva", 2), ("gopher_rep", "tam_Taml", 3)):
            os.makedirs(f"{out}/removed/cc/b1/{reason}/{lang}")
            with open(f"{out}/removed/cc/b1/{reason}/{lang}/00000.jsonl", "w") as f:
                f.write("{}\n" * n)
        for reason, n in (("url_dedup", 2), ("near_dedup", 1)):  # no exact duplicates
            os.makedirs(f"{out}/removed/cc/b1/{reason}/hin_Deva")
            with open(f"{out}/removed/cc/b1/{reason}/hin_Deva/00000.jsonl", "w") as f:
                f.write("{}\n" * n)
        os.makedirs(f"{out}/doc_extractor/cc/hin_Deva/b1")
        pq.write_table(pa.table({"text": ["a", "b"]}), f"{out}/doc_extractor/cc/hin_Deva/b1/00000.parquet")

    def test_report(self):
        self.make_batch()
        report, summary = self.ops.build_report(self.config, "python run.py --config x.yaml")
        self.assertIn("| filter | 1/2 | 1 unfinished (running or failed) |", report)
        self.assertIn("| dedup hin_Deva (1 jobs) | 2/2 | done |", report)
        self.assertIn("| language | kept by filters | dropped: gopher_qual | dropped: gopher_rep | same URL |", report)
        self.assertIn("ERROR boom: out of memory", report)
        self.assertIn("python run.py --config x.yaml", report)  # retry command
        self.assertIn("| hin_Deva | 3 | 2 | 0 | 2 | 0 | 1 | 0 | 2 |", report)
        self.assertIn("| tam_Taml | 0 | 0 | 3 | 0 | 0 | 0 | 0 |", report)
        self.assertEqual(summary["status"], "incomplete")
        self.assertEqual((summary["pages_read"], summary["kept_by_filters"], summary["final"]), (10, 3, 2))
        self.assertEqual(
            [summary[k] for k in ("url_dedup_removed", "exact_dedup_removed", "near_dedup_removed", "dedup_removed")],
            [2, 0, 1, 3],
        )

    def test_report_from_stats(self):
        """batches with the per-language counters: the same report from the job stats alone, without removed/"""
        self.make_batch()
        logs, out = f"{self.tmp}/out/logs/cc/b1", f"{self.tmp}/out"
        counts = {"total": 8, "forwarded": 3, "dropped": 5, "kept_hin_Deva": 3}
        counts.update({"dropped/hin_Deva/gopher_qual": 2, "dropped/tam_Taml/gopher_rep": 3})
        stats = [{"name": "📖 - READER: 🕷 Warc", "stats": {"documents": 10}}, {"name": "per-language", "stats": counts}]
        with open(f"{logs}/filter/stats/00000.json", "w") as f:
            json.dump(stats, f)
        exact = "🫂 - DEDUPS: 💥 exact-deduplication stage 3"
        minhash_4 = [  # url dedup, exact dedup, MinHash, decontamination, writer: as in the minhash_4_filter job
            {"name": "📖 - READER: 📒 Parquet", "stats": {"documents": 3}},
            {"name": exact, "stats": {"total": 3, "forwarded": 1, "dropped": 2}},
            {"name": exact, "stats": {"total": 1, "forwarded": 1}},
            {"name": "🫂 - DEDUP: 🎯 MinHash stage 4", "stats": {"total": 1, "forwarded": 1, "dropped": 0}},
            {"name": "🧼 - DECONT: 🧼 Benchmark decontamination", "stats": {"total": 1, "forwarded": 1, "cut": 1}},
            {"name": "💽 - WRITER: 📒 Parquet", "stats": {"total": 1}},
        ]
        with open(f"{logs}/dedup/hin_Deva/minhash_4_filter/stats/00000.json", "w") as f:
            json.dump(minhash_4, f)
        shutil.rmtree(f"{out}/removed")
        report, summary = self.ops.build_report(self.config, "cmd")
        # kept 3 | gopher_qual 2 | gopher_rep 0 | same URL 2 | same text 0 | near 0 | benchmark 1 | final 1
        self.assertIn("| hin_Deva | 3 | 2 | 0 | 2 | 0 | 0 | 1 | 1 |", report)
        self.assertIn("| tam_Taml | 0 | 0 | 3 |", report)
        self.assertEqual((summary["final"], summary["url_dedup_removed"], summary["decontam_pages"]), (1, 2, 1))

    def test_failed_launch_job_replaced_by_direct_submit(self):
        self.make_batch()
        launch = f"{self.tmp}/out/logs/cc/b1/launch"
        os.makedirs(f"{launch}/completions")
        with open(f"{launch}/executor.json", "w") as f:
            json.dump({"tasks": 1}, f)
        report, _ = self.ops.build_report(self.config, "cmd")
        self.assertNotIn("| launch |", report)  # the dedup jobs exist: the failed launch job no longer counts
        shutil.rmtree(f"{self.tmp}/out/logs/cc/b1/dedup")
        report, _ = self.ops.build_report(self.config, "cmd")
        self.assertIn("| launch | 0/1 | 1 unfinished (running or failed) |", report)
        self.assertIn("- not started yet (waiting in the queue, or cancelled): `launch` (1)", report)

    def test_nothing_left_after_dedup_is_zero(self):
        """a batch whose pages were all duplicates: final 0, not unknown"""
        self.make_batch()
        shutil.rmtree(f"{self.tmp}/out/doc_extractor/cc/hin_Deva/b1")
        report, summary = self.ops.build_report(self.config, "cmd")
        self.assertIn("| hin_Deva | 3 | 2 | 0 | 2 | 0 | 1 | 0 | 0 |", report)
        self.assertEqual(summary["final"], 0)

    def test_history_keeps_one_line_per_batch(self):
        self.make_batch()
        for _ in range(2):
            self.ops.write_report(self.config, "cmd")
        self.config["run_name"] = "b2"
        self.ops.write_report(self.config, "cmd")
        with open(f"{self.tmp}/out/history.jsonl") as f:
            history = [json.loads(line) for line in f]
        self.assertEqual([entry["run_name"] for entry in history], ["b1", "b2"])
        self.assertTrue(os.path.isfile(f"{self.tmp}/out/logs/cc/b1/report.md"))

    def test_gzip_removed_pages_counted(self):
        """removed_compression: gzip writes .jsonl.gz: the report counts their lines too"""
        self.make_batch()
        folder = f"{self.tmp}/out/removed/cc/b1/gopher_qual/hin_Deva"
        os.remove(f"{folder}/00000.jsonl")
        with gzip.open(f"{folder}/00000.jsonl.gz", "wt") as f:
            f.write("{}\n" * 2)
        report, _ = self.ops.build_report(self.config, "cmd")
        self.assertIn("| hin_Deva | 3 | 2 | 0 | 2 | 0 | 1 | 0 | 2 |", report)

    def complete_batch(self):
        """make_batch with every task done, its lock released, and the work folders of the batch present"""
        self.make_batch()
        open(f"{self.tmp}/out/logs/cc/b1/filter/completions/00001", "w").close()
        out = f"{self.tmp}/out"
        for folder in ("filtered/cc/b1/hin_Deva", "minhash/cc/b1/hin_Deva/minhash", "minhash_index/hin_Deva"):
            os.makedirs(f"{out}/{folder}")
            with open(f"{out}/{folder}/00000.bin", "wb") as f:
                f.write(b"x" * 10)

    def test_clean_finished_batch(self):
        self.complete_batch()
        out = f"{self.tmp}/out"
        cleaned, messages = self.ops.clean_batch(self.config, "cmd", dry_run=True)
        self.assertTrue(cleaned)
        self.assertTrue(os.path.isdir(f"{out}/filtered/cc/b1"))  # dry run: nothing deleted
        self.assertTrue(any("would delete" in m for m in messages))
        cleaned, _ = self.ops.clean_batch(self.config, "cmd")
        self.assertTrue(cleaned)
        self.assertFalse(os.path.exists(f"{out}/filtered/cc/b1"))
        self.assertFalse(os.path.exists(f"{out}/minhash/cc/b1"))
        # kept: output, dropped pages, logs, the index of the earlier batches
        for kept in ("doc_extractor/cc/hin_Deva/b1", "removed/cc/b1", "logs/cc/b1", "minhash_index/hin_Deva"):
            self.assertTrue(os.path.isdir(f"{out}/{kept}"), kept)

    def test_clean_refused_for_unfinished_batch(self):
        self.make_batch()  # one filter task failed
        os.makedirs(f"{self.tmp}/out/filtered/cc/b1/hin_Deva")
        cleaned, messages = self.ops.clean_batch(self.config, "cmd")
        self.assertFalse(cleaned)
        self.assertIn("incomplete", messages[0])
        self.assertTrue(os.path.isdir(f"{self.tmp}/out/filtered/cc/b1/hin_Deva"))

    def test_clean_refused_while_batch_holds_lock(self):
        self.complete_batch()
        self.ops.acquire_lock(self.config)
        cleaned, messages = self.ops.clean_batch(self.config, "cmd")
        self.assertFalse(cleaned)
        self.assertIn("lock", messages[0])
        self.assertTrue(os.path.isdir(f"{self.tmp}/out/filtered/cc/b1"))

    def test_report_before_submit(self):
        report, summary = self.ops.build_report(self.config, "cmd")
        self.assertIn("| filter | – | not submitted |", report)
        self.assertEqual(summary["status"], "incomplete")


if __name__ == "__main__":
    unittest.main()
