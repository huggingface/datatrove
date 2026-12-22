import importlib.util
import os
import tempfile
import unittest


SCRIPT = os.path.join(os.path.dirname(__file__), "..", "..", "scripts", "nl_filter", "download_benchmarks.py")


def load_script():
    spec = importlib.util.spec_from_file_location("download_benchmarks", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestDownloadBenchmarks(unittest.TestCase):
    def setUp(self):
        self.mod = load_script()

    def test_eval_only_keeps_eval_splits(self):
        files = ["hi/test-0.parquet", "hi/validation-0.parquet", "hi/train-0.parquet", "dev_train.json", "README.md"]
        entry = {"files": ["*.parquet", "*.json", "README.md"], "eval_only": True}
        self.assertEqual(
            self.mod.select_files(files, entry), ["README.md", "hi/test-0.parquet", "hi/validation-0.parquet"]
        )

    def test_without_eval_only_patterns_decide(self):
        # IN22: the whole set is a test set, its split is called train
        files = ["data/train-0.parquet", "README.md", "other.txt"]
        entry = {"files": ["data/*", "README.md"]}
        self.assertEqual(self.mod.select_files(files, entry), ["README.md", "data/train-0.parquet"])

    def test_lang_placeholder(self):
        files = ["dev/hin_Deva.jsonl", "dev/fra_Latn.jsonl", "devtest/hin_Deva.jsonl", "devtest/tam_Taml.jsonl"]
        entry = {"files": ["dev/{lang}.*", "devtest/{lang}.*"], "languages": ["hin_Deva", "tam_Taml"]}
        self.assertEqual(
            self.mod.select_files(files, entry),
            ["dev/hin_Deva.jsonl", "devtest/hin_Deva.jsonl", "devtest/tam_Taml.jsonl"],
        )

    def test_shipped_list_is_valid(self):
        benchmarks = self.mod.load_list(self.mod.DEFAULT_LIST)
        self.assertGreaterEqual(len(benchmarks), 26)
        self.assertTrue({b["group"] for b in benchmarks} <= {"benchmarks_indic", "benchmarks_extra"})
        self.assertIn("MILU", {b["name"] for b in benchmarks})

    def test_duplicate_names_refused(self):
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
            f.write("benchmarks:\n" + "  - {name: A, repo: x/a, group: benchmarks_extra, files: ['*']}\n" * 2)
        self.addCleanup(os.remove, f.name)
        with self.assertRaises(SystemExit):
            self.mod.load_list(f.name)


if __name__ == "__main__":
    unittest.main()
