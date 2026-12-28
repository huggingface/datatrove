import gzip
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
SCRIPT = os.path.join(ROOT, "scripts/nl_filter/download_warc.py")
CRAWL = "CC-MAIN-2099-01"


def load_script():
    spec = importlib.util.spec_from_file_location("download_warc", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestDownloadWarc(unittest.TestCase):
    """A fake Common Crawl on disk (file:// URLs): warc.paths.gz and 6 small WARC files."""

    def setUp(self):
        self.script = load_script()
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        self.server = f"{self.tmp}/server"
        self.paths = [f"crawl-data/{CRAWL}/segments/s{i}/warc/f{i}.warc.gz" for i in range(6)]
        for path in self.paths:
            os.makedirs(os.path.dirname(f"{self.server}/{path}"), exist_ok=True)
            with open(f"{self.server}/{path}", "wb") as f:
                f.write(path.encode())
        with gzip.open(f"{self.server}/crawl-data/{CRAWL}/warc.paths.gz", "wt") as f:
            f.write("\n".join(self.paths) + "\n")
        self.base = f"file://{self.server}"
        self.out = f"{self.tmp}/raw/cc"

    def run_script(self, *args):
        return subprocess.run(
            [sys.executable, SCRIPT, "--base-url", self.base, "--out", self.out, *args],
            capture_output=True,
            text=True,
        )

    def test_crawl_paths_and_choose(self):
        paths = self.script.crawl_paths(CRAWL, self.base)
        self.assertEqual(paths, self.paths)
        self.assertEqual(self.script.choose(paths, 2, spread=False), paths[:2])
        self.assertEqual(self.script.choose(paths, 3, spread=True), [paths[0], paths[2], paths[4]])
        self.assertEqual(self.script.choose(paths, None, spread=True), paths)

    def test_download_skips_files_already_there(self):
        result = self.run_script("--crawl", CRAWL, "--num", "3")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(sorted(os.listdir(self.out)), ["f0.warc.gz", "f1.warc.gz", "f2.warc.gz", "warc_paths.txt"])
        with open(f"{self.out}/f1.warc.gz", "rb") as f:
            self.assertEqual(f.read(), self.paths[1].encode())
        result = self.run_script("--crawl", CRAWL, "--num", "4")
        self.assertEqual(result.stdout.count("skipped"), 3)
        self.assertEqual(result.stdout.count(": done"), 1)

    def test_failed_file_leaves_no_partial_file(self):
        os.remove(f"{self.server}/{self.paths[1]}")
        self.script.time.sleep = lambda _: None  # no waiting between the retries
        os.makedirs(self.out)
        _, status = self.script.download(self.paths[1], self.out, self.base)
        self.assertTrue(status.startswith("failed"))
        self.assertEqual(os.listdir(self.out), [])  # no f1.warc.gz.part left

    def test_dry_run_downloads_nothing(self):
        result = self.run_script("--crawl", CRAWL, "--num", "2", "--dry-run")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("2 of 6 WARC files", result.stdout)
        self.assertEqual(os.listdir(self.out), [])

    def test_paths_file(self):
        with open(f"{self.tmp}/list.txt", "w") as f:
            f.write(self.paths[5] + "\n")
        result = self.run_script("--paths-file", f"{self.tmp}/list.txt")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(os.path.isfile(f"{self.out}/f5.warc.gz"))
