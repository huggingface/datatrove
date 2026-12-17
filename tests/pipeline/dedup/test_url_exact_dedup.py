import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

from datatrove.data import Document
from datatrove.pipeline.dedup import (
    ExactDedupBuildIndex,
    ExactDedupConfig,
    ExactDedupFilter,
    ExactDedupSignature,
    ExactFindDedups,
    document_text,
    document_url,
    normalize_url,
    text_length_priority,
)
from datatrove.pipeline.run_command import RunCommand


URL = ExactDedupConfig(content_getter=document_url, document_priority=text_length_priority, only_dedup_in_index=False)
TEXT = ExactDedupConfig(content_getter=document_text, only_dedup_in_index=False)


def page(i: int, text: str, url: str | None = None) -> Document:
    return Document(text=text, id=str(i), metadata={"url": url} if url else {})


class TestUrlHelpers(unittest.TestCase):
    def test_normalize_url(self):
        self.assertEqual(normalize_url("HTTPS://WWW.Ex.com:443/a/b/#top"), "https://www.ex.com/a/b")
        self.assertEqual(normalize_url("http://ex.com/"), normalize_url("http://EX.com"))
        self.assertEqual(normalize_url("http://ex.com:8080/a?q=1"), "http://ex.com:8080/a?q=1")
        self.assertNotEqual(normalize_url("http://ex.com/a?q=1"), normalize_url("http://ex.com/a?q=2"))
        self.assertEqual(normalize_url("http://ex.com:abc/x"), "http://ex.com:abc/x")  # bad port: kept as it is
        self.assertEqual(normalize_url(""), "")

    def test_pages_without_url_are_not_duplicates(self):
        self.assertNotEqual(document_url(page(1, "a")), document_url(page(2, "a")))

    def test_longest_page_has_priority(self):
        self.assertGreater(text_length_priority(page(1, "x" * 1000)), text_length_priority(page(2, "x")))
        self.assertEqual(text_length_priority(page(1, "x" * 10_000_000)), 65535)


class TestUrlAndExactDedup(unittest.TestCase):
    """The dedup chain of scripts/nl_filter/filter_nl_multilingual.py, run in-process on two batches."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)

    def dedup(self, batch: str, ranks: list[list[Document]]) -> tuple[list[str], dict[str, list[str]]]:
        """url dedup, then exact text dedup, with indexes. Returns (kept ids, dropped ids by kind)."""
        work, dropped = f"{self.tmp}/{batch}", {}

        def drop(kind: str, config: ExactDedupConfig, docs, rank: int):
            removed = ExactDedupFilter(f"{work}/{kind}/dups", config=config)
            kept = list(removed.run(iter(docs), rank, len(ranks)))
            dropped.setdefault(kind, []).extend(d.id for d in docs if d not in kept)
            return kept

        streams = [list(docs) for docs in ranks]
        for kind, config in (("url", URL), ("exact", TEXT)):
            for rank, docs in enumerate(streams):
                ExactDedupSignature(f"{work}/{kind}/sigs", config=config).run(iter(docs), rank, len(ranks))
            ExactFindDedups(
                f"{work}/{kind}/sigs",
                f"{work}/{kind}/dups",
                config=config,
                index_folder=f"{self.tmp}/{kind}_index",
                skip_index_name=batch,
            ).run(None, 0, 1)
            streams = [drop(kind, config, docs, rank) for rank, docs in enumerate(streams)]
        for kind, config in (("url", URL), ("exact", TEXT)):
            ExactDedupBuildIndex(f"{work}/{kind}/sigs", f"{self.tmp}/{kind}_index", batch, config=config).run()
        return sorted(d.id for docs in streams for d in docs), dropped

    def test_two_batches(self):
        kept, dropped = self.dedup(
            "b1",
            [
                [
                    page(1, "short", "http://a.com/x"),
                    page(2, "the same text"),
                    page(3, "unique one", "http://b.com"),
                ],
                [
                    page(4, "a much longer version of the page", "http://A.com/x/"),  # same URL as 1, longer
                    page(5, "the same text"),  # same text as 2
                ],
                [],  # a task with no pages (empty signature file)
            ],
        )
        self.assertEqual(kept, ["2", "3", "4"])
        self.assertEqual((dropped["url"], dropped["exact"]), (["1"], ["5"]))
        # second batch: matched against the first one too (and the first batch's index is not its own)
        kept, dropped = self.dedup(
            "b2",
            [
                [
                    page(6, "new text", "http://b.com/"),  # URL seen in b1
                    page(7, "unique one"),  # text seen in b1
                    page(8, "brand new"),
                    page(9, "brand new"),  # duplicate inside b2
                ]
            ],
        )
        self.assertEqual(kept, ["8"])
        self.assertEqual((dropped["url"], sorted(dropped["exact"])), (["6"], ["7", "9"]))

    def test_rerun_does_not_match_own_index(self):
        docs = [[page(1, "a", "http://a.com"), page(2, "b", "http://b.com")]]
        self.dedup("b1", docs)
        shutil.rmtree(f"{self.tmp}/b1")
        kept, _ = self.dedup("b1", docs)  # resume after the index was already built
        self.assertEqual(kept, ["1", "2"])


class TestRunCommand(unittest.TestCase):
    def test_runs_and_fails(self):
        list(RunCommand([sys.executable, "-c", "print('hi')"]).run())
        with self.assertRaises(RuntimeError):
            list(RunCommand([sys.executable, "-c", "raise SystemExit(3)"]).run())

    def test_without_slurm_task_variables(self):
        """a pipeline started from a Slurm task must submit its own jobs, not act as a task of this one"""
        code = "import os, sys; sys.exit(int('SLURM_ARRAY_TASK_ID' in os.environ or 'RUN_OFFSET' in os.environ))"
        with mock.patch.dict(os.environ, {"SLURM_ARRAY_TASK_ID": "0", "RUN_OFFSET": "0"}):
            list(RunCommand([sys.executable, "-c", code]).run())
            with self.assertRaises(RuntimeError):
                list(RunCommand([sys.executable, "-c", code], clean_slurm_env=False).run())

    def test_keeps_slurm_conf(self):
        """configless Slurm: sbatch on a compute node needs SLURM_CONF (the node's cached config)"""
        code = "import os, sys; sys.exit(int(os.environ.get('SLURM_CONF') != '/run/slurm/conf/slurm.conf'))"
        with mock.patch.dict(os.environ, {"SLURM_CONF": "/run/slurm/conf/slurm.conf", "SLURM_ARRAY_TASK_ID": "0"}):
            list(RunCommand([sys.executable, "-c", code]).run())

    def test_passes_documents_through(self):
        docs = [page(1, "a")]
        self.assertEqual(list(RunCommand([sys.executable, "-c", "0"]).run(iter(docs))), docs)


if __name__ == "__main__":
    unittest.main()
