"""MinHash dedup across batches, set up as in scripts/nl_filter/filter_nl_multilingual.py (dedup.incremental): every
batch is matched against the signatures of the earlier batches (index_folder), also inside itself
(only_dedup_in_index=False), and then added to the index (create_index_name)."""

import os
import shutil
import tempfile
import unittest

from datatrove.data import Document
from datatrove.pipeline.dedup.minhash import (
    MinhashConfig,
    MinhashDedupBuckets,
    MinhashDedupCluster,
    MinhashDedupFilter,
    MinhashDedupSignature,
)
from datatrove.utils.hashing import HashConfig

from ...utils import require_nltk, require_xxhash
from .test_minhash import lorem_ipsum


# the settings of the EKA pipeline (FineWeb-2)
CONFIG = MinhashConfig(
    hash_config=HashConfig(hash_fc="xxhash", precision=64), num_buckets=14, hashes_per_bucket=8, n_grams=5
)


def page(name: str, start: int) -> Document:
    """400 characters of lorem ipsum from start: pages that start a few characters apart are near-duplicates"""
    return Document(text=lorem_ipsum[start : start + 400], id=name)


@require_nltk
@require_xxhash
class TestMinhashBatches(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        self.index = f"{self.tmp}/minhash_index/hin_Deva"

    def dedup(self, batch: str, pages: list[Document]) -> list[str]:
        """signatures, buckets (with the index), clusters and filter of one batch: the ids of the pages kept"""
        work = f"{self.tmp}/{batch}"
        MinhashDedupSignature(output_folder=f"{work}/signatures", config=CONFIG)(pages)
        buckets = MinhashDedupBuckets(
            input_folder=f"{work}/signatures",
            output_folder=f"{work}/buckets",
            config=CONFIG,
            index_folder=self.index,
            only_dedup_in_index=False,
            create_index_name=batch,
        )
        for bucket in range(CONFIG.num_buckets):
            buckets(None, rank=bucket, world_size=CONFIG.num_buckets)
        MinhashDedupCluster(f"{work}/buckets", f"{work}/clusters", config=CONFIG)(None)
        return sorted(doc.id for doc in MinhashDedupFilter(f"{work}/clusters")(pages))

    def test_second_batch_matched_against_first(self):
        os.makedirs(self.index)
        # batch 1: a near-duplicate pair inside the batch, and a unique page
        kept = self.dedup("b1", [page("a", 0), page("a_copy", 10), page("b", 1600)])
        self.assertEqual(len(kept), 2)
        self.assertIn("b", kept)
        self.assertEqual(len({"a", "a_copy"} & set(kept)), 1)  # one page of the pair is kept

        # batch 2: a near-copy of a batch-1 page, a near-duplicate pair of its own, and a new page
        kept = self.dedup("b2", [page("b_again", 1610), page("c", 800), page("c_copy", 820), page("d", 2000)])
        self.assertNotIn("b_again", kept)  # removed: batch 1 has it
        self.assertIn("d", kept)  # new
        self.assertEqual(len({"c", "c_copy"} & set(kept)), 1)  # duplicates inside batch 2: one kept
        self.assertEqual(len(kept), 2)

    def test_index_grows_with_every_batch(self):
        os.makedirs(self.index)
        self.dedup("b1", [page("a", 0)])
        self.dedup("b2", [page("b", 1600)])
        # batch 3 holds near-copies of both earlier batches: both removed, the new page kept
        self.assertEqual(self.dedup("b3", [page("a2", 10), page("b2", 1610), page("new", 2000)]), ["new"])
