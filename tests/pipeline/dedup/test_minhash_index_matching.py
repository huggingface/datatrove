import struct
from pathlib import Path

import pytest

from datatrove.data import Document
from datatrove.pipeline.dedup.minhash import (
    MinhashConfig,
    MinhashDedupBuckets,
    MinhashDedupCluster,
    MinhashDedupFilter,
)
from datatrove.utils.hashing import HashConfig


@pytest.mark.parametrize(
    ("only_dedup_in_index", "ignore_index_matches", "expected_ids"),
    [
        pytest.param(True, False, [["new-a"], ["new-b"]], id="only-index-matches"),
        pytest.param(False, True, [["historical-a", "new-a"], []], id="only-incoming-duplicates"),
        pytest.param(False, False, [["new-a"], []], id="index-and-incoming-duplicates"),
    ],
)
def test_historical_and_incoming_band_matches(
    tmp_path: Path, only_dedup_in_index: bool, ignore_index_matches: bool, expected_ids: list[list[str]]
) -> None:
    """Run the same two cross-rank duplicate groups through buckets, clustering and filtering."""
    signatures = tmp_path / "signatures"
    index = tmp_path / "index"
    for folder in (signatures, index):
        (folder / "bucket_000").mkdir(parents=True)

    rank_docs = [
        [Document(text="historical copy", id="historical-a"), Document(text="new copy", id="new-a")],
        [Document(text="historical copy", id="historical-b"), Document(text="new copy", id="new-b")],
    ]
    # Each rank has a document in both bands, but only the first band is in the index.
    for rank in range(len(rank_docs)):
        (signatures / f"bucket_000/{rank:05d}.minhash.sig").write_bytes(struct.pack("<QIQI", 10, 0, 20, 1))
    (index / "bucket_000/historical.minhash.index").write_bytes(struct.pack("<Q", 10))

    pairs = tmp_path / "pairs"
    clusters = tmp_path / "clusters"
    config = MinhashConfig(num_buckets=1, hashes_per_bucket=1, hash_config=HashConfig(precision=64, hash_fc="sha1"))
    MinhashDedupBuckets(
        str(signatures), str(pairs), index_folder=str(index), config=config, only_dedup_in_index=only_dedup_in_index
    ).run()
    MinhashDedupCluster(str(pairs), str(clusters), config=config, ignore_index_matches=ignore_index_matches).run()

    dedup_filter = MinhashDedupFilter(str(clusters))
    kept_ids = [
        [doc.id for doc in dedup_filter.run(docs, rank=rank, world_size=len(rank_docs))]
        for rank, docs in enumerate(rank_docs)
    ]
    assert kept_ids == expected_ids
