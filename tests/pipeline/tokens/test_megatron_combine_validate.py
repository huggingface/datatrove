"""Tests for the Megatron shard combiner (megatron_combine), validator (megatron_validate) and the one-YAML pipeline
(megatron_config stages)."""

import json
import os
import shutil
import struct
import tempfile
import unittest

import numpy as np

from datatrove.pipeline.tokens.megatron_combine import (
    MegatronShardMerger,
    MergeTask,
    SourceShard,
    bin_pattern_from_pattern,
    combine_results,
    config_from_idxbin,
    iter_config_leaves,
    merge_indexed_shards,
    plan_combine,
    run_merge_task,
    safe_name,
)
from datatrove.pipeline.tokens.megatron_tokenizer import MegatronTokenizedFile
from datatrove.pipeline.tokens.megatron_validate import (
    IndexedShard,
    MegatronShardValidator,
    discover_shard_prefixes,
    merge_validation_reports,
    should_decode,
    validate_document,
)

from ...utils import require_pyarrow, require_sentencepiece, require_yaml


def write_shard(prefix: str, docs: list[list[int]], token_size: int = 4) -> None:
    """Write a Megatron shard with datatrove's own writer."""
    folder, name = os.path.split(prefix)
    os.makedirs(folder, exist_ok=True)
    f = MegatronTokenizedFile(folder, name, token_size=token_size)
    for doc in docs:
        f.write(doc)
    f.close()


def reference_merge(prefixes: list[str], output_prefix: str, multimodal: bool = False) -> None:
    """Megatron-Core's IndexedDatasetBuilder.add_index + finalize, written out plainly (the behaviour to match)."""
    sizes = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 8, 7: 4, 8: 2}
    lengths, doc_indices, modes, code = [], [0], [], None
    with open(output_prefix + ".bin", "wb") as out:
        for prefix in prefixes:
            raw = open(prefix + ".idx", "rb").read()
            code = raw[17]
            n_seq, n_doc = struct.unpack("<QQ", raw[18:34])
            seq = np.frombuffer(raw, np.int32, n_seq, 34)
            docs = np.frombuffer(raw, np.int64, n_doc, 34 + 12 * n_seq)
            offset = len(lengths)
            lengths.extend(seq.tolist())
            doc_indices.extend((offset + docs)[1:].tolist())
            if multimodal:
                modes.extend(np.frombuffer(raw, np.int8, n_seq, 34 + 12 * n_seq + 8 * n_doc).tolist())
            out.write(open(prefix + ".bin", "rb").read())
    pointers, ptr = [], 0
    for n in lengths:
        pointers.append(ptr)
        ptr += n * sizes[code]
    with open(output_prefix + ".idx", "wb") as out:
        out.write(b"MMIDIDX\x00\x00" + struct.pack("<Q", 1) + struct.pack("<B", code))
        out.write(struct.pack("<Q", len(lengths)) + struct.pack("<Q", len(doc_indices)))
        out.write(np.array(lengths, np.int32).tobytes() + np.array(pointers, np.int64).tobytes())
        out.write(np.array(doc_indices, np.int64).tobytes())
        if multimodal:
            out.write(np.array(modes, np.int8).tobytes())


def read_docs(prefix: str) -> list[list[int]]:
    shard = IndexedShard(prefix)
    return [shard[i].tolist() for i in range(len(shard))]


class _Tmp(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)

    def p(self, *parts: str) -> str:
        return os.path.join(self.tmp, *parts)


class TestCombineConfig(_Tmp):
    def test_safe_name(self):
        self.assertEqual(safe_name("all topics"), "all_topics")
        self.assertEqual(safe_name("..a/b c.."), "a_b_c")
        self.assertEqual(safe_name("///"), "dataset")

    def test_leaves(self):
        config = {
            "data": {
                "sources": [
                    {"name": "web", "topics": [{"name": "hplt", "quality": [{"name": "low", "paths": ["a/*"]}]}]},
                    {"name": "code", "paths": ["b/*"]},
                    {"name": "math", "children": [{"name": "x y", "paths": ["c/*"]}]},
                ]
            }
        }
        self.assertEqual(
            list(iter_config_leaves(config)),
            [(("web", "hplt", "low"), ["a/*"]), (("code",), ["b/*"]), (("math", "x_y"), ["c/*"])],
        )

    def test_bad_configs(self):
        for config in (
            {"data": {"sources": {"name": "x"}}},
            {"data": {"sources": [{"name": "x", "paths": "a/*"}]}},
            {"data": {"sources": [{"name": "x", "quality": {"name": "y"}}]}},
            {"data": {"sources": [{"paths": ["a/*"]}]}},
        ):
            with self.subTest(config=config), self.assertRaises(ValueError):
                list(iter_config_leaves(config))

    def test_bin_pattern(self):
        os.makedirs(self.p("d"))
        write_shard(self.p("d", "s"), [[1, 5, 2]])
        self.assertEqual(bin_pattern_from_pattern(self.p("d")), self.p("d", "*.bin"))
        self.assertEqual(bin_pattern_from_pattern("x/*"), "x/*.bin")
        self.assertEqual(bin_pattern_from_pattern("x/a.idx"), "x/a.bin")
        self.assertEqual(bin_pattern_from_pattern(self.p("d", "s")), self.p("d", "s.bin"))

    def test_config_from_idxbin(self):
        write_shard(self.p("topic", "high", "00000_0000"), [[1, 5, 2]])
        write_shard(self.p("topic", "low", "00000_0000"), [[1, 6, 2]])
        os.makedirs(self.p("topic", "manifests"))
        config = config_from_idxbin(self.p("topic"))
        self.assertEqual(
            list(iter_config_leaves(config)),
            [
                (("topic", "high"), [self.p("topic", "high") + "/*"]),
                (("topic", "low"), [self.p("topic", "low") + "/*"]),
            ],
        )
        self.assertEqual(next(iter(iter_config_leaves(config_from_idxbin(self.p("topic"), "yt"))))[0], ("yt", "high"))


class TestMerge(_Tmp):
    def make_inputs(self, token_size: int = 4) -> list[str]:
        rng = np.random.default_rng(0)
        prefixes = []
        for s in range(4):
            docs = [[1, *rng.integers(3, 60000, rng.integers(1, 30)).tolist(), 2] for _ in range(5 + s)]
            prefixes.append(self.p("in", f"s{s}"))
            write_shard(prefixes[-1], docs, token_size)
        return prefixes

    def test_byte_identical_to_megatron_builder(self):
        for token_size in (2, 4):
            with self.subTest(token_size=token_size):
                shutil.rmtree(self.p("in"), ignore_errors=True)
                prefixes = self.make_inputs(token_size)
                merge_indexed_shards(prefixes, self.p("out", f"merged{token_size}"))
                reference_merge(prefixes, self.p(f"ref{token_size}"))
                for ext in (".bin", ".idx"):
                    with (
                        open(self.p("out", f"merged{token_size}") + ext, "rb") as a,
                        open(self.p(f"ref{token_size}") + ext, "rb") as b,
                    ):
                        self.assertEqual(a.read(), b.read())
                expected = [d for p in prefixes for d in read_docs(p)]
                self.assertEqual(read_docs(self.p("out", f"merged{token_size}")), expected)

    def test_multimodal(self):
        prefixes = self.make_inputs()
        for i, prefix in enumerate(prefixes):  # append per-sequence modes
            n = len(IndexedShard(prefix))
            with open(prefix + ".idx", "ab") as f:
                f.write(np.full(n, i, np.int8).tobytes())
        merge_indexed_shards(prefixes, self.p("mm"), multimodal=True)
        reference_merge(prefixes, self.p("ref"), multimodal=True)
        with open(self.p("mm.idx"), "rb") as a, open(self.p("ref.idx"), "rb") as b:
            self.assertEqual(a.read(), b.read())

    def test_mixed_dtypes_fail(self):
        write_shard(self.p("a"), [[1, 5, 2]], token_size=2)
        write_shard(self.p("b"), [[1, 5, 2]], token_size=4)
        with self.assertRaisesRegex(ValueError, "dtypes"):
            merge_indexed_shards([self.p("a"), self.p("b")], self.p("out"))
        with self.assertRaises(ValueError):
            merge_indexed_shards([], self.p("out"))

    def test_bad_idx_fails(self):
        write_shard(self.p("a"), [[1, 5, 2]])
        write_shard(self.p("b"), [[1, 6, 2]])
        with open(self.p("b.idx"), "r+b") as f:
            f.write(b"BROKEN")
        with self.assertRaisesRegex(ValueError, "header"):
            merge_indexed_shards([self.p("a"), self.p("b")], self.p("out"))


class TestPlanAndMerger(_Tmp):
    def setUp(self):
        super().setUp()
        for bucket in ("high", "low"):
            for i in range(3):
                write_shard(self.p("idx", bucket, f"0000{i}_0000"), [[1, 5 + i, 6, 2]] * (i + 1))
                with open(self.p("idx", bucket, f"0000{i}_0000.uuids.txt"), "w") as f:
                    f.write("".join(f"{bucket}-{i}-{k}\n" for k in range(i + 1)))
        open(self.p("idx", "high", "orphan.bin"), "wb").close()  # no .idx: skipped
        self.config = {
            "data": {
                "sources": [
                    {
                        "name": "yt",
                        "quality": [
                            {"name": "high", "paths": [self.p("idx", "high") + "/*", self.p("idx", "high") + "/**/*"]},
                            {"name": "low", "paths": [self.p("idx", "low") + "/*"]},
                        ],
                    }
                ]
            }
        }

    def test_plan_one_shard_per_category(self):
        tasks = plan_combine(self.config, self.p("out"))
        self.assertEqual([t.category for t in tasks], [("yt", "high"), ("yt", "low")])
        self.assertEqual([len(t.source_prefixes) for t in tasks], [3, 3])  # de-duplicated, orphan skipped
        self.assertEqual(tasks[0].output_prefix, self.p("out", "yt", "high", "merged_yt_high_000000"))
        self.assertEqual(
            [s.prefix for s in tasks[0].source_prefixes], sorted(s.prefix for s in tasks[0].source_prefixes)
        )

    def test_plan_by_size(self):
        sizes = [os.path.getsize(self.p("idx", "low", f"0000{i}_0000.bin")) for i in range(3)]  # 16, 32, 48
        tasks = [
            t
            for t in plan_combine(self.config, self.p("out"), target_size=sizes[0] + sizes[1])
            if t.category[-1] == "low"
        ]
        self.assertEqual([len(t.source_prefixes) for t in tasks], [2, 1])
        self.assertEqual(tasks[1].output_prefix.rsplit("_", 1)[1], "000001")
        tiny = [t for t in plan_combine(self.config, self.p("out"), target_size=1) if t.category[-1] == "low"]
        self.assertEqual(len(tiny), 3)  # a shard larger than the limit still gets its own group

    def test_merger_end_to_end(self):
        from datatrove.executor import LocalPipelineExecutor

        step = MegatronShardMerger(self.config, self.p("out"))
        LocalPipelineExecutor([step], tasks=len(step.tasks), workers=1, logging_dir=self.p("logs")).run()
        for bucket in ("high", "low"):
            prefix = self.p("out", "yt", bucket, f"merged_yt_{bucket}_000000")
            expected = [d for i in range(3) for d in read_docs(self.p("idx", bucket, f"0000{i}_0000"))]
            self.assertEqual(read_docs(prefix), expected)
            with open(prefix + ".uuids.jsonl") as f:
                records = [json.loads(line) for line in f]
            self.assertEqual(
                [r["uuid"] for r in records], [f"{bucket}-{i}-{k}" for i in range(3) for k in range(i + 1)]
            )
            self.assertEqual([r["doc_index"] for r in records], list(range(6)))
            with open(prefix + ".manifest.json") as f:
                self.assertEqual(json.load(f)["result"]["status"], "ok")
        totals = combine_results(self.p("out"))
        self.assertEqual((totals["tasks"], totals["statuses"], totals["errors"]), (2, {"ok": 2}, []))
        with open(self.p("out", "combine_plan.json")) as f:
            self.assertEqual(json.load(f)["task_count"], 2)

    def test_single_source_copy_skip_overwrite_dry_run(self):
        config = {"data": {"sources": [{"name": "one", "paths": [self.p("idx", "low", "00002_0000")]}]}}
        task = plan_combine(config, self.p("out"))[0]
        self.assertEqual(run_merge_task(task, dry_run=True)["status"], "dry_run")
        self.assertFalse(os.path.exists(task.output_prefix + ".bin"))
        self.assertEqual(run_merge_task(task)["status"], "copied_single_source")
        with open(task.output_prefix + ".bin", "rb") as a, open(self.p("idx", "low", "00002_0000.bin"), "rb") as b:
            self.assertEqual(a.read(), b.read())
        self.assertEqual(run_merge_task(task)["status"], "skipped_existing")
        self.assertEqual(run_merge_task(task, overwrite=True)["status"], "copied_single_source")

    def test_failed_task_reported(self):
        config = {"data": {"sources": [{"name": "x", "paths": [self.p("idx", "low") + "/*"]}]}}
        task = plan_combine(config, self.p("out"))[0]
        with open(task.source_prefixes[1].idx_path, "r+b") as f:
            f.write(b"BROKEN")
        result = run_merge_task(task)
        self.assertEqual(result["status"], "error")
        step = MegatronShardMerger(config, self.p("out2"))
        with self.assertRaises(RuntimeError):
            step.run(None, 0, 1)

    @require_yaml
    def test_cli(self):
        import yaml

        from datatrove.pipeline.tokens.megatron_combine import main

        path = self.p("c.yaml")
        with open(path, "w") as f:
            yaml.safe_dump(self.config, f)
        self.assertEqual(main(["--data-config", path, "--output-root", self.p("dry"), "--dry-run"]), 0)
        self.assertFalse(any(f.endswith(".bin") for _, _, files in os.walk(self.p("dry")) for f in files))
        self.assertEqual(main(["--data-config", path, "--output-root", self.p("out"), "--workers", "1"]), 0)
        self.assertTrue(os.path.exists(self.p("out", "yt", "low", "merged_yt_low_000000.bin")))
        self.assertEqual(main(["--data-config", path, "--output-root", self.p("out"), "--overwrite"]), 0)
        with open(path, "w") as f:
            f.write("- not a mapping")
        self.assertEqual(main(["--data-config", path, "--output-root", self.p("x")]), 2)


class TestValidateDocument(unittest.TestCase):
    def test_reasons(self):
        ok = np.array([1, 5, 2])
        self.assertEqual(validate_document(ok, 10, 1, 2), [])
        self.assertEqual(validate_document(None, 10, 1, 2), ["sample is None"])
        self.assertIn("<= 2", validate_document(np.array([1, 2]), 10, 1, 2)[0])
        self.assertEqual(validate_document(np.array([5, 5, 2]), 10, 1, 2), ["first token is not BOS id 1"])
        self.assertEqual(validate_document(np.array([1, 5, 5]), 10, 1, 2), ["last token is not EOS id 2"])
        self.assertEqual(
            validate_document(np.array([1, 50, 2]), 10, 1, 2), ["token at position 1=50 is out of vocab range [0, 10)"]
        )
        self.assertEqual(validate_document(np.array([1, -3, 2]), 10, 1, 2), ["token at position 1 is negative: -3"])
        self.assertEqual(validate_document(np.array([5, 5, 5]), 10, None, None), [])
        self.assertEqual(
            validate_document(np.array([], np.int32), 10, 1, 2)[1:],
            ["first token is not BOS id 1", "last token is not EOS id 2"],
        )

    def test_decode_checks(self):
        ids = np.array([1, 5, 2])
        self.assertEqual(validate_document(ids, 10, 1, 2, lambda x: "text", True), [])
        self.assertEqual(
            validate_document(ids, 10, 1, 2, lambda x: "  ", True), ["decode returned empty or whitespace-only text"]
        )
        self.assertEqual(validate_document(ids, 10, 1, 2, lambda x: "  ", False), [])

        def boom(_):
            raise RuntimeError("bad")

        self.assertEqual(validate_document(ids, 10, 1, 2, boom, True), ["decode raised RuntimeError: bad"])

    def test_should_decode(self):
        self.assertFalse(should_decode(0, 0.0))
        self.assertTrue(all(should_decode(i, 1.0) for i in range(5)))
        self.assertEqual([i for i in range(300) if should_decode(i, 0.01)], [0, 100, 200])


class TestValidator(_Tmp):
    def setUp(self):
        super().setUp()
        rng = np.random.default_rng(1)
        self.docs = {}
        for name in ("a/high/00000_0000", "a/low/00000_0000", "b/00001_0003"):
            docs = [[1, *rng.integers(3, 255000, rng.integers(1, 20)).tolist(), 2] for _ in range(25)]
            write_shard(self.p("data", name), docs)
            self.docs[name] = docs

    def run_validator(self, tasks: int = 1, **kwargs) -> dict:
        import glob

        from datatrove.executor import LocalPipelineExecutor

        kwargs.setdefault("vocab_size", 256000)
        step = MegatronShardValidator(self.p("data"), self.p("report"), chunk_size=7, **kwargs)
        LocalPipelineExecutor([step], tasks=tasks, workers=1, logging_dir=self.p(f"logs{tasks}{len(kwargs)}")).run()
        return merge_validation_reports(glob.glob(self.p("report", "reports", "*.json")))

    def test_discover(self):
        open(self.p("data", "b", "lonely.bin"), "wb").close()
        self.assertEqual(
            [os.path.relpath(p, os.path.realpath(self.p("data"))) for p in discover_shard_prefixes(self.p("data"))],
            ["a/high/00000_0000", "a/low/00000_0000", "b/00001_0003"],
        )

    def test_clean_shards_pass_and_tasks_agree(self):
        one = self.run_validator(tasks=1)
        self.assertTrue(one["passed"])
        self.assertEqual(one["total_checked"], 75)
        self.assertEqual(one["total_tokens_checked"], sum(len(d) for docs in self.docs.values() for d in docs))
        self.assertEqual((one["total_bos_at_start"], one["total_eos_at_end"], one["shard_count"]), (75, 75, 3))
        three = self.run_validator(tasks=3)
        for key in ("total_checked", "total_failed", "total_tokens_checked", "total_bos_at_start"):
            self.assertEqual(three[key], one[key])
        self.assertEqual((three["ranks_expected"], three["ranks_found"], three["complete"]), (3, 3, True))

    def test_broken_shard(self):
        docs = self.docs["b/00001_0003"]
        docs[3][0], docs[9][-1], docs[12][1], docs[20] = 9, 9, 300000, [1, 2]
        write_shard(self.p("data", "b", "00001_0003"), docs)
        report = self.run_validator()
        self.assertFalse(report["passed"])
        self.assertEqual(report["total_failed"], 4)
        self.assertEqual((report["total_missing_bos_at_start"], report["total_missing_eos_at_end"]), (1, 1))
        found = {(f["local_index"], f["global_index"]) for f in report["failures"]}
        self.assertEqual(found, {(3, 53), (9, 59), (12, 62), (20, 70)})

    def test_limits_and_single_shard(self):
        report = self.run_validator(max_docs_per_shard=4)
        self.assertEqual(report["total_checked"], 12)
        step = MegatronShardValidator(
            self.p("data"), self.p("r"), 256000, shard_prefix=self.p("data", "b", "00001_0003")
        )
        self.assertEqual(len(step.shards), 1)

    @require_sentencepiece
    def test_decode_with_tokenizer(self):
        import io

        import sentencepiece as spm

        buf = io.BytesIO()
        spm.SentencePieceTrainer.train(
            sentence_iterator=iter(["hello world data model"] * 50),
            model_writer=buf,
            vocab_size=30,
            model_type="unigram",
            unk_id=0,
            bos_id=1,
            eos_id=2,
            pad_id=3,
            hard_vocab_limit=False,
            minloglevel=2,
        )
        model = self.p("t.model")
        with open(model, "wb") as f:
            f.write(buf.getvalue())
        sp = spm.SentencePieceProcessor(model_file=model)
        shutil.rmtree(self.p("data"))
        write_shard(self.p("data", "s"), [[1, *sp.encode("hello world"), 2]] * 10)
        report = self.run_validator(vocab_size=sp.vocab_size(), tokenizer=model, decode_rate=1.0, num_decode_samples=2)
        self.assertTrue(report["passed"])
        self.assertEqual(report["mode"], "decode 100% of docs")
        self.assertEqual([s["text"] for s in report["decode_samples"]], ["hello world"] * 2)

    def test_invalid_arguments(self):
        for kwargs in (
            {"decode_rate": 1.5},
            {"decode_rate": 0.5},  # no tokenizer
            {"num_decode_samples": 2},  # no tokenizer
            {"chunk_size": 0},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                MegatronShardValidator(self.p("data"), self.p("r"), 256000, **kwargs)
        os.makedirs(self.p("empty"))
        with self.assertRaisesRegex(ValueError, "no paired"):
            MegatronShardValidator(self.p("empty"), self.p("r"), 256000)
        with self.assertRaisesRegex(ValueError, "not a directory"):
            MegatronShardValidator(self.p("missing"), self.p("r"), 256000)

    def test_merge_ignores_stale_and_detects_missing_ranks(self):
        os.makedirs(self.p("reports"))

        def report(rank: int, world: int, failed: int = 0) -> str:
            path = self.p("reports", f"{rank:05d}_{world}.json")
            with open(path, "w") as f:
                json.dump({"node_rank": rank, "node_count": world, "total_checked": 10, "total_failed": failed}, f)
            return path

        old = [report(r, 4, failed=1) for r in range(4)]
        new = [report(r, 2) for r in range(2)]
        os.utime(new[0], (os.path.getmtime(old[0]) + 10,) * 2)
        merged = merge_validation_reports(old + new)
        self.assertEqual((merged["total_checked"], merged["total_failed"], merged["passed"]), (20, 0, True))
        partial = merge_validation_reports(old[:3])
        self.assertFalse(partial["complete"])
        self.assertFalse(partial["passed"])
        self.assertFalse(merge_validation_reports([])["passed"])

    def test_cli(self):
        from datatrove.pipeline.tokens.megatron_validate import main

        args = ["--data-root", self.p("data"), "--output", self.p("cli"), "--workers", "1", "--chunk-size", "10"]
        self.assertEqual(main(args), 0)
        self.assertEqual(main(args), 0)  # runs again (not skipped as completed)
        docs = self.docs["a/low/00000_0000"]
        docs[0][0] = 7
        write_shard(self.p("data", "a", "low", "00000_0000"), docs)
        self.assertEqual(main(args), 1)
        with open(self.p("cli", "validation_failures.json")) as f:
            self.assertEqual(json.load(f)["total_failed"], 1)
        self.assertEqual(main(["--data-root", self.p("missing")]), 2)
        self.assertEqual(main(["--data-root", self.p("data"), "--inspect", "2"]), 0)


@require_sentencepiece
@require_pyarrow
@require_yaml
class _PipelineBase(_Tmp):
    def setUp(self):
        super().setUp()
        import io

        import pyarrow as pa
        import pyarrow.parquet as pq
        import sentencepiece as spm

        buf = io.BytesIO()
        text = ["the quick brown fox jumps over the lazy dog", "data model token training pipeline"] * 50
        spm.SentencePieceTrainer.train(
            sentence_iterator=iter(text),
            model_writer=buf,
            vocab_size=60,
            model_type="unigram",
            unk_id=0,
            bos_id=1,
            eos_id=2,
            pad_id=3,
            hard_vocab_limit=False,
            minloglevel=2,
        )
        self.model = self.p("tiny.model")
        with open(self.model, "wb") as f:
            f.write(buf.getvalue())
        os.makedirs(self.p("in"))
        for i in range(3):
            pq.write_table(
                pa.table(
                    {
                        "uuid": [f"{i}-{k}" for k in range(20)],
                        "text": ["the quick brown fox" * (k % 5 + 1) if k != 7 else "" for k in range(20)],
                        "quality_label": ["high" if k % 3 else "low" for k in range(20)],
                    }
                ),
                self.p("in", f"part{i}.parquet"),
            )

    def config(self, **sections) -> str:
        import yaml

        config = {
            "input": {"path": self.p("in")},
            "output": {"idxbin": self.p("idx", "topic"), "parquet": self.p("pq", "topic")},
            "tokenizer": {"path": self.model, "vocab_size": None},
            "sharding": {"target_shard_size": "300B"},
            "run": {"tasks": 3, "workers": 1},
            "combine": {"enabled": True, "target_size": "1KB"},
            "validate": {"tasks": 2},
        }
        for section, values in sections.items():
            config.setdefault(section, {}).update(values)
        path = self.p("config.yaml")
        with open(path, "w") as f:
            yaml.safe_dump(config, f)
        return path

    def summary(self) -> dict:
        with open(self.p("idx", "topic", "pipeline_summary.json")) as f:
            return json.load(f)


@require_sentencepiece
@require_pyarrow
@require_yaml
class TestPipeline(_PipelineBase):
    def test_tokenize_combine_validate(self):
        from datatrove.pipeline.tokens.megatron_config import main

        self.assertEqual(main(["--config", self.config()]), 0)
        summary = self.summary()
        self.assertTrue(summary["passed"], summary["checks"])
        self.assertEqual(summary["checks"]["documents"]["combined"], 57)  # 60 rows - 3 empty
        self.assertTrue(summary["checks"]["input_rows"]["ok"])
        self.assertEqual(summary["checks"]["input_rows"]["input"], 60)
        self.assertGreater(summary["combine"]["merged_shards"], 1)
        self.assertTrue(os.path.isdir(self.p("idx", "topic_combined", "topic", "high")))

    def test_without_combine(self):
        from datatrove.pipeline.tokens.megatron_config import main

        self.assertEqual(main(["--config", self.config(combine={"enabled": False})]), 0)
        summary = self.summary()
        self.assertTrue(summary["passed"])
        self.assertNotIn("combine", summary)
        self.assertNotIn("bin_bytes", summary["checks"])
        self.assertEqual(summary["checks"]["documents"]["tokenised"], 57)

    def test_stages_and_failure(self):
        from datatrove.pipeline.tokens.megatron_config import main

        path = self.config(combine={"enabled": False})
        self.assertEqual(main(["--config", path, "--stage", "all", "--node-count", "2"]), 2)
        for rank in (0, 1):
            self.assertEqual(
                main(["--config", path, "--stage", "tokenize", "--node-rank", str(rank), "--node-count", "2"]), 0
            )
        self.assertFalse(os.path.exists(self.p("idx", "topic", "pipeline_summary.json")))
        shard = self.p("idx", "topic", "high", "00000_0000.bin")
        tokens = np.fromfile(shard, np.uint16)
        tokens[0] = 9  # break the first BOS
        tokens.tofile(shard)
        self.assertEqual(main(["--config", path, "--stage", "finish"]), 1)
        checks = self.summary()["checks"]
        self.assertFalse(checks["tokenised_output_verifies"]["ok"])
        self.assertFalse(checks["total_missing_bos_at_start"]["ok"])

    def test_invalid_sections(self):
        from datatrove.pipeline.tokens.megatron_config import ConfigError, load_config

        for sections in (
            {"validate": {"decode_rate": 2}},
            {"validate": {"chunk_size": 0}},
            {"validate": {"tasks": 0}},
            {"combine": {"target_size": "10XB"}},
            {"combine": {"data_config": "/nonexistent.yaml"}},
            {"combine": {"enabld": True}},
        ):
            with self.subTest(sections=sections), self.assertRaises(ConfigError):
                load_config(self.config(**sections))
        self.assertEqual(load_config(self.config(validate={"decode_rate": 1})).validate.decode_rate, 1)


class FakeSlurm:
    """A stand-in for Slurm on one machine: fake ``sbatch`` (records each job script and its dependency), ``srun``
    and ``scontrol`` on ``PATH``; `run_jobs` then runs every array task of every job in submission order, with the
    environment Slurm sets, skipping jobs whose ``afterok`` dependency failed."""

    def __init__(self, root: str):
        import stat
        import sys

        self.root = root
        self.bin = os.path.join(root, "bin")
        self.jobs_dir = os.path.join(root, "jobs")
        os.makedirs(self.bin)
        os.makedirs(self.jobs_dir)
        scripts = {
            "sbatch": f"""#!{sys.executable}
import json, os, sys
jobs = {self.jobs_dir!r}
n = len([f for f in os.listdir(jobs) if f.endswith(".json")]) + 1
args = sys.argv[1:]
meta = {{"id": str(1000 + n), "args": args[:-1], "script": open(args[-1]).read()}}
json.dump(meta, open(os.path.join(jobs, f"{{n:04d}}.json"), "w"))
print(f"Submitted batch job {{meta['id']}}")
""",
            "scontrol": '#!/bin/bash\nif [ "$1" = show ]; then echo localhost; fi\n',
            "srun": '#!/bin/bash\nargs=()\nfor a in "$@"; do case "$a" in -l|-n|--*=*) ;; [0-9]*) [ ${#args[@]} -eq 0 ] && continue; args+=("$a");; *) args+=("$a");; esac; done\nexec "${args[@]}"\n',
        }
        for name, body in scripts.items():
            path = os.path.join(self.bin, name)
            with open(path, "w") as f:
                f.write(body)
            os.chmod(path, os.stat(path).st_mode | stat.S_IEXEC)
        self.path = os.pathsep.join([self.bin, os.path.dirname(sys.executable), os.environ.get("PATH", "")])

    def jobs(self) -> list[dict]:
        out = []
        for name in sorted(f for f in os.listdir(self.jobs_dir) if f.endswith(".json")):
            with open(os.path.join(self.jobs_dir, name)) as f:
                job = json.load(f)
            job["sbatch"] = {
                line.split("=", 1)[0][len("#SBATCH --") :]: (line.split("=", 1)[1] if "=" in line else "")
                for line in job["script"].splitlines()
                if line.startswith("#SBATCH --")
            }
            job["dependency"] = next((a.split("=", 1)[1] for a in job["args"] if a.startswith("--dependency=")), "")
            out.append(job)
        return out

    def run_jobs(self, before_job=None, parallel: int = 1, log_dir: str | None = None) -> dict[str, int]:
        """Run every recorded job (all array indices, up to ``parallel`` at once, as Slurm would); returns job id ->
        exit code (``-1`` = not run because an ``afterok`` dependency failed)."""
        import subprocess
        from concurrent.futures import ThreadPoolExecutor

        status: dict[str, int] = {}
        for job in self.jobs():
            if before_job:
                before_job(job)
            deps = [d.split(":", 1)[1] for d in job["dependency"].split(",") if d.startswith("afterok:")]
            if any(status.get(d, 0) != 0 for d in deps):
                status[job["id"]] = -1
                continue
            first, last = job["sbatch"]["array"].split("%")[0].split("-")
            offset = next((a.split("RUN_OFFSET=")[1] for a in job["args"] if "RUN_OFFSET=" in a), "0")

            def run_index(index: int, job: dict = job, offset: str = offset) -> int:
                env = dict(os.environ, PATH=self.path, SLURM_ARRAY_TASK_ID=str(index), RUN_OFFSET=offset)
                env |= {"SLURM_JOB_ID": job["id"], "SLURM_NODELIST": "localhost", "SLURM_NODEID": "0"}
                env.pop("SLURM_PROCID", None)
                env.pop("SLURM_NTASKS", None)
                result = subprocess.run(["bash", "-c", job["script"]], env=env, capture_output=True, text=True)
                if log_dir:
                    os.makedirs(log_dir, exist_ok=True)
                    with open(os.path.join(log_dir, f"{job['id']}_{index}.log"), "w") as f:
                        f.write(result.stdout + result.stderr)
                return result.returncode

            with ThreadPoolExecutor(max(1, parallel)) as pool:
                codes = list(pool.map(run_index, range(int(first), int(last) + 1)))
            status[job["id"]] = next((c for c in codes if c), 0)
        return status


@require_sentencepiece
@require_pyarrow
@require_yaml
class TestSlurmPipeline(_PipelineBase):
    """The pipeline with run.executor: slurm, submitted to `FakeSlurm` and run job by job."""

    def setUp(self):
        super().setUp()
        self.slurm = FakeSlurm(self.p("fake_slurm"))
        self._path = os.environ.get("PATH", "")
        os.environ["PATH"] = self.slurm.path  # main() calls sbatch from here
        self.addCleanup(os.environ.__setitem__, "PATH", self._path)

    def slurm_config(self, **sections) -> str:
        sections.setdefault("slurm", {})
        sections["slurm"] = {
            "partition": "defq",
            "time": "01:00:00",
            "sbatch_args": {"exclude": "badnode"},
            "tokenize": {"cpus_per_task": 8},
            "validate": {"time": "00:30:00"},
        } | sections["slurm"]
        sections["run"] = {"executor": "slurm", "tasks": 3, "workers": 2} | sections.get("run", {})
        return self.config(**sections)

    def test_submit_and_run_matches_local(self):
        from datatrove.pipeline.tokens.megatron_config import main

        self.assertEqual(main(["--config", self.slurm_config()]), 0)
        jobs = self.slurm.jobs()
        stage_jobs = [j for j in jobs if "merge_stats" not in j["script"]]
        names = [j["sbatch"]["job-name"] for j in stage_jobs]
        self.assertEqual(names, [f"megatron_{s}" for s in ("tokenize", "verify", "combine", "validate", "checks")])
        self.assertEqual(len(jobs), 10)  # + one merge_stats job per stage
        ids = {name.removeprefix("megatron_"): job["id"] for name, job in zip(names, stage_jobs)}
        waits = {
            name.removeprefix("megatron_"): sorted(
                d.removeprefix("afterok:") for d in job["dependency"].split(",") if d
            )
            for name, job in zip(names, stage_jobs)
        }
        expected = {"tokenize": [], "verify": ["tokenize"], "combine": ["tokenize"], "validate": ["combine"]}
        expected["checks"] = ["validate", "verify"]  # verify and combine run at the same time
        self.assertEqual(waits, {stage: sorted(ids[d] for d in deps) for stage, deps in expected.items()})
        tokenize = stage_jobs[0]["sbatch"]
        self.assertEqual(
            (tokenize["partition"], tokenize["cpus-per-task"], tokenize["time"]), ("defq", "8", "01:00:00")
        )
        self.assertEqual((tokenize["array"], tokenize["exclude"]), ("0-2%2", "badnode"))
        self.assertEqual(stage_jobs[3]["sbatch"]["time"], "00:30:00")
        self.assertEqual(stage_jobs[4]["sbatch"]["array"], "0-0%1")  # the checks job: one task
        self.assertFalse(os.path.exists(self.p("idx", "topic", "pipeline_summary.json")))  # nothing ran yet

        status = self.slurm.run_jobs()
        self.assertEqual(set(status.values()), {0}, status)
        summary = self.summary()
        self.assertTrue(summary["passed"], summary["checks"])
        self.assertEqual(summary["checks"]["documents"]["combined"], 57)

        # the same config run locally gives the same bytes
        slurm_files = {
            os.path.relpath(os.path.join(d, f), self.p("idx")): open(os.path.join(d, f), "rb").read()
            for d, _, files in os.walk(self.p("idx"))
            for f in files
            if f.endswith((".bin", ".idx"))
        }
        shutil.move(self.p("idx"), self.p("idx_slurm"))
        shutil.rmtree(self.p("pq"))
        self.assertEqual(main(["--config", self.config()]), 0)
        local_files = {
            os.path.relpath(os.path.join(d, f), self.p("idx")): open(os.path.join(d, f), "rb").read()
            for d, _, files in os.walk(self.p("idx"))
            for f in files
            if f.endswith((".bin", ".idx"))
        }
        self.assertEqual(sorted(slurm_files), sorted(local_files))
        self.assertEqual(slurm_files, local_files)

        # resubmitting a finished run submits nothing
        shutil.rmtree(self.p("idx"))
        shutil.move(self.p("idx_slurm"), self.p("idx"))
        before = len(self.slurm.jobs())
        self.assertEqual(main(["--config", self.slurm_config()]), 0)
        self.assertEqual(len(self.slurm.jobs()), before)

    def test_submitted_with_python_dash_m(self):
        """The usual command line: `python -m datatrove.pipeline.tokens.megatron_config` (the module is `__main__`)."""
        import subprocess
        import sys

        out = subprocess.run(
            [sys.executable, "-m", "datatrove.pipeline.tokens.megatron_config", "--config", self.slurm_config()],
            capture_output=True,
            text=True,
            env=dict(os.environ, PATH=self.slurm.path),
        )
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])
        status = self.slurm.run_jobs()
        self.assertEqual(set(status.values()), {0}, status)
        summary = self.summary()
        self.assertTrue(summary["passed"], summary["checks"])
        self.assertEqual(summary["checks"]["documents"]["combined"], 57)

    def test_failed_check_fails_the_last_job(self):
        from datatrove.pipeline.tokens.megatron_config import main

        self.assertEqual(main(["--config", self.slurm_config(combine={"enabled": False})]), 0)

        def corrupt_after_tokenize(job):
            if job["sbatch"]["job-name"] == "megatron_verify":
                shard = self.p("idx", "topic", "high", "00000_0000.bin")
                tokens = np.fromfile(shard, np.uint16)
                tokens[0] = 9  # break the first BOS
                tokens.tofile(shard)

        status = self.slurm.run_jobs(before_job=corrupt_after_tokenize)
        by_name = {
            j["sbatch"]["job-name"]: status[j["id"]] for j in self.slurm.jobs() if "merge_stats" not in j["script"]
        }
        self.assertEqual(
            (by_name["megatron_tokenize"], by_name["megatron_verify"], by_name["megatron_validate"]), (0, 0, 0)
        )
        self.assertNotEqual(by_name["megatron_checks"], 0)
        checks = self.summary()["checks"]
        self.assertFalse(checks["tokenised_output_verifies"]["ok"])
        self.assertFalse(checks["total_missing_bos_at_start"]["ok"])

    def test_failed_stage_blocks_the_next(self):
        from datatrove.pipeline.tokens.megatron_config import main

        self.assertEqual(main(["--config", self.slurm_config()]), 0)
        os.remove(self.model)  # the tokenize jobs cannot load the tokenizer
        status = self.slurm.run_jobs()
        stage_status = [status[j["id"]] for j in self.slurm.jobs() if "merge_stats" not in j["script"]]
        self.assertNotEqual(stage_status[0], 0)
        self.assertEqual(stage_status[1:], [-1, -1, -1, -1])  # afterok: never started

    def test_stage_dependencies(self):
        from datatrove.pipeline.tokens.megatron_config import stage_dependencies

        every = ["tokenize", "verify", "combine", "validate", "checks"]
        self.assertEqual(
            stage_dependencies(every, parallel=False),
            {
                "tokenize": [],
                "verify": ["tokenize"],
                "combine": ["verify"],
                "validate": ["combine"],
                "checks": ["validate"],
            },
        )
        cases = {
            tuple(every): {
                "verify": ["tokenize"],
                "combine": ["tokenize"],
                "validate": ["combine"],
                "checks": ["verify", "validate"],
            },
            ("tokenize", "verify", "validate", "checks"): {
                "verify": ["tokenize"],
                "validate": ["tokenize"],
                "checks": ["verify", "validate"],
            },
            ("tokenize", "verify", "checks"): {"verify": ["tokenize"], "checks": ["verify"]},  # skip_rescan
            ("tokenize", "combine", "validate", "checks"): {
                "combine": ["tokenize"],
                "validate": ["combine"],
                "checks": ["validate"],
            },
            ("verify", "combine", "validate", "checks"): {
                "verify": [],
                "combine": [],
                "validate": ["combine"],
                "checks": ["verify", "validate"],
            },
        }
        for stages, expected in cases.items():
            with self.subTest(stages=stages):
                self.assertEqual(
                    stage_dependencies(list(stages), parallel=True),
                    {"tokenize": [], **expected} if "tokenize" in stages else expected,
                )

    def test_without_combine_validate_runs_next_to_verify(self):
        from datatrove.pipeline.tokens.megatron_config import main

        self.assertEqual(main(["--config", self.slurm_config(combine={"enabled": False})]), 0)
        jobs = {j["sbatch"]["job-name"]: j for j in self.slurm.jobs() if "merge_stats" not in j["script"]}
        tokenize = jobs["megatron_tokenize"]["id"]
        self.assertEqual(jobs["megatron_verify"]["dependency"], f"afterok:{tokenize}")
        self.assertEqual(jobs["megatron_validate"]["dependency"], f"afterok:{tokenize}")
        self.assertEqual(
            sorted(jobs["megatron_checks"]["dependency"].split(",")),
            sorted(f"afterok:{jobs[n]['id']}" for n in ("megatron_verify", "megatron_validate")),
        )
        self.assertEqual(set(self.slurm.run_jobs().values()), {0})
        self.assertTrue(self.summary()["passed"])

    def test_resubmit_runs_only_unfinished_stages(self):
        from datatrove.pipeline.tokens.megatron_config import main

        path = self.slurm_config()
        self.assertEqual(main(["--config", path]), 0)
        self.assertEqual(set(self.slurm.run_jobs().values()), {0})
        for stage in ("validate", "checks"):  # these two "did not finish"
            shutil.rmtree(self.p("idx", "topic", f"_datatrove_logs_{stage}", "completions"))
        before = len(self.slurm.jobs())
        self.assertEqual(main(["--config", path]), 0)
        new = [j for j in self.slurm.jobs()[before:] if "merge_stats" not in j["script"]]
        self.assertEqual([j["sbatch"]["job-name"] for j in new], ["megatron_validate", "megatron_checks"])
        self.assertEqual(new[0]["dependency"], "")  # combine is done: nothing to wait for
        self.assertEqual(new[1]["dependency"], f"afterok:{new[0]['id']}")  # verify is done too

    def test_slurm_config_errors(self):
        from datatrove.pipeline.tokens.megatron_config import ConfigError, load_config

        for sections in (
            {"slurm": {"partition": None}},
            {"slurm": {"cpus_per_task": 0}},
            {"slurm": {"tokenize": {"cpus_per_task": 0}}},
            {"slurm": {"validate": {"mem_per_cpu_gb": -1}}},
            {"slurm": {"sbatch_args": "exclude=x"}},
            {"run": {"executor": "kubernetes"}},
        ):
            with self.subTest(sections=sections), self.assertRaises(ConfigError):
                load_config(self.slurm_config(**sections))


@require_sentencepiece
@require_pyarrow
@require_yaml
class TestTokenizerThreads(_PipelineBase):
    def test_resolve(self):
        from unittest import mock

        from datatrove.pipeline.tokens.megatron_config import load_config, resolve_tokenizer_threads

        with mock.patch("datatrove.pipeline.tokens.megatron_config.available_cpus", return_value=112):
            cases = [
                ({"run": {"tasks": 224, "workers": 56}}, "local", 2),
                ({"run": {"tasks": 224, "workers": -1}}, "local", 1),  # 112 workers on 112 CPUs
                ({"run": {"tasks": 4, "workers": -1}}, "local", 28),  # only 4 tasks at once
                ({"run": {"tasks": 4, "tokenizer_threads": 3}}, "local", 3),
                ({"run": {"tasks": 4, "tokenizer_threads": -1}}, "local", None),  # library default
                ({"run": {"tasks": 4, "spm_threads": 5}}, "local", 5),  # old setting still works
                ({"run": {"tasks": 4}, "slurm": {"partition": "p", "tokenize": {"cpus_per_task": 8}}}, "slurm", 8),
                ({"run": {"tasks": 4}, "slurm": {"partition": "p", "cpus_per_task": 6}}, "slurm", 6),
            ]
            for sections, executor, expected in cases:
                with self.subTest(sections=sections):
                    config = load_config(self.config(**sections))
                    self.assertEqual(resolve_tokenizer_threads(config, executor), expected)

    def test_invalid(self):
        from datatrove.pipeline.tokens.megatron_config import ConfigError, load_config

        for value in (0, -2, "fast"):
            with self.subTest(value=value), self.assertRaises(ConfigError):
                load_config(self.config(run={"tokenizer_threads": value}))

    def test_threads_do_not_change_the_output(self):
        from datatrove.pipeline.tokens.megatron_config import main

        outputs = []
        for threads in (1, 4, "auto", -1):
            for folder in ("idx", "pq"):
                shutil.rmtree(self.p(folder), ignore_errors=True)
            path = self.config(run={"tokenizer_threads": threads}, combine={"enabled": False})
            self.assertEqual(main(["--config", path]), 0)
            files = {}
            for d, _, names in os.walk(self.p("idx")):
                for n in names:
                    if n.endswith((".bin", ".idx", ".uuids.txt")):
                        with open(os.path.join(d, n), "rb") as f:
                            files[os.path.relpath(os.path.join(d, n), self.p("idx"))] = f.read()
            with open(self.p("idx", "topic", "manifests", "00000.json")) as f:
                manifest = json.load(f)
            if threads == -1:
                self.assertIsNone(manifest["tokenizer_threads"])  # library default
            else:
                self.assertEqual(
                    manifest["tokenizer_threads"],
                    threads if isinstance(threads, int) else manifest["tokenizer_threads"],
                )
                self.assertGreaterEqual(manifest["tokenizer_threads"], 1)
            outputs.append(files)
        self.assertTrue(all(o == outputs[0] for o in outputs[1:]))
        self.assertTrue(outputs[0])


class TestCrashSafeMerge(_Tmp):
    """An interrupted merge never leaves a usable-looking output, and a re-run redoes it instead of skipping it."""

    def setUp(self):
        super().setUp()
        self.prefixes = []
        for i in range(3):
            self.prefixes.append(self.p("in", f"s{i}"))
            write_shard(self.prefixes[-1], [[1, 5 + i, 6, 2]] * (i + 2))
        config = {"data": {"sources": [{"name": "x", "paths": [self.p("in") + "/*"]}]}}
        self.task = plan_combine(config, self.p("out"))[0]
        reference_merge(self.prefixes, self.p("ref"))

    def assert_merged_ok(self):
        for ext in (".bin", ".idx"):
            with open(self.task.output_prefix + ext, "rb") as a, open(self.p("ref") + ext, "rb") as b:
                self.assertEqual(a.read(), b.read())
        self.assertTrue(os.path.exists(self.task.output_prefix + ".manifest.json"))
        self.assertEqual(
            [f for f in os.listdir(os.path.dirname(self.task.output_prefix)) if f.endswith(".partial")], []
        )

    def leftovers(self) -> list[str]:
        folder = os.path.dirname(self.task.output_prefix)
        return sorted(os.listdir(folder)) if os.path.isdir(folder) else []

    def test_partial_output_is_redone_not_skipped(self):
        os.makedirs(os.path.dirname(self.task.output_prefix))
        with open(self.task.output_prefix + ".bin", "wb") as f:
            f.write(b"\x01\x00\x00\x00")  # a crash after a few bytes, no .idx, no manifest
        with open(self.task.output_prefix + ".idx.partial", "wb") as f:
            f.write(b"MMIDIDX")
        self.assertEqual(run_merge_task(self.task)["status"], "ok")
        self.assert_merged_ok()

    def test_complete_output_is_skipped(self):
        self.assertEqual(run_merge_task(self.task)["status"], "ok")
        self.assertEqual(run_merge_task(self.task)["status"], "skipped_existing")
        self.assertEqual(run_merge_task(self.task, overwrite=True)["status"], "ok")
        self.assert_merged_ok()

    def test_missing_manifest_means_incomplete(self):
        self.assertEqual(run_merge_task(self.task)["status"], "ok")
        os.remove(self.task.output_prefix + ".manifest.json")  # crash while writing the sidecars
        self.assertEqual(run_merge_task(self.task)["status"], "ok")
        self.assert_merged_ok()

    def test_crash_during_merge_leaves_nothing(self):
        from unittest import mock

        import datatrove.pipeline.tokens.megatron_combine as combine

        real_append = combine._append_file
        calls = []

        def crash_on_second(src, out_fd):  # the second input's copy fails
            calls.append(1)
            if len(calls) == 2:
                raise OSError("disk full")
            return real_append(src, out_fd)

        with mock.patch.object(combine, "_append_file", side_effect=crash_on_second):
            result = run_merge_task(self.task)
        self.assertEqual(result["status"], "error")
        self.assertIn("disk full", result["error"])
        self.assertEqual(self.leftovers(), [])  # no .bin, .idx or .partial
        self.assertEqual(run_merge_task(self.task)["status"], "ok")
        self.assert_merged_ok()

    def test_crash_during_single_source_copy_leaves_nothing(self):
        from unittest import mock

        config = {"data": {"sources": [{"name": "one", "paths": [self.prefixes[0]]}]}}
        task = plan_combine(config, self.p("out"))[0]
        real_copy2 = shutil.copy2
        calls = []

        def crash_on_idx(src, dst):
            calls.append(1)
            if len(calls) == 2:
                raise OSError("node killed")
            return real_copy2(src, dst)

        with mock.patch("datatrove.pipeline.tokens.megatron_combine.shutil.copy2", side_effect=crash_on_idx):
            self.assertEqual(run_merge_task(task)["status"], "error")
        self.assertEqual(sorted(os.listdir(os.path.dirname(task.output_prefix))), [])
        self.assertEqual(run_merge_task(task)["status"], "copied_single_source")
        with open(task.output_prefix + ".bin", "rb") as a, open(self.prefixes[0] + ".bin", "rb") as b:
            self.assertEqual(a.read(), b.read())

    def test_merge_writes_partial_files_first(self):
        from unittest import mock

        seen = []
        real_replace = os.replace

        def spy(src, dst):
            seen.append((os.path.basename(src), os.path.basename(dst)))
            return real_replace(src, dst)

        with mock.patch("datatrove.pipeline.tokens.megatron_combine.os.replace", side_effect=spy):
            merge_indexed_shards(self.prefixes, self.p("direct", "m"))
        self.assertEqual(seen, [("m.bin.partial", "m.bin"), ("m.idx.partial", "m.idx")])


class TestValidatorScan(_Tmp):
    """The validator finds candidate documents with numpy and runs validate_document only on them: its reports must
    equal checking every document one by one."""

    def reference(self, root: str, vocab: int, bos: int | None = 1, eos: int | None = 2) -> dict:
        totals = dict.fromkeys(("checked", "failed", "tokens", "bos", "eos", "missing_bos", "missing_eos"), 0)
        failures = []
        offset = 0
        for prefix in discover_shard_prefixes(root):
            shard = IndexedShard(prefix)
            for i in range(len(shard)):
                arr = shard[i]
                totals["checked"] += 1
                totals["tokens"] += int(arr.size)
                if bos is not None:
                    totals["bos" if arr.size and int(arr[0]) == bos else "missing_bos"] += 1
                if eos is not None:
                    totals["eos" if arr.size and int(arr[-1]) == eos else "missing_eos"] += 1
                reasons = validate_document(arr, vocab, bos, eos)
                if reasons:
                    totals["failed"] += 1
                    failures.append((offset + i, i, int(arr.size), reasons))
            offset += len(shard)
        return {"totals": totals, "failures": failures}

    def validate(self, root: str, tasks: int = 1, **kwargs) -> dict:
        kwargs.setdefault("vocab_size", 256000)
        step = MegatronShardValidator(root, self.p(f"out{tasks}{len(kwargs)}"), **kwargs)
        reports = []
        for rank in range(tasks):
            step.run(None, rank, tasks)
            with open(self.p(f"out{tasks}{len(kwargs)}", "reports", f"{rank:05d}.json")) as f:
                reports.append(json.load(f))
        keys = ("checked", "failed", "tokens", "bos", "eos", "missing_bos", "missing_eos")
        names = ("total_checked", "total_failed", "total_tokens_checked", "total_bos_at_start", "total_eos_at_end")
        names += ("total_missing_bos_at_start", "total_missing_eos_at_end")
        totals = {k: sum(r[n] for r in reports) for k, n in zip(keys, names)}
        failures = [
            (f["global_index"], f["local_index"], f["num_tokens"], f["reasons"])
            for r in reports
            for f in r["failures"]
        ]
        return {"totals": totals, "failures": failures}

    def damaged(self) -> list[list[int]]:
        rng = np.random.default_rng(3)
        docs = [[1, *rng.integers(3, 255000, rng.integers(1, 30)).tolist(), 2] for _ in range(600)]
        docs[4][0], docs[9][-1], docs[20][2], docs[33][1] = 9, 9, 300000, -4
        docs[40], docs[41], docs[42] = [1, 2], [1], []
        docs[50] = [9, 300000, -1]
        return docs

    def test_matches_per_document_checks(self):
        docs = self.damaged()
        write_shard(self.p("d", "a", "s0"), docs[:300])
        write_shard(self.p("d", "b", "s1"), docs[300:])
        expected = self.reference(self.p("d"), 256000)
        self.assertEqual(expected["totals"]["failed"], 8)
        self.assertEqual(self.validate(self.p("d")), expected)
        self.assertEqual(self.validate(self.p("d"), tasks=3, chunk_size=37), expected)
        no_ids = self.validate(self.p("d"), bos_id=None, eos_id=None)
        self.assertEqual(no_ids, self.reference(self.p("d"), 256000, None, None))

    def test_uint16_shard(self):
        docs = [[1, 5, 6, 2]] * 50 + [[1, 59999, 2], [7, 5, 2], [1, 5, 61000]]
        write_shard(self.p("u", "s"), docs, token_size=2)
        self.assertEqual(self.validate(self.p("u"), vocab_size=60000), self.reference(self.p("u"), 60000))

    def test_documents_not_back_to_back_fall_back(self):
        write_shard(self.p("g", "s"), self.damaged()[:100])
        path = self.p("g", "s.idx")
        raw = bytearray(open(path, "rb").read())
        n = struct.unpack("<Q", raw[18:26])[0]
        lengths = np.frombuffer(bytes(raw[34 : 34 + 4 * n]), np.int32).copy()
        pointers = np.frombuffer(bytes(raw[34 + 4 * n : 34 + 12 * n]), np.int64).copy()
        lengths[[1, 2]], pointers[[1, 2]] = lengths[[2, 1]], pointers[[2, 1]]  # documents 1 and 2 swapped
        raw[34 : 34 + 4 * n], raw[34 + 4 * n : 34 + 12 * n] = lengths.tobytes(), pointers.tobytes()
        with open(path, "wb") as f:
            f.write(raw)
        step = MegatronShardValidator(self.p("g"), self.p("o"), 256000)
        self.assertIsNone(step._scan(IndexedShard(self.p("g", "s")), 0, 100))  # the fallback path is taken
        self.assertEqual(self.validate(self.p("g")), self.reference(self.p("g"), 256000))

    def test_decoded_documents_are_checked(self):
        docs = [[1, 5, 6, 2]] * 20
        write_shard(self.p("w", "s"), docs)
        step = MegatronShardValidator(self.p("w"), self.p("o"), 256000)
        step.decode_rate = 0.1  # every 10th document is decoded, so it must be passed to validate_document
        to_check, counts = step._scan(IndexedShard(self.p("w", "s")), 0, 20)
        self.assertEqual(to_check, [0, 10])
        self.assertEqual(counts["checked"], 20)


@require_sentencepiece
@require_pyarrow
@require_yaml
class TestSkipRescan(_PipelineBase):
    """validate.skip_rescan leaves out the validate stage only when it would re-read the shards verify checked."""

    def stages(self, **sections) -> list[str]:
        from datatrove.pipeline.tokens.megatron_config import load_config, stage_pipelines

        return [s for s, _, _ in stage_pipelines(load_config(self.config(**sections)))]

    def test_when_the_stage_is_left_out(self):
        off = {"combine": {"enabled": False}}
        self.assertNotIn("validate", self.stages(validate={"skip_rescan": True}, **off))
        self.assertIn("validate", self.stages(validate={"skip_rescan": False}, **off))  # default
        self.assertIn("validate", self.stages(validate={"skip_rescan": True}))  # merged shards are new files
        self.assertIn("validate", self.stages(validate={"skip_rescan": True, "decode_rate": 0.1}, **off))
        self.assertIn("validate", self.stages(validate={"skip_rescan": True}, verify={"enabled": False}, **off))

    def test_run_without_the_rescan(self):
        from datatrove.pipeline.tokens.megatron_config import main

        path = self.config(combine={"enabled": False}, validate={"skip_rescan": True})
        self.assertEqual(main(["--config", path]), 0)
        summary = self.summary()
        self.assertTrue(summary["passed"], summary["checks"])
        self.assertTrue(summary["checks"]["validation_skipped"]["ok"])
        self.assertEqual(summary["checks"]["documents"], {"tokenised": 57, "verified": 57, "ok": True})
        self.assertNotIn("total_failed", summary["checks"])
        self.assertFalse(os.path.exists(self.p("idx", "topic", "_validation")))

    def test_damage_is_still_caught(self):
        from datatrove.pipeline.tokens.megatron_config import main

        path = self.config(combine={"enabled": False}, validate={"skip_rescan": True})
        self.assertEqual(main(["--config", path, "--stage", "tokenize"]), 0)
        shard = self.p("idx", "topic", "high", "00000_0000.bin")
        tokens = np.fromfile(shard, np.uint16)
        tokens[0] = 9
        tokens.tofile(shard)
        self.assertEqual(main(["--config", path, "--stage", "finish"]), 1)
        self.assertFalse(self.summary()["checks"]["tokenised_output_verifies"]["ok"])

    def test_slurm_chain_without_validate(self):
        from datatrove.pipeline.tokens.megatron_config import build_stage_executors, load_config

        config = load_config(
            self.config(
                combine={"enabled": False},
                validate={"skip_rescan": True},
                run={"executor": "slurm"},
                slurm={"partition": "p"},
            )
        )
        executors = build_stage_executors(config)
        self.assertEqual([e.job_name for e in executors], ["megatron_tokenize", "megatron_verify", "megatron_checks"])


@require_sentencepiece
@require_pyarrow
@require_yaml
class TestPlanFromManifests(_PipelineBase):
    """In the pipeline, combine and validate take the shards from the tokenizer's manifests, not a folder walk."""

    def tokenize(self, **sections) -> str:
        from datatrove.pipeline.tokens.megatron_config import main

        path = self.config(**sections)
        self.assertEqual(main(["--config", path, "--stage", "tokenize"]), 0)
        return path

    def add_stale_shard(self):
        for ext in ("bin", "idx"):  # e.g. left over from an earlier run with other settings
            shutil.copy(
                self.p("idx", "topic", "high", f"00000_0000.{ext}"), self.p("idx", "topic", "high", f"stale.{ext}")
            )

    def test_manifest_records_each_shard(self):
        from datatrove.pipeline.tokens.megatron_combine import idx_size, manifest_shards

        self.tokenize()
        shards = manifest_shards(self.p("idx", "topic"))
        self.assertGreater(len(shards), 3)
        self.assertEqual(sum(docs for _, _, docs, _, _ in shards), 57)
        for _, prefix, docs, bin_bytes, has_uuids in shards:
            self.assertEqual(os.path.getsize(prefix + ".bin"), bin_bytes)
            self.assertEqual(os.path.getsize(prefix + ".idx"), idx_size(docs))
            self.assertEqual(os.path.exists(prefix + ".uuids.txt"), has_uuids)

    def test_same_sources_as_the_folder_scan(self):
        from datatrove.pipeline.tokens.megatron_combine import (
            config_from_idxbin,
            discover_sources,
            sources_from_manifests,
        )

        self.tokenize()
        root = self.p("idx", "topic")
        self.assertEqual(sources_from_manifests(root), discover_sources(config_from_idxbin(root)))

    def test_old_manifests_fall_back_to_the_files(self):
        from datatrove.pipeline.tokens.megatron_combine import (
            config_from_idxbin,
            discover_sources,
            sources_from_manifests,
        )

        self.tokenize()
        root = self.p("idx", "topic")
        for name in os.listdir(os.path.join(root, "manifests")):
            path = os.path.join(root, "manifests", name)
            with open(path) as f:
                manifest = json.load(f)
            manifest.pop("save_uuids")
            for entry in manifest["buckets"].values():
                entry.pop("shard_documents"), entry.pop("shard_bin_bytes")
            with open(path, "w") as f:
                json.dump(manifest, f)
        self.assertEqual(sources_from_manifests(root), discover_sources(config_from_idxbin(root)))

    def test_stale_shard_is_ignored(self):
        from datatrove.pipeline.tokens.megatron_config import main

        for combine in (True, False):
            with self.subTest(combine=combine):
                shutil.rmtree(self.p("idx"), ignore_errors=True)
                shutil.rmtree(self.p("pq"), ignore_errors=True)
                path = self.tokenize(combine={"enabled": combine})
                self.add_stale_shard()
                self.assertEqual(main(["--config", path, "--stage", "finish"]), 0)
                summary = self.summary()
                self.assertTrue(summary["passed"], summary["checks"])
                self.assertEqual(summary["checks"]["documents"]["tokenised"], 57)
                self.assertEqual(summary["validation"]["total_checked"], 57)  # the stale shard is not validated
                self.assertFalse(any("stale" in p for p in json.dumps(summary["validation"]).split('"')))
                if combine:
                    self.assertEqual(summary["checks"]["documents"]["combined"], 57)

    def test_listed_shard_missing_fails(self):
        from datatrove.pipeline.tokens.megatron_config import main

        path = self.tokenize(combine={"enabled": False})
        os.remove(self.p("idx", "topic", "high", "00000_0000.idx"))
        self.assertEqual(main(["--config", path, "--stage", "finish"]), 1)


class TestAssignTasks(_Tmp):
    """Merge tasks are split between ranks by size (largest first, to the least-loaded rank)."""

    @staticmethod
    def tasks(sizes: list[int]):
        from datatrove.pipeline.tokens.megatron_combine import MergeTask

        return [MergeTask(i, ("c",), f"/o/{i}", (), size, 0) for i, size in enumerate(sizes)]

    def test_every_task_once_and_balanced(self):
        from datatrove.pipeline.tokens.megatron_combine import assign_tasks

        rng = np.random.default_rng(0)
        sizes = [int(x) for x in rng.integers(1, 10**9, 200)] + [5 * 10**9] * 3
        tasks = self.tasks(sizes)
        for world in (1, 3, 8, 64, 300):
            shares = assign_tasks(tasks, world)
            self.assertEqual(len(shares), world)
            self.assertEqual(sorted(t.task_id for s in shares for t in s), list(range(len(tasks))))
            loads = [sum(t.total_bin_bytes for t in s) for s in shares]
            # greedy largest-first: the most loaded rank is at most the average plus one task
            self.assertLessEqual(max(loads), sum(sizes) / world + max(sizes))
            for share in shares:
                self.assertEqual(share, sorted(share, key=lambda t: (-t.total_bin_bytes, t.task_id)))
            self.assertEqual(shares, assign_tasks(list(reversed(tasks)), world))  # independent of input order

    def test_better_than_round_robin(self):
        from datatrove.pipeline.tokens.megatron_combine import assign_tasks

        tasks = self.tasks([100, 1, 100, 1, 100, 1, 100, 1])  # round-robin over 2 ranks: 400 vs 4
        loads = [sum(t.total_bin_bytes for t in s) for s in assign_tasks(tasks, 2)]
        self.assertEqual(sorted(loads), [202, 202])

    def test_ranks_together_merge_everything(self):
        for i in range(6):
            write_shard(self.p("idx", f"b{i}", "00000_0000"), [[1, 5, 6, 2]] * (i + 1))
        quality = [{"name": f"b{i}", "paths": [self.p("idx", f"b{i}") + "/*"]} for i in range(6)]
        config = {"data": {"sources": [{"name": "s", "quality": quality}]}}
        step = MegatronShardMerger(config, self.p("out"))
        for rank in range(4):
            step.run(None, rank, 4)
        totals = combine_results(self.p("out"))
        self.assertTrue(totals["complete"], totals)
        self.assertEqual((totals["tasks"], totals["merged_shards"]), (6, 6))
        for i in range(6):
            self.assertEqual(len(read_docs(self.p("out", "s", f"b{i}", f"merged_s_b{i}_000000"))), i + 1)


class TestFastCopy(_Tmp):
    """Merged .bin files are copied inside the kernel when possible, with a fallback that gives the same bytes."""

    def setUp(self):
        super().setUp()
        rng = np.random.default_rng(0)
        self.prefixes = []
        for i, docs in enumerate((300, 1, 2000)):
            prefix = self.p("in", f"{i:05d}_0000")
            write_shard(prefix, [list(rng.integers(0, 60000, 50)) for _ in range(docs)])
            self.prefixes.append(prefix)
        self.expected = b"".join(open(f"{p}.bin", "rb").read() for p in self.prefixes)

    def merged(self, name: str) -> bytes:
        merge_indexed_shards(self.prefixes, self.p("out", name))
        with open(self.p("out", f"{name}.bin"), "rb") as f:
            return f.read()

    def test_every_copy_path_gives_the_same_bytes(self):
        from unittest import mock

        import datatrove.pipeline.tokens.megatron_combine as combine

        self.assertEqual(self.merged("kernel"), self.expected)
        with mock.patch.object(combine, "_COPY_BLOCK", 1000):  # many partial kernel copies
            self.assertEqual(self.merged("small_blocks"), self.expected)

        def fail(*args):
            raise OSError(18, "Invalid cross-device link")

        calls = {"n": 0}
        real_sendfile = os.sendfile

        def fail_midway(*args):  # copies some blocks, then refuses: the rest must be copied another way
            calls["n"] += 1
            if calls["n"] > 2:
                raise OSError(95, "Operation not supported")
            return real_sendfile(*args)

        with (
            mock.patch.object(combine.os, "copy_file_range", fail, create=True),
            mock.patch.object(combine.os, "sendfile", fail),
        ):
            self.assertEqual(self.merged("no_kernel_copy"), self.expected)
        with (
            mock.patch.object(combine, "_COPY_BLOCK", 1000),
            mock.patch.object(combine.os, "copy_file_range", None, create=True),
            mock.patch.object(combine.os, "sendfile", fail_midway),
        ):
            self.assertEqual(self.merged("fails_midway"), self.expected)
        self.assertGreater(calls["n"], 2)
        for name in ("kernel", "small_blocks", "no_kernel_copy", "fails_midway"):
            with open(self.p("out", f"{name}.idx"), "rb") as a, open(self.p("out", "kernel.idx"), "rb") as b:
                self.assertEqual(a.read(), b.read())

    def test_source_that_shrinks_fails(self):
        from unittest import mock

        import datatrove.pipeline.tokens.megatron_combine as combine

        real_fstat = os.fstat

        def bigger(fd):  # report more bytes than the file has
            st = real_fstat(fd)
            return os.stat_result((*st[:6], st.st_size + 10, *st[7:]))

        with (
            mock.patch.object(combine.os, "fstat", bigger),
            open(self.p("dst"), "wb", buffering=0) as out,
            self.assertRaisesRegex(ValueError, "shorter"),
        ):
            combine._append_file(f"{self.prefixes[0]}.bin", out.fileno())

    def test_link_single_source(self):
        from unittest import mock

        source = SourceShard(
            ("c",), self.prefixes[0], f"{self.prefixes[0]}.bin", f"{self.prefixes[0]}.idx", 0, 0, None
        )
        same_file = lambda prefix: os.path.samefile(f"{prefix}.bin", f"{self.prefixes[0]}.bin")  # noqa: E731
        copied = run_merge_task(MergeTask(0, ("c",), self.p("out", "copy"), (source,), 0, 0))
        linked = run_merge_task(MergeTask(0, ("c",), self.p("out", "link"), (source,), 0, 0), link_single_source=True)
        self.assertEqual((copied["status"], linked["status"]), ("copied_single_source", "copied_single_source"))
        self.assertFalse(same_file(self.p("out", "copy")))  # default: a real copy
        self.assertTrue(same_file(self.p("out", "link")))
        with mock.patch.object(os, "link", side_effect=OSError(18, "Invalid cross-device link")):
            fallback = run_merge_task(
                MergeTask(0, ("c",), self.p("out", "fallback"), (source,), 0, 0), link_single_source=True
            )
        self.assertEqual(fallback["status"], "copied_single_source")
        self.assertFalse(same_file(self.p("out", "fallback")))
        for name in ("copy", "link", "fallback"):
            for ext in (".bin", ".idx"):
                with open(self.p("out", f"{name}{ext}"), "rb") as a, open(f"{self.prefixes[0]}{ext}", "rb") as b:
                    self.assertEqual(a.read(), b.read())


@require_sentencepiece
@require_pyarrow
@require_yaml
class TestLinkSingleSourceConfig(_PipelineBase):
    def test_option_reaches_the_merger_and_is_off_by_default(self):
        from datatrove.pipeline.tokens.megatron_config import load_config, stage_pipelines

        def merger(**combine):
            stages = {s: p for s, p, _ in stage_pipelines(load_config(self.config(combine=combine)))}
            return stages["combine"][0]

        self.assertFalse(merger().link_single_source)
        self.assertTrue(merger(link_single_source=True).link_single_source)


@require_sentencepiece
@require_pyarrow
@require_yaml
class TestExampleScript(_PipelineBase):
    """examples/megatron_tokenize/tokenize_megatron.py (Slurm job arrays wired by hand) gives the same files as the
    YAML run."""

    def test_same_output_as_the_yaml_pipeline(self):
        import subprocess
        import sys

        from datatrove.pipeline.tokens.megatron_config import main

        script = os.path.join(
            os.path.dirname(__file__), "..", "..", "..", "examples", "megatron_tokenize", "tokenize_megatron.py"
        )
        import sentencepiece as spm

        vocab = spm.SentencePieceProcessor(model_file=self.model).get_piece_size()
        args = ["--input", self.p("in"), "--tokenizer", self.model, "--vocab-size", str(vocab), "--venv", "none"]
        args += ["--tasks", "3", "--shard-size", "300B", "--combine-target-size", "1KB", "--partition", "defq"]
        slurm = FakeSlurm(self.p("fake_slurm"))
        out = subprocess.run(
            [sys.executable, script, *args, "--idxbin", self.p("script", "topic"), "--parquet", self.p("script_pq")],
            capture_output=True,
            text=True,
            env=dict(os.environ, PATH=slurm.path),
        )
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])
        jobs = [j for j in slurm.jobs() if "merge_stats" not in j["script"]]
        names = {j["id"]: j["sbatch"]["job-name"].removeprefix("megatron_") for j in jobs}
        waits = {names[j["id"]]: sorted(names[d.split(":")[1]] for d in j["dependency"].split(",") if d) for j in jobs}
        self.assertEqual(
            waits,
            {
                "tokenize": [],
                "verify": ["tokenize"],
                "combine": ["tokenize"],
                "validate": ["combine"],
                "checks": ["validate", "verify"],
            },
        )
        self.assertEqual({j["sbatch"]["partition"] for j in jobs}, {"defq"})
        self.assertFalse(os.path.exists(self.p("script", "topic", "pipeline_summary.json")))  # only submitted
        self.assertEqual(set(slurm.run_jobs().values()), {0})
        with open(self.p("script", "topic", "pipeline_summary.json")) as f:
            summary = json.load(f)
        self.assertTrue(summary["passed"], summary["checks"])
        self.assertEqual(summary["checks"]["documents"], {"tokenised": 57, "combined": 57, "ok": True})

        self.assertEqual(main(["--config", self.config(tokenizer={"vocab_size": vocab})]), 0)  # same settings, YAML

        def data_files(root: str) -> dict:
            return {
                os.path.relpath(os.path.join(d, f), root): open(os.path.join(d, f), "rb").read()
                for d, _, files in os.walk(root)
                for f in files
                if f.endswith((".bin", ".idx", ".parquet", ".uuids.txt")) and "_datatrove_logs" not in d
            }

        for script_dir, yaml_dir in (
            (self.p("script", "topic"), self.p("idx", "topic")),
            (self.p("script", "topic_combined"), self.p("idx", "topic_combined")),
            (self.p("script_pq"), self.p("pq", "topic")),
        ):
            with self.subTest(folder=os.path.basename(yaml_dir)):
                script_files, yaml_files = data_files(script_dir), data_files(yaml_dir)
                self.assertTrue(yaml_files)
                self.assertEqual(sorted(script_files), sorted(yaml_files))
                self.assertEqual(script_files, yaml_files)
