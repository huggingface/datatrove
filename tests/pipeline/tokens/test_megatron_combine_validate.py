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
class TestPipeline(_Tmp):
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

    def test_tokenize_combine_validate(self):
        from datatrove.pipeline.tokens.megatron_config import main

        self.assertEqual(main(["--config", self.config()]), 0)
        summary = self.summary()
        self.assertTrue(summary["passed"], summary["checks"])
        self.assertEqual(summary["checks"]["documents"]["validated"], 57)  # 60 rows - 3 empty
        self.assertGreater(summary["combine"]["merged_shards"], 1)
        self.assertTrue(os.path.isdir(self.p("idx", "topic_combined", "topic", "high")))

    def test_without_combine(self):
        from datatrove.pipeline.tokens.megatron_config import main

        self.assertEqual(main(["--config", self.config(combine={"enabled": False})]), 0)
        summary = self.summary()
        self.assertTrue(summary["passed"])
        self.assertIsNone(summary["combine"])
        self.assertNotIn("bin_bytes", summary["checks"])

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
