"""Tests for MegatronTokenizer (SentencePiece / HF -> Megatron .bin/.idx + tokenized parquet), its config and verifier.

Small tokenizers are trained in a temp folder, so no model file is needed. Two optional tests use the real EKA
tokenizers when these environment variables are set:
    EKA_SPM_MODEL=/path/multidomain_v_200_spm_unigram_256000_vocab.model
    EKA_HF_TOKENIZER=/path/eka_hf_tokenizer/tokenizer.json
"""

import io
import json
import os
import shutil
import struct
import tempfile
import unittest

import numpy as np

from datatrove.data import Document
from datatrove.pipeline.tokens.megatron_tokenizer import (
    EMPTY_TEXT_FLAG,
    EkaSpmMegatronTokenizer,
    EmptyTextAdapter,
    MegatronTokenizer,
    _ParquetBucketWriter,
    parse_size,
    quality_bucket,
)

from ...utils import require_pyarrow, require_sentencepiece, require_tokenizers, require_yaml


TRAIN_TEXT = [
    "the quick brown fox jumps over the lazy dog",
    "data model token training pipeline megatron",
    "भारत एक विशाल देश है और यहाँ कई भाषाएँ हैं",
    "hello world, numbers 123 456 789 and more text",
    "आमি বাংলায় গান গাই, తెలుగు, தமிழ்",
] * 50
TEXTS = [
    ("d0", "the quick brown fox", "High"),
    ("d1", "data model token", " MEDIUM "),
    ("d2", "भारत एक देश", "low"),
    ("d3", "hello world 123", None),
    ("d4", "", "high"),  # empty text: skipped and counted
    ("d5", "lazy dog jumps over the fox again and again", "junk"),
]
SPECIAL_TEXT = "use <BOS> and <EOS> and <user> and <think> literally"


def _train_spm(path: str) -> None:
    import sentencepiece as spm

    buf = io.BytesIO()
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(TRAIN_TEXT),
        model_writer=buf,
        vocab_size=120,
        model_type="unigram",
        unk_id=0,
        bos_id=1,
        eos_id=2,
        pad_id=3,
        character_coverage=1.0,
        hard_vocab_limit=False,
        minloglevel=2,
    )
    with open(path, "wb") as f:
        f.write(buf.getvalue())


def _train_hf(path: str) -> None:
    """Unigram tokenizer.json shaped like the HF conversion of the EKA model: special tokens are also vocab pieces
    with score 0.0, and ``<think>`` is added but not special."""
    from tokenizers import Tokenizer, decoders, models, normalizers, trainers

    tok = Tokenizer(models.Unigram())
    tok.normalizer = normalizers.Sequence([normalizers.Prepend("▁"), normalizers.Replace(" ", "▁")])
    tok.decoder = decoders.Metaspace()
    tok.train_from_iterator(
        TRAIN_TEXT,
        trainers.UnigramTrainer(
            vocab_size=120, special_tokens=["<UNK>", "<BOS>", "<EOS>", "<PAD>", "<user>", "<think>"], unk_token="<UNK>"
        ),
    )
    config = json.loads(tok.to_str())
    for token in config["added_tokens"]:
        if token["content"] == "<think>":
            token["special"] = False
    with open(path, "w") as f:
        json.dump(config, f)


def _docs(rows=TEXTS) -> list[Document]:
    adapter = EmptyTextAdapter()

    class _Reader:
        text_key, id_key = "text", "uuid"

    return [
        Document(**adapter(_Reader(), {"uuid": u, "text": t, "quality_label": q}, "f.parquet", i))
        for i, (u, t, q) in enumerate(rows)
    ]


def _read_shard(prefix: str) -> tuple[list[list[int]], int]:
    with open(prefix + ".idx", "rb") as f:
        raw = f.read()
    code = raw[17]
    n_seq = struct.unpack("<Q", raw[18:26])[0]
    lengths = np.frombuffer(raw, np.int32, n_seq, 34)
    tokens = np.fromfile(prefix + ".bin", dtype=np.int32 if code == 4 else np.uint16)
    ends = np.cumsum(lengths)
    return [tokens[s:e].tolist() for s, e in zip(np.concatenate(([0], ends[:-1])), ends)], code


def _read_parquet_dir(folder: str) -> dict:
    import pyarrow.parquet as pq

    rows = {}
    for name in sorted(os.listdir(folder)):
        table = pq.read_table(os.path.join(folder, name))
        for u, t, n in zip(*(table[c].to_pylist() for c in ("uuid", "tokens", "num_tokens"))):
            rows[u] = (t, n)
    return rows


class _TmpDirTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models_dir = tempfile.mkdtemp()
        cls.spm_model = os.path.join(cls.models_dir, "tiny.model")
        cls.hf_tokenizer = os.path.join(cls.models_dir, "tokenizer.json")
        try:
            _train_spm(cls.spm_model)
        except ImportError:
            pass
        try:
            _train_hf(cls.hf_tokenizer)
        except ImportError:
            pass

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.models_dir, ignore_errors=True)

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)

    def run_step(self, docs=None, **kwargs) -> MegatronTokenizer:
        kwargs.setdefault("tokenizer_name_or_path", self.spm_model)
        kwargs.setdefault("output_folder", os.path.join(self.tmp, "idx"))
        kwargs.setdefault("parquet_folder", os.path.join(self.tmp, "pq"))
        step = MegatronTokenizer(**kwargs)
        step.run(iter(_docs() if docs is None else docs), rank=0, world_size=1)
        return step

    def manifest(self) -> dict:
        with open(os.path.join(self.tmp, "idx", "manifests", "00000.json")) as f:
            return json.load(f)

    def verify(self, **kwargs) -> dict:
        from datatrove.pipeline.tokens.megatron_verify import verify_megatron_output

        return verify_megatron_output(os.path.join(self.tmp, "idx"), os.path.join(self.tmp, "pq"), **kwargs)


class TestHelpers(unittest.TestCase):
    def test_parse_size(self):
        for value, expected in [
            ("20GB", 20 * 1000**3),
            ("16GiB", 16 * 1024**3),
            ("500MB", 500 * 1000**2),
            ("1.5MB", 1_500_000),
            (" 4 kb ", 4000),
            ("100", 100),
            (12345, 12345),
            (None, None),
            ("", None),
            ("   ", None),
            ("0", None),
            (0, None),
        ]:
            with self.subTest(value=value):
                self.assertEqual(parse_size(value), expected)

    def test_parse_size_invalid(self):
        for value in ["-1", -5, "10XB", "abc", "GB", "1e9", True]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_size(value)

    def test_quality_bucket(self):
        for label, expected in [
            ("high", "high"),
            ("High", "high"),
            (" MEDIUM ", "high"),
            ("medium", "high"),
            ("low", "low"),
            ("LOW", "low"),
            ("junk", "low"),
            ("", "low"),
            (None, "low"),
            (3, "low"),
        ]:
            with self.subTest(label=label):
                self.assertEqual(quality_bucket(label), expected)

    def test_empty_text_adapter(self):
        class _Reader:
            text_key, id_key = "text", "uuid"

        adapter = EmptyTextAdapter()
        doc = adapter(_Reader(), {"uuid": "a", "text": "hi", "quality_label": "low", "other": 1}, "f", 0)
        self.assertEqual(doc, {"text": "hi", "id": "a", "metadata": {"quality_label": "low"}})
        for text in ("", None, 1.5):
            with self.subTest(text=text):
                doc = adapter(_Reader(), {"uuid": "b", "text": text}, "f", 3)
                self.assertTrue(doc["metadata"][EMPTY_TEXT_FLAG])
                self.assertTrue(doc["text"])  # placeholder, so the reader does not drop the row
        self.assertEqual(adapter(_Reader(), {"text": "x"}, "file.parquet", 7)["id"], "file.parquet/7")
        keep_all = EmptyTextAdapter(metadata_keys=None)
        self.assertEqual(
            keep_all(_Reader(), {"uuid": "c", "text": "x", "a": 1, "b": 2}, "f", 0)["metadata"], {"a": 1, "b": 2}
        )

    @require_pyarrow
    def test_parquet_writer_row_groups(self):
        """Every file starts a fresh row group (in the original step, the first row of each later file was alone)."""
        import pyarrow.parquet as pq

        from datatrove.io import get_datafolder

        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        writer = _ParquetBucketWriter(get_datafolder(tmp), rank=0, rows_per_file=4, row_group_size=4)
        for i in range(10):
            writer.write(str(i), [i])
        writer.close()
        layout = []
        for name in sorted(os.listdir(tmp)):
            meta = pq.ParquetFile(os.path.join(tmp, name)).metadata
            layout.append([meta.row_group(i).num_rows for i in range(meta.num_row_groups)])
        self.assertEqual(layout, [[4], [4], [2]])
        self.assertEqual(writer.rows, 10)


@require_sentencepiece
@require_pyarrow
class TestSentencePieceBackend(_TmpDirTest):
    def test_end_to_end(self):
        import sentencepiece as spm

        self.run_step()
        sp = spm.SentencePieceProcessor(model_file=self.spm_model)
        manifest = self.manifest()
        self.assertEqual(manifest["tokenizer_backend"], "sentencepiece")
        self.assertEqual(manifest["token_size"], 2)  # tiny vocab -> uint16
        expected_buckets = {"high": ["d0", "d1"], "low": ["d2", "d3", "d5"]}
        self.assertEqual(sorted(manifest["buckets"]), ["high", "low"])
        self.assertEqual(manifest["buckets"]["high"]["documents_skipped"], 1)  # d4: empty text
        parquet = {}
        for bucket, uuids in expected_buckets.items():
            seqs, code = _read_shard(os.path.join(self.tmp, "idx", bucket, "00000_0000"))
            self.assertEqual(code, 8)
            with open(os.path.join(self.tmp, "idx", bucket, "00000_0000.uuids.txt")) as f:
                self.assertEqual(f.read().split(), uuids)
            parquet.update(_read_parquet_dir(os.path.join(self.tmp, "pq", bucket)))
            for uuid, seq in zip(uuids, seqs):
                text = {u: t for u, t, _ in TEXTS}[uuid]
                self.assertEqual(seq, [1, *sp.encode(text), 2])
                self.assertEqual(parquet[uuid], (seq[1:-1], len(seq) - 2))
        result = self.verify(forbidden_ids=[0, 3])
        self.assertTrue(result["passed"], result["problems"])
        self.assertEqual(result["totals"]["documents_written"], 5)
        self.assertEqual(result["totals"]["documents_skipped"], 1)

    def test_min_tokens_skips_short_documents(self):
        import sentencepiece as spm

        sp = spm.SentencePieceProcessor(model_file=self.spm_model)
        lengths = sorted(len(sp.encode(t)) + 2 for _, t, _ in TEXTS if t)
        min_tokens = lengths[2]  # the two shortest non-empty documents are below it
        self.run_step(min_tokens=min_tokens)
        manifest = self.manifest()
        written = sum(b["documents_written"] for b in manifest["buckets"].values())
        skipped = sum(b["documents_skipped"] for b in manifest["buckets"].values())
        self.assertEqual(written + skipped, len(TEXTS))
        self.assertEqual(skipped, 1 + sum(n < min_tokens for n in lengths))  # + the empty document
        self.assertGreaterEqual(skipped, 3)
        for bucket in manifest["buckets"]:
            for prefix in manifest["buckets"][bucket]["shards"]:
                seqs, _ = _read_shard(os.path.join(self.tmp, "idx", prefix))
                self.assertTrue(all(len(s) >= min_tokens for s in seqs))
        self.assertTrue(self.verify()["passed"])

    def test_shard_rollover(self):
        long_text = " ".join(["the quick brown fox jumps over the lazy dog"] * 30)
        rows = [(f"r{i}", "data model token training" if i != 3 else long_text, "high") for i in range(12)]
        self.run_step(docs=_docs(rows), target_shard_size=60)  # 60 bytes = 30 uint16 tokens
        entry = self.manifest()["buckets"]["high"]
        self.assertGreater(len(entry["shards"]), 2)
        all_uuids = []
        for prefix in entry["shards"]:
            path = os.path.join(self.tmp, "idx", prefix)
            seqs, _ = _read_shard(path)
            size = os.path.getsize(path + ".bin")
            if len(seqs) > 1:
                self.assertLessEqual(size, 60)  # only a single document may exceed the limit
            with open(path + ".uuids.txt") as f:
                all_uuids += f.read().split()
        self.assertEqual(all_uuids, [u for u, _, _ in rows])  # order kept, nothing split or lost
        self.assertTrue(self.verify()["passed"])

    def test_no_split_and_bucket_fn(self):
        self.run_step(quality_key=None)
        self.assertEqual(list(self.manifest()["buckets"]), ["all"])
        shutil.rmtree(self.tmp)
        os.makedirs(self.tmp)
        self.run_step(bucket_fn=lambda doc: "even" if int(doc.id[1:]) % 2 == 0 else "odd")
        self.assertEqual(sorted(self.manifest()["buckets"]), ["even", "odd"])
        self.assertTrue(self.verify()["passed"])

    def test_invalid_bucket_fn_name(self):
        with self.assertRaises(ValueError):
            self.run_step(bucket_fn=lambda doc: "../escape")

    def test_without_parquet_and_uuids(self):
        self.run_step(parquet_folder=None, save_uuids=False)
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "pq")))
        self.assertFalse(any(f.endswith(".uuids.txt") for f in os.listdir(os.path.join(self.tmp, "idx", "high"))))
        from datatrove.pipeline.tokens.megatron_verify import verify_megatron_output

        self.assertTrue(verify_megatron_output(os.path.join(self.tmp, "idx"))["passed"])

    def test_eka_alias_accepts_original_argument_names(self):
        step = EkaSpmMegatronTokenizer(
            output_folder=os.path.join(self.tmp, "idx"),
            tokenizer_model=self.spm_model,
            parquet_folder=os.path.join(self.tmp, "pq"),
            vocab_size=None,
            default_quality="everything",
            quality_key=None,
        )
        step.run(iter(_docs()))
        self.assertEqual(list(self.manifest()["buckets"]), ["everything"])

    def test_sha256_pin(self):
        import hashlib

        with open(self.spm_model, "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()
        self.run_step(tokenizer_sha256=digest)
        self.assertEqual(self.manifest()["tokenizer_sha256"], digest)
        with self.assertRaisesRegex(ValueError, "sha256"):
            self.run_step(tokenizer_sha256="0" * 64)

    def test_tokenizer_mismatch_failures(self):
        with self.assertRaisesRegex(ValueError, "vocab"):
            self.run_step(vocab_size=256000)
        with self.assertRaisesRegex(ValueError, "BOS/EOS"):
            self.run_step(bos_id=2, eos_id=1)
        with self.assertRaises(OSError):
            self.run_step(tokenizer_name_or_path=os.path.join(self.tmp, "missing.model"))


@require_tokenizers
@require_pyarrow
class TestHuggingFaceBackend(_TmpDirTest):
    def _special_ids(self) -> set[int]:
        """Added tokens that must never come out of raw text (``<UNK>`` may: it stands for unknown characters)."""
        with open(self.hf_tokenizer) as f:
            return {t["id"] for t in json.load(f)["added_tokens"] if t["content"] != "<UNK>"}

    def test_end_to_end_and_no_special_token_leak(self):
        rows = [*TEXTS, ("s0", SPECIAL_TEXT, "high")]
        self.run_step(docs=_docs(rows), tokenizer_name_or_path=self.hf_tokenizer, bos_token="<BOS>", eos_token="<EOS>")
        manifest = self.manifest()
        self.assertEqual(manifest["tokenizer_backend"], "huggingface")
        self.assertTrue(manifest["protect_special_tokens"])
        result = self.verify(forbidden_ids=self._special_ids())
        self.assertTrue(result["passed"], result["problems"])
        self.assertEqual(result["totals"]["documents_written"] + result["totals"]["documents_skipped"], len(rows))

    def test_leak_without_protection(self):
        """Documents why protect_special_tokens exists: without it, <EOS> / <user> inside the text become special ids."""
        self.run_step(
            docs=_docs([("s0", SPECIAL_TEXT, "high")]),
            tokenizer_name_or_path=self.hf_tokenizer,
            protect_special_tokens=False,
        )
        result = self.verify(forbidden_ids=self._special_ids())
        self.assertFalse(result["passed"])
        self.assertFalse(result["checks"]["forbidden_ids"]["ok"])
        self.assertFalse(result["checks"]["bos_eos"]["ok"])  # the text "<EOS>" became a real EOS inside the document

    def test_each_protection_is_needed(self):
        """encode_special_tokens alone is not enough: the Unigram splitter still picks the special pieces."""
        from tokenizers import Tokenizer

        from datatrove.pipeline.tokens.megatron_tokenizer import _HuggingFaceBackend

        tok = Tokenizer.from_file(self.hf_tokenizer)
        tok.encode_special_tokens = True
        special = self._special_ids()
        self.assertTrue(special & set(tok.encode(SPECIAL_TEXT, add_special_tokens=False).ids))
        protected = _HuggingFaceBackend(self.hf_tokenizer, protect_special_tokens=True)
        self.assertFalse(special & set(protected.encode_batch([SPECIAL_TEXT])[0]))
        # ids, vocab size and decoding of the original tokenizer are unchanged
        self.assertEqual(protected.vocab_size, tok.get_vocab_size(with_added_tokens=True))
        self.assertEqual((protected.token_id("<BOS>"), protected.token_id("<EOS>")), (1, 2))
        self.assertEqual(protected.reference.decode([4], skip_special_tokens=False), "<user>")
        text = "the quick brown fox"
        self.assertEqual(protected.encode_batch([text])[0], tok.encode(text, add_special_tokens=False).ids)

    def test_bos_token_check(self):
        with self.assertRaisesRegex(ValueError, "BOS"):
            self.run_step(tokenizer_name_or_path=self.hf_tokenizer, bos_token="<EOS>")

    def test_int32_for_large_vocab(self):
        from tokenizers import Tokenizer, models, pre_tokenizers

        vocab = {"<UNK>": 0, "<BOS>": 1, "<EOS>": 2, **{f"w{i}": i for i in range(3, 70000)}}
        tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<UNK>"))
        tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        path = os.path.join(self.tmp, "big.json")
        tok.save(path)
        self.run_step(docs=_docs([("a", "w5 w69999 w65536", "high")]), tokenizer_name_or_path=path, vocab_size=70000)
        self.assertEqual(self.manifest()["token_size"], 4)
        seqs, code = _read_shard(os.path.join(self.tmp, "idx", "high", "00000_0000"))
        self.assertEqual(code, 4)
        self.assertEqual(seqs, [[1, 5, 69999, 65536, 2]])
        self.assertTrue(self.verify()["passed"])


class TestConstructorValidation(unittest.TestCase):
    def test_invalid_arguments(self):
        base = {"output_folder": tempfile.gettempdir(), "tokenizer_name_or_path": "tok.json"}
        for kwargs in [
            {"tokenizer_backend": "fast"},
            {"bos_id": 2, "eos_id": 2},
            {"min_tokens": 2},
            {"batch_size": 0},
            {"parquet_rows_per_file": 0},
            {"parquet_row_group_size": 0},
            {"target_shard_size": "10XB"},
            {"default_bucket": "a/b"},
        ]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                MegatronTokenizer(**base, **kwargs)

    def test_auto_backend(self):
        step = MegatronTokenizer(tempfile.gettempdir(), "x/tokenizer.json")
        self.assertEqual(step.tokenizer_backend, "huggingface")


@require_sentencepiece
@require_pyarrow
class TestVerifierCatchesCorruption(_TmpDirTest):
    def setUp(self):
        super().setUp()
        self.run_step()
        self.prefix = os.path.join(self.tmp, "idx", "low", "00000_0000")

    def assert_fails(self, check: str, **kwargs):
        result = self.verify(**kwargs)
        self.assertFalse(result["passed"])
        self.assertFalse(result["checks"][check]["ok"], result["checks"])

    def test_clean_output_passes(self):
        self.assertTrue(self.verify()["passed"])

    def test_corrupted_bin(self):
        tokens = np.fromfile(self.prefix + ".bin", dtype=np.uint16)
        tokens[2] = (tokens[2] + 1) % 50 + 4
        tokens.tofile(self.prefix + ".bin")
        self.assert_fails("parquet_matches_bin")

    def test_missing_eos(self):
        tokens = np.fromfile(self.prefix + ".bin", dtype=np.uint16)
        tokens[-1] = 5
        tokens.tofile(self.prefix + ".bin")
        self.assert_fails("bos_eos")

    def test_truncated_bin(self):
        with open(self.prefix + ".bin", "r+b") as f:
            f.truncate(os.path.getsize(self.prefix + ".bin") - 2)
        self.assert_fails("idx_format")

    def test_bad_idx_header(self):
        with open(self.prefix + ".idx", "r+b") as f:
            f.write(b"BADHEADER")
        self.assert_fails("idx_format")

    def test_missing_uuid(self):
        with open(self.prefix + ".uuids.txt") as f:
            lines = f.read().splitlines()
        with open(self.prefix + ".uuids.txt", "w") as f:
            f.write("\n".join(lines[:-1]) + "\n")
        self.assert_fails("uuids")

    def test_wrong_num_tokens(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        path = os.path.join(self.tmp, "pq", "low", "tokenized_00000_0000.parquet")
        table = pq.read_table(path)
        table = table.set_column(
            2, "num_tokens", pa.array([n + 1 for n in table["num_tokens"].to_pylist()], pa.int64())
        )
        pq.write_table(table, path)
        self.assert_fails("parquet_matches_bin")

    def test_wrong_manifest_counts(self):
        path = os.path.join(self.tmp, "idx", "manifests", "00000.json")
        with open(path) as f:
            manifest = json.load(f)
        manifest["buckets"]["low"]["tokens_written"] += 1
        with open(path, "w") as f:
            json.dump(manifest, f)
        self.assert_fails("manifest_counts")

    def test_forbidden_ids(self):
        tokens = np.fromfile(self.prefix + ".bin", dtype=np.uint16)
        self.assert_fails("forbidden_ids", forbidden_ids=[int(tokens[1])])

    def test_input_row_count(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        inp = os.path.join(self.tmp, "in")
        os.makedirs(inp)
        pq.write_table(pa.table({"uuid": ["x"] * (len(TEXTS) + 1)}), os.path.join(inp, "a.parquet"))
        self.assert_fails("input_rows", input_folder=inp)


@require_sentencepiece
@require_pyarrow
@require_yaml
class TestConfig(_TmpDirTest):
    def write_input(self, files: int = 2) -> str:
        import pyarrow as pa
        import pyarrow.parquet as pq

        inp = os.path.join(self.tmp, "in")
        os.makedirs(inp, exist_ok=True)
        rows = [(f"f{f}_{u}", t, q) for f in range(files) for u, t, q in TEXTS]
        per = len(TEXTS)
        for f in range(files):
            chunk = rows[f * per : (f + 1) * per]
            pq.write_table(
                pa.table({k: list(v) for k, v in zip(("uuid", "text", "quality_label"), zip(*chunk))}),
                os.path.join(inp, f"part{f}.parquet"),
            )
        return inp

    def write_config(self, **sections) -> str:
        import yaml

        config = {
            "input": {"path": self.write_input()},
            "output": {"idxbin": os.path.join(self.tmp, "idx"), "parquet": os.path.join(self.tmp, "pq")},
            "tokenizer": {"path": self.spm_model, "vocab_size": None},
            "sharding": {"target_shard_size": "1KB"},
            "run": {"tasks": 2, "workers": 1},
        }
        for section, values in sections.items():
            config.setdefault(section, {}).update(values)
        path = os.path.join(self.tmp, "config.yaml")
        with open(path, "w") as f:
            yaml.safe_dump(config, f)
        return path

    def test_full_run_and_resume(self):
        from datatrove.pipeline.tokens.megatron_config import build_executor, load_config

        config = load_config(self.write_config())
        build_executor(config).run()
        result = self.verify(input_folder=os.path.join(self.tmp, "in"))
        self.assertTrue(result["passed"], result["problems"])
        self.assertEqual(len(os.listdir(os.path.join(self.tmp, "idx", "manifests"))), 2)
        manifest = os.path.join(self.tmp, "idx", "manifests", "00000.json")
        before = os.path.getmtime(manifest)
        build_executor(config).run()  # completed tasks are skipped
        self.assertEqual(os.path.getmtime(manifest), before)

    def test_cli_check_and_run(self):
        from datatrove.pipeline.tokens.megatron_config import main

        path = self.write_config()
        self.assertEqual(main(["--config", path, "--check"]), 0)
        self.assertEqual(main(["--config", path, "--set", "run.tasks=1", "--node-rank", "0", "--node-count", "1"]), 0)
        self.assertTrue(self.verify()["passed"])
        self.assertEqual(main(["--config", path, "--set", "tokenizer.vocab_size=999", "--check"]), 2)

    def test_overrides(self):
        from datatrove.pipeline.tokens.megatron_config import load_config

        config = load_config(self.write_config(), ["run.tasks=8", "sharding.target_shard_size=16GiB", "input.limit=5"])
        self.assertEqual((config.run.tasks, config.sharding.target_shard_size, config.input.limit), (8, "16GiB", 5))

    def test_node_task_range(self):
        from datatrove.pipeline.tokens.megatron_config import ConfigError, node_task_range

        self.assertEqual([node_task_range(10, r, 4) for r in range(4)], [(0, 3), (3, 3), (6, 3), (9, 1)])
        self.assertEqual(node_task_range(2, 3, 4)[1], 0)
        with self.assertRaises(ConfigError):
            node_task_range(10, 4, 4)

    def test_invalid_configs(self):
        from datatrove.pipeline.tokens.megatron_config import ConfigError, load_config

        cases = {
            "unknown key": {"run": {"taskz": 2}},
            "unknown section": {"extra": {"a": 1}},
            "wrong type": {"run": {"tasks": "8"}},
            "bool for int": {"run": {"tasks": True}},
            "tasks < 1": {"run": {"tasks": 0}},
            "batch_size < 1": {"run": {"batch_size": 0}},
            "workers": {"run": {"workers": 0}},
            "min_tokens < 3": {"filter": {"min_tokens": 2}},
            "bad size": {"sharding": {"target_shard_size": "10XB"}},
            "negative size": {"sharding": {"target_shard_size": -1}},
            "rows per file": {"sharding": {"parquet_rows_per_file": 0}},
            "bos == eos": {"tokenizer": {"bos_id": 2, "eos_id": 2}},
            "bad backend": {"tokenizer": {"backend": "fast"}},
            "bad sha256": {"tokenizer": {"sha256": "abc"}},
            "missing tokenizer": {"tokenizer": {"path": "/nonexistent/tok.model"}},
            "missing input": {"input": {"path": "/nonexistent/input"}},
        }
        for name, sections in cases.items():
            with self.subTest(name), self.assertRaises(ConfigError):
                load_config(self.write_config(**sections))

    def test_missing_required_key_and_bad_files(self):
        import yaml

        from datatrove.pipeline.tokens.megatron_config import ConfigError, load_config

        path = os.path.join(self.tmp, "c.yaml")
        for content in (
            {"input": {"path": self.tmp}, "tokenizer": {"path": self.spm_model}},  # no output
            {"input": {}, "output": {"idxbin": "x"}, "tokenizer": {"path": self.spm_model}},  # no input.path
            [1, 2],
        ):
            with self.subTest(content=content):
                with open(path, "w") as f:
                    yaml.safe_dump(content, f)
                with self.assertRaises(ConfigError):
                    load_config(path)
        with open(path, "w") as f:
            f.write("input: [unclosed")
        with self.assertRaises(ConfigError):
            load_config(path)
        with self.assertRaises(ConfigError):
            load_config(os.path.join(self.tmp, "missing.yaml"))
        with self.assertRaises(ConfigError):
            load_config(self.write_config(), ["run.tasks"])


@unittest.skipUnless(os.environ.get("EKA_SPM_MODEL") and os.environ.get("EKA_HF_TOKENIZER"), "real EKA tokenizers")
@require_sentencepiece
@require_tokenizers
@require_pyarrow
class TestRealEkaTokenizers(_TmpDirTest):
    """Optional: both real tokenizers give valid int32 output, and no special token leaks from raw text.

    HF backend: none of the 485 added tokens may come out of raw text. SentencePiece backend: no control piece
    (BOS/EOS/PAD/unused controls). The ``.model`` stores ``<reserved_48>`` .. ``<reserved_399>`` as user-defined
    pieces, which SentencePiece always matches in text; the original pipeline did the same, so that is kept.
    """

    def test_both_backends(self):
        import sentencepiece as spm

        with open(os.environ["EKA_HF_TOKENIZER"]) as f:
            added = json.load(f)["added_tokens"]
        special_text = " ".join(f"x {t['content']} y" for t in added)
        rows = [*TEXTS, ("special", special_text, "high")]
        sp = spm.SentencePieceProcessor(model_file=os.environ["EKA_SPM_MODEL"])
        forbidden = {
            "spm": {i for i in range(sp.vocab_size()) if sp.is_control(i)},
            "hf": {t["id"] for t in added},
        }
        for name, path in (("spm", os.environ["EKA_SPM_MODEL"]), ("hf", os.environ["EKA_HF_TOKENIZER"])):
            with self.subTest(name):
                shutil.rmtree(self.tmp)
                os.makedirs(self.tmp)
                self.run_step(docs=_docs(rows), tokenizer_name_or_path=path, vocab_size=256000)
                self.assertEqual(self.manifest()["token_size"], 4)
                result = self.verify(forbidden_ids=forbidden[name])
                self.assertTrue(result["passed"], result["problems"])


@require_yaml
class TestExampleConfig(unittest.TestCase):
    def test_example_config_is_valid(self):
        from datatrove.pipeline.tokens.megatron_config import build_stage_executors, load_config

        path = os.path.join(
            os.path.dirname(__file__), "..", "..", "..", "examples", "megatron_tokenize", "config.yaml"
        )
        config = load_config(path, check_paths=False)
        self.assertEqual(config.tokenizer.backend, "auto")
        self.assertTrue(config.tokenizer.protect_special_tokens)
        self.assertEqual(
            (config.tokenizer.bos_id, config.tokenizer.eos_id, config.tokenizer.vocab_size), (1, 2, 256000)
        )
        self.assertEqual(
            (config.run.executor, config.slurm.partition, config.slurm.tokenize.cpus_per_task), ("slurm", "defq", 8)
        )
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        slurm = load_config(
            path,
            ["run.executor=slurm", "slurm.partition=defq", f"output.idxbin={tmp}/idx", "combine.enabled=true"],
            check_paths=False,
        )
        executors = build_stage_executors(slurm)  # builds the job arrays, submits nothing
        self.assertEqual(
            [e.job_name for e in executors],
            [f"megatron_{s}" for s in ("tokenize", "verify", "combine", "validate", "checks")],
        )
        self.assertEqual([e.cpus_per_task for e in executors], [8, 4, 4, 4, 1])
        self.assertIs(executors[1].depends, executors[0])


@require_sentencepiece
@require_pyarrow
class TestVerifierChunks(_TmpDirTest):
    """The verifier checks whole chunks of documents at once and falls back to per-document checks only for a chunk
    that has a problem: results must be exact also past the first chunk and where parquet files end mid-chunk."""

    N = 9000  # > 2 chunks of 4096 documents in one shard

    def setUp(self):
        super().setUp()
        rows = [(f"d{i}", ["the quick fox", "data model", "भारत एक देश"][i % 3], "high") for i in range(self.N)]
        self.run_step(docs=_docs(rows), target_shard_size=0, parquet_rows_per_file=3000)  # parquet ends mid-chunk
        self.prefix = os.path.join(self.tmp, "idx", "high", "00000_0000")

    def test_clean_large_shard(self):
        result = self.verify()
        self.assertTrue(result["passed"], result["problems"])
        self.assertEqual(result["checks"]["bos_eos"]["documents_checked"], self.N)

    def test_problem_in_a_later_chunk_is_reported_at_its_document(self):
        seqs, _ = _read_shard(self.prefix)
        tokens = np.fromfile(self.prefix + ".bin", dtype=np.uint16)
        start = sum(len(s) for s in seqs[:5000])
        tokens[start] = 9  # document 5000 (third chunk) loses its BOS
        tokens.tofile(self.prefix + ".bin")
        result = self.verify()
        self.assertEqual(result["checks"]["bos_eos"]["failures"], 1)
        self.assertTrue(result["checks"]["parquet_matches_bin"]["ok"])  # the parquet holds the tokens without BOS/EOS
        self.assertTrue(any("doc 5000: BOS/EOS wrong" in p for p in result["problems"]), result["problems"])
        self.assertEqual(result["checks"]["bos_eos"]["documents_checked"], self.N)

    def test_parquet_row_change_in_second_file(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        path = os.path.join(self.tmp, "pq", "high", "tokenized_00000_0001.parquet")
        table = pq.read_table(path)
        tokens = table["tokens"].to_pylist()
        tokens[10] = tokens[10][:-1] + [tokens[10][-1] + 1]
        pq.write_table(table.set_column(1, "tokens", pa.array(tokens, pa.list_(pa.int64()))), path)
        result = self.verify()
        self.assertEqual(result["checks"]["parquet_matches_bin"]["failures"], 1)
        self.assertTrue(
            any("doc 3010: .bin != [BOS]+parquet+[EOS]" in p for p in result["problems"]), result["problems"]
        )

    def test_parquet_rows_run_out_mid_chunk(self):
        import pyarrow.parquet as pq

        path = os.path.join(self.tmp, "pq", "high", "tokenized_00000_0002.parquet")
        pq.write_table(pq.read_table(path).slice(0, 5), path)  # rows 6005.. are gone
        result = self.verify()
        self.assertFalse(result["checks"]["parquet_matches_bin"]["ok"])
        self.assertTrue(any("doc 6005: no parquet row left" in p for p in result["problems"]), result["problems"])


@require_pyarrow
class TestParquetWriterBytes(unittest.TestCase):
    """The tokenized parquet built from numpy must be byte-identical to the one built from Python lists."""

    def write_both(self, rows: list[tuple[str, list[int]]], rows_per_file: int, row_group: int) -> tuple[dict, dict]:
        import pyarrow as pa
        import pyarrow.parquet as pq

        from datatrove.io import get_datafolder

        new_dir, old_dir = tempfile.mkdtemp(), tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, new_dir)
        self.addCleanup(shutil.rmtree, old_dir)
        writer = _ParquetBucketWriter(get_datafolder(new_dir), 0, rows_per_file, row_group)
        for uuid, tokens in rows:
            writer.write(uuid, tokens)
        writer.close()
        # the previous implementation: one pa.table from Python lists per row group, same file/row-group split
        schema = pa.schema([("uuid", pa.string()), ("tokens", pa.list_(pa.int64())), ("num_tokens", pa.int64())])
        for part, name in enumerate(sorted(os.listdir(new_dir))):
            meta = pq.ParquetFile(os.path.join(new_dir, name)).metadata
            groups = [meta.row_group(i).num_rows for i in range(meta.num_row_groups)]
            start = sum(
                pq.ParquetFile(os.path.join(new_dir, n)).metadata.num_rows for n in sorted(os.listdir(new_dir))[:part]
            )
            with pq.ParquetWriter(os.path.join(old_dir, name), schema, compression="zstd") as w:
                for g in groups:
                    chunk = rows[start : start + g]
                    start += g
                    table = pa.table(
                        {
                            "uuid": [u for u, _ in chunk],
                            "tokens": [t for _, t in chunk],
                            "num_tokens": [len(t) for _, t in chunk],
                        },
                        schema=schema,
                    )
                    w.write_table(table, row_group_size=row_group)

        def read(d):
            return {n: open(os.path.join(d, n), "rb").read() for n in sorted(os.listdir(d))}

        return read(new_dir), read(old_dir)

    def test_bytes_identical(self):
        rng = np.random.default_rng(5)
        rows = [(f"u{i}", rng.integers(0, 256000, rng.integers(1, 60)).tolist()) for i in range(2500)]
        for rows_per_file, row_group in ((10000, 2048), (700, 256), (1000, 1000), (3, 2)):
            with self.subTest(rows_per_file=rows_per_file, row_group=row_group):
                new, old = self.write_both(rows, rows_per_file, row_group)
                self.assertEqual(list(new), list(old))
                self.assertEqual(new, old)

    def test_lists_and_arrays_give_the_same_file(self):
        rows = [(f"u{i}", [1, 2, 3, i]) for i in range(10)]
        a, _ = self.write_both(rows, 100, 4)
        b, _ = self.write_both([(u, np.array(t, dtype=np.int32)) for u, t in rows], 100, 4)
        self.assertEqual(a, b)

    def test_huge_row_group_falls_back_to_lists(self):
        from unittest import mock

        rows = [(f"u{i}", list(range(i, i + 50))) for i in range(30)]
        with mock.patch("datatrove.pipeline.tokens.megatron_tokenizer._MAX_LIST_OFFSET", 100):
            new, old = self.write_both(rows, 1000, 1000)
        self.assertEqual(new, old)


class TestCompactIndexWriter(unittest.TestCase):
    """MegatronTokenizedFile keeps its index in arrays: the .bin/.idx bytes must be exactly the Megatron format."""

    @staticmethod
    def expected(docs: list[list[int]], token_size: int) -> tuple[bytes, bytes]:
        dtype = np.int32 if token_size == 4 else np.uint16
        binary = b"".join(np.array(d, dtype=dtype).tobytes() for d in docs)
        lengths = [len(d) for d in docs]
        pointers, pointer = [], 0
        for n in lengths:
            pointers.append(pointer)
            pointer += n * token_size
        idx = b"MMIDIDX\x00\x00" + struct.pack("<Q", 1) + struct.pack("<B", 4 if token_size == 4 else 8)
        idx += struct.pack("<Q", len(lengths)) + struct.pack("<Q", len(lengths) + 1)
        idx += np.array(lengths, np.int32).tobytes() + np.array(pointers, np.int64).tobytes()
        idx += np.arange(len(lengths) + 1, dtype=np.int64).tobytes()
        return binary, idx

    def test_bytes(self):
        from datatrove.pipeline.tokens.megatron_tokenizer import MegatronTokenizedFile

        rng = np.random.default_rng(7)
        for token_size, vocab in ((2, 60000), (4, 256000)):
            for n_docs in (0, 1, 5000):
                with self.subTest(token_size=token_size, n_docs=n_docs):
                    tmp = tempfile.mkdtemp()
                    self.addCleanup(shutil.rmtree, tmp)
                    docs = [rng.integers(0, vocab, rng.integers(1, 50)).tolist() for _ in range(n_docs)]
                    f = MegatronTokenizedFile(tmp, "x", token_size=token_size)
                    for d in docs:
                        f.write(d if n_docs % 2 else np.array(d))  # lists and arrays
                    self.assertEqual(len(f), sum(map(len, docs)))
                    f.close()
                    binary, idx = self.expected(docs, token_size)
                    with open(os.path.join(tmp, "x.bin"), "rb") as fb, open(os.path.join(tmp, "x.idx"), "rb") as fi:
                        self.assertEqual(fb.read(), binary)
                        self.assertEqual(fi.read(), idx)


@require_tokenizers
class TestHuggingFaceReleasedReference(_TmpDirTest):
    """keep_reference=False frees the original tokenizer: same encodings, vocab size and BOS/EOS ids."""

    def test_same_results(self):
        from datatrove.pipeline.tokens.megatron_tokenizer import _HuggingFaceBackend

        full = _HuggingFaceBackend(self.hf_tokenizer)
        lean = _HuggingFaceBackend(self.hf_tokenizer, keep_reference=False, lookup_tokens=("<BOS>", "<EOS>"))
        texts = [t for _, t, _ in TEXTS] + [SPECIAL_TEXT]
        self.assertEqual(lean.encode_batch(texts), full.encode_batch(texts))
        self.assertEqual(lean.vocab_size, full.vocab_size)
        self.assertEqual((lean.token_id("<BOS>"), lean.token_id("<EOS>")), (1, 2))
        self.assertIsNone(lean.reference)
        with self.assertRaises(KeyError):
            lean.token_id("<user>")

    @require_pyarrow
    def test_tokenizer_step_uses_the_lean_backend(self):
        step = MegatronTokenizer(
            os.path.join(self.tmp, "idx"), self.hf_tokenizer, bos_token="<BOS>", eos_token="<EOS>"
        )
        backend = step.load_tokenizer()
        self.assertIsNone(backend.reference)
        with self.assertRaisesRegex(ValueError, "BOS"):
            MegatronTokenizer(os.path.join(self.tmp, "idx"), self.hf_tokenizer, bos_token="<EOS>").load_tokenizer()
