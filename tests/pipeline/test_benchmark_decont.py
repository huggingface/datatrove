import json
import os
import tempfile
import unittest
import zipfile

import pyarrow as pa
import pyarrow.parquet as pq

from datatrove.data import Document
from datatrove.pipeline.decont.benchmark_decont import (
    BenchmarkDecontamination,
    BuildDecontIndex,
    benchmark_records,
    build_index,
    index_status,
    rebuild_index,
    text_hashes,
    tokenize,
)
from datatrove.pipeline.writers import JsonlWriter


HINDI_Q = "भारत के पहले राष्ट्रपति कौन थे और उनका जन्म किस राज्य में हुआ था यह प्रश्न इतिहास के अध्याय से लिया गया है"
ENGLISH_Q = (
    "Which of the following best explains why the boiling point of water decreases at higher altitudes "
    "where the atmospheric pressure on the surface of the liquid is lower"
)
FILLER = (
    "The city council met on Tuesday to discuss the new budget for road repairs and public parks. Several residents "
    "spoke about the need for better street lighting near the schools, and the mayor promised a report next month. "
)


def words(text):
    return [m.group() for m in tokenize(text)]


class TestTokenize(unittest.TestCase):
    def test_indic_words_stay_whole(self):
        # \w alone splits हिन्दी into ह न द (vowel signs and virama are not \w)
        self.assertEqual(words("हिन्दी भाषा में किताब"), ["हिन्दी", "भाषा", "में", "किताब"])
        self.assertEqual(words("தமிழ் செய்திகள்"), ["தமிழ்", "செய்திகள்"])
        self.assertEqual(words("ᱥᱟᱱᱛᱟᱲᱤ ᱯᱟᱹᱨᱥᱤ"), ["ᱥᱟᱱᱛᱟᱲᱤ", "ᱯᱟᱹᱨᱥᱤ"])

    def test_cjk_one_word_per_character(self):
        self.assertEqual(words("中文测试 abc"), ["中", "文", "测", "试", "abc"])

    def test_case_and_punctuation_do_not_matter(self):
        self.assertEqual(
            list(text_hashes(ENGLISH_Q, 13)), list(text_hashes(ENGLISH_Q.upper().replace(" ", " , "), 13))
        )

    def test_short_text_has_no_ngrams(self):
        self.assertEqual(len(text_hashes("only five words in here", 13)), 0)


class TestDecontamination(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        folder = self.tmp.name
        # lm-eval style parquet: template fields must not be indexed
        pq.write_table(
            pa.table(
                {
                    "question": [ENGLISH_Q],
                    "_task": ["science_qa"],
                    "doc_to_text": [FILLER],  # a template field: must not count as benchmark text
                }
            ),
            f"{folder}/science.parquet",
        )
        with open(f"{folder}/hindi.jsonl", "w") as f:  # JSON lines
            f.write(json.dumps({"question": HINDI_Q, "id": "1"}, ensure_ascii=False) + "\n")
        self.files = [("science", f"{folder}/science.parquet"), ("hindi_qa", f"{folder}/hindi.jsonl")]
        self.info = build_index(self.files, f"{folder}/index", n=13)

    def tearDown(self):
        self.tmp.cleanup()

    def step(self, **kwargs):
        return BenchmarkDecontamination(f"{self.tmp.name}/index", **kwargs)

    def test_index(self):
        self.assertEqual(self.info["benchmarks"], ["hindi_qa", "science"])
        self.assertEqual(self.info["per_benchmark"]["science"]["records"], 1)
        self.assertGreater(self.info["ngrams"], 0)

    def test_clean_page_is_kept(self):
        doc = Document(text=FILLER * 3, id="a")
        self.assertEqual(self.step().decontaminate(doc)[0], "keep")
        self.assertEqual(doc.text, FILLER * 3)

    def test_template_fields_are_not_indexed(self):
        self.assertEqual(self.step().decontaminate(Document(text=FILLER * 3, id="a"))[0], "keep")

    def test_benchmark_question_is_cut(self):
        doc = Document(text=FILLER * 3 + ENGLISH_Q + ". " + FILLER * 3, id="a")
        action, record, benchmarks = self.step().decontaminate(doc)
        self.assertEqual(action, "cut")
        self.assertEqual(benchmarks, ["science"])
        self.assertNotIn("boiling point", doc.text)
        self.assertIn("boiling point", record.text)
        self.assertIn("city council", doc.text)

    def test_hindi_question_is_cut(self):
        filler = "दिल्ली में आज मौसम साफ रहेगा और शाम को हल्की बारिश हो सकती है, लोग सावधान रहें। " * 6
        doc = Document(text=filler + HINDI_Q + "। " + filler, id="a")
        action, _, benchmarks = self.step().decontaminate(doc)
        self.assertEqual((action, benchmarks), ("cut", ["hindi_qa"]))
        self.assertNotIn("राष्ट्रपति", doc.text)

    def test_mostly_benchmark_page_is_dropped(self):
        doc = Document(text="Question: " + ENGLISH_Q + "? Answer: lower pressure.", id="a")
        self.assertEqual(self.step().decontaminate(doc)[0], "drop")

    def test_run_writes_removed_and_counts(self):
        docs = [
            Document(text=FILLER * 3, id="clean"),
            Document(text=FILLER * 3 + ENGLISH_Q + ". " + FILLER * 3, id="cut"),
            Document(text=ENGLISH_Q, id="drop"),
        ]
        removed = f"{self.tmp.name}/removed"
        step = self.step(removed_writer=JsonlWriter(removed, output_filename="${rank}.jsonl", compression=None))
        out = list(step.run(iter(docs)))
        self.assertEqual([d.id for d in out], ["clean", "cut"])
        self.assertEqual(step.stats["cut"].total, 1)
        self.assertEqual(step.stats["dropped"].total, 1)
        with open(os.path.join(removed, "00000.jsonl")) as f:
            records = [json.loads(line) for line in f]
        self.assertEqual({r["id"]: r["metadata"]["decontam_action"] for r in records}, {"cut": "cut", "drop": "drop"})
        # pages that go on keep the same metadata as clean pages (one parquet schema)
        self.assertEqual(out[0].metadata.keys(), out[1].metadata.keys())

    def test_only_the_marked_column(self):
        """eval-team files name the benchmark field of each row in column_decontaminate: only that one is indexed"""
        path = f"{self.tmp.name}/marked.parquet"
        pq.write_table(
            pa.table({"question": [ENGLISH_Q], "context": [FILLER * 2], "column_decontaminate": ["question"]}), path
        )
        build_index([("marked", path)], f"{self.tmp.name}/marked", n=13)
        step = BenchmarkDecontamination(f"{self.tmp.name}/marked")
        self.assertEqual(step.decontaminate(Document(text=FILLER * 3, id="a"))[0], "keep")
        self.assertEqual(step.decontaminate(Document(text=ENGLISH_Q, id="b"))[0], "drop")

    def test_zip_and_json_list(self):
        path = f"{self.tmp.name}/b.zip"
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("x/test.json", json.dumps({"data": [{"input": "a"}, {"input": "b"}]}))
        self.assertEqual(len(list(benchmark_records(path))), 2)

    def test_arrow(self):
        """datasets save_to_disk writes arrow stream files (e.g. IndicMMLU-Pro); plain arrow files are read too."""
        import pyarrow.ipc as ipc

        table = pa.table({"question": [ENGLISH_Q, "b"]})
        for name, writer in (("stream", ipc.new_stream), ("file", ipc.new_file)):
            path = f"{self.tmp.name}/{name}.arrow"
            with writer(path, table.schema) as w:
                w.write_table(table)
            self.assertEqual([r["question"] for r in benchmark_records(path)], [ENGLISH_Q, "b"])


class TestIndexStatus(unittest.TestCase):
    """The pipeline builds the index itself when it is missing or out of date."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.bench = f"{self.tmp.name}/bench"
        self.index = f"{self.tmp.name}/index"
        self.benchmarks = [{"path": self.bench, "name_by": "folder"}]
        self.add("QA", "test.jsonl", ENGLISH_Q)

    def add(self, benchmark, name, text):
        os.makedirs(f"{self.bench}/{benchmark}", exist_ok=True)
        with open(f"{self.bench}/{benchmark}/{name}", "w") as f:
            f.write(json.dumps({"question": text}) + "\n")

    def test_missing_ok_stale(self):
        self.assertEqual(index_status(self.benchmarks, self.index)[0], "missing")
        rebuild_index(self.benchmarks, self.index)
        self.assertEqual(index_status(self.benchmarks, self.index)[0], "ok")
        self.add("QA-IN", "test.jsonl", HINDI_Q)  # a new benchmark
        status, reason = index_status(self.benchmarks, self.index)
        self.assertEqual(status, "stale", reason)
        self.assertEqual(index_status(self.benchmarks, self.index, max_count=5)[0], "stale")  # other settings

    def test_missing_benchmark_folder(self):
        with self.assertRaises(FileNotFoundError):
            index_status([{"path": f"{self.tmp.name}/nothing"}], self.index)

    def test_old_index_without_fingerprint(self):
        # an index built before fingerprints were recorded: stale when its benchmark names differ (IndicMMLU-Pro)
        build_index([("QA", f"{self.bench}/QA/test.jsonl")], self.index)
        with open(f"{self.index}/index.json") as f:
            info = json.load(f)
        del info["sources_fingerprint"]
        with open(f"{self.index}/index.json", "w") as f:
            json.dump(info, f)
        self.assertEqual(index_status(self.benchmarks, self.index)[0], "ok")
        self.add("IndicMMLU-Pro", "test.jsonl", HINDI_Q)
        status, reason = index_status(self.benchmarks, self.index)
        self.assertEqual(status, "stale")
        self.assertIn("IndicMMLU-Pro", reason)

    def test_rebuild_swaps_and_keeps_previous(self):
        rebuild_index(self.benchmarks, self.index)
        self.add("QA-IN", "test.jsonl", HINDI_Q)
        rebuild_index(self.benchmarks, self.index)
        with open(f"{self.index}/index.json") as f:
            self.assertEqual(json.load(f)["benchmarks"], ["QA", "QA-IN"])
        with open(f"{self.index}.previous/index.json") as f:
            self.assertEqual(json.load(f)["benchmarks"], ["QA"])
        self.assertEqual([n for n in os.listdir(self.tmp.name) if "building" in n], [])  # no leftovers

    def test_build_step(self):
        step = BuildDecontIndex(self.benchmarks, self.index)
        list(step.run())
        self.assertEqual(index_status(self.benchmarks, self.index)[0], "ok")
        decont = BenchmarkDecontamination(self.index)
        self.assertEqual(decont.decontaminate(Document(text=ENGLISH_Q, id="a"))[0], "drop")
        built = os.path.getmtime(f"{self.index}/hashes.npy")
        list(step.run())  # up to date: not built again
        self.assertEqual(os.path.getmtime(f"{self.index}/hashes.npy"), built)


if __name__ == "__main__":
    unittest.main()
