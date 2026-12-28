"""End to end: two small WARC files through every job of scripts/nl_filter/filter_nl_multilingual.py (decontamination
index, filter, dedup of each language), run one after the other on this machine instead of Slurm, then the batch
report. Checks what each step should drop or change, and the final pages.

Needs the GlotLID model in the Hugging Face cache (downloaded once, see docs/eka_how_to_run.md): skipped without it.
"""

import importlib.util
import io
import json
import os
import shutil
import tempfile
import unittest

import pyarrow.parquet as pq
import yaml

from datatrove.executor import LocalPipelineExecutor


ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
SCRIPTS = os.path.join(ROOT, "scripts/nl_filter")
CONFIGS = os.path.join(ROOT, "scripts/configs")


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, os.path.join(SCRIPTS, f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


LIBRARY = """The city library opened its doors in 1921, after the town council agreed to turn the old grain market \
into a reading room. For the first ten years it held fewer than two thousand books, most of them given by families \
who lived nearby.

In the years after the war the collection grew quickly. The library added a children's room, a newspaper archive \
and a small hall where local groups could meet in the evenings. Teachers brought their classes every week, and many \
older residents still remember the long wooden tables and the smell of the old shelves.

Today the building has been repaired and extended. It now lends more than forty thousand books each year, and its \
staff run reading clubs, language classes and help desks for people who want to learn how to use a computer. The \
council has promised to keep the library open on Sundays for at least another five years."""

RAIN = """Farmers in the valley have waited for the rains since the start of June, and many of them planted their \
seeds late this year. The weather office said that the monsoon reached the coast a week later than usual.

Rice and millet need steady water in the first weeks after planting. When the rain comes late, the young plants \
grow slowly and the harvest is smaller. Some families have started to dig small ponds to store water for the dry \
months, and the village council has asked the state for help with new wells.

The question of how the ancient traders crossed the great northern desert with their camels and their heavy loads \
of salt and cloth has puzzled historians for many years and remains open today.

Officials expect normal rain for the rest of the season, but they have asked farmers to choose seeds that need less \
water and to share their wells with their neighbours."""

BAKERY = """The bakery on Station Road has been run by the same family for three generations. Every morning the ovens \
are lit before five o'clock, and the first loaves are on the shelves when the shop opens at seven.

Their bread is made with flour from a mill in the next district, and the recipe for the sweet buns has not changed \
since the shop opened. On weekends there is often a queue outside the door, and the cakes are usually sold out \
before noon.

Orders for weddings and birthdays can be placed by phone on +91 98765 43210 or by writing to \
orders@example-bakery.in, and the family asks customers to order at least two days in advance during the festival \
season."""

# an older, shorter version of the same page (same URL): URL dedup keeps the longer one. 5 sentences, for the C4 rule
SHORT_BAKERY = "\n\n".join(BAKERY.split("\n\n")[:2]) + "\n\nThe shop is closed on Mondays and on public holidays."

HINDI = """गाँव के सरकारी स्कूल में इस साल पहली बार कंप्यूटर की कक्षा शुरू हुई है। स्कूल के प्रधानाचार्य ने बताया कि \
पंचायत की मदद से दस नए कंप्यूटर खरीदे गए हैं और बच्चों को हर हफ्ते दो दिन इनका इस्तेमाल सिखाया जाता है।

पहले बच्चों को कंप्यूटर देखने के लिए पास के शहर जाना पड़ता था। अब वे अपने ही स्कूल में टाइप करना, चित्र बनाना और \
इंटरनेट पर जानकारी खोजना सीख रहे हैं। कई अभिभावक भी शाम को आकर कक्षा में बैठते हैं और अपने बच्चों के साथ नई चीज़ें \
सीखते हैं।

शिक्षकों का कहना है कि बच्चों की हाज़िरी पहले से बेहतर हुई है और वे पढ़ाई में भी ज़्यादा रुचि लेने लगे हैं। पंचायत ने \
अगले साल एक पुस्तकालय खोलने की योजना भी बनाई है, ताकि गाँव के लोग किताबें पढ़ सकें और बच्चों को पढ़ने की आदत लगे।"""

SPAM = """Best online casino 2024: play slot games and live casino with a big welcome bonus. Our online slots pay out \
every day, and the poker online rooms are open all night.

Join the betting site now, read our betting tips and get free spins on the jackpot slots. Online gambling has never \
been easier: deposit in one minute and play casino games on your phone."""

# the benchmark passage (also in the middle of RAIN, so that page is cut, not dropped)
BENCHMARK = (
    "The question of how the ancient traders crossed the great northern desert with their camels and their heavy loads"
    " of salt and cloth has puzzled historians for many years and remains open today."
)


def html(title: str, text: str) -> str:
    paragraphs = "".join(f"<p>{p}</p>" for p in text.split("\n\n"))
    body = f"<article><h1>{title}</h1>{paragraphs}</article>"
    return f"<html><head><title>{title}</title></head><body>{body}</body></html>"


def write_warc(path: str, pages: list[tuple[str, str]]) -> None:
    from warcio.statusandheaders import StatusAndHeaders
    from warcio.warcwriter import WARCWriter

    with open(path, "wb") as f:
        writer = WARCWriter(f, gzip=True)
        for url, body in pages:
            headers = StatusAndHeaders("200 OK", [("Content-Type", "text/html; charset=utf-8")], protocol="HTTP/1.1")
            record = writer.create_warc_record(
                url, "response", payload=io.BytesIO(body.encode()), http_headers=headers
            )
            writer.write_record(record)


@unittest.skipUnless(os.path.isfile(load("pipeline_ops").glotlid_path()), "GlotLID model not downloaded")
class TestEndToEnd(unittest.TestCase):
    def setUp(self):
        self.script, self.ops = load("filter_nl_multilingual"), load("pipeline_ops")
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        raw = f"{self.tmp}/data/raw/cc"
        os.makedirs(raw)
        near = LIBRARY.replace("more than forty thousand books", "about forty-two thousand books")
        write_warc(
            f"{raw}/a.warc.gz",
            [
                ("https://news.example.org/library", html("The city library", LIBRARY)),
                ("https://farm.example.org/rain", html("Late rains", RAIN)),
                ("https://shop.example.org/bakery", html("The bakery", BAKERY)),
                ("https://hindi.example.org/school", html("स्कूल", HINDI)),
                ("https://best-casino.example.com/bonus", html("Casino", SPAM)),
            ],
        )
        write_warc(
            f"{raw}/b.warc.gz",
            [
                ("https://mirror.example.net/library-copy", html("The city library", LIBRARY)),  # same text
                ("https://other.example.net/library", html("The city library", near)),  # near-duplicate
                ("https://shop.example.org/bakery", html("Bakery", SHORT_BAKERY)),  # same URL, shorter
                ("https://www.pornhub.com/video", html("x", LIBRARY)),  # blocked site
            ],
        )
        bench = f"{self.tmp}/benchmarks/QA"
        os.makedirs(bench)
        with open(f"{bench}/test.jsonl", "w") as f:
            f.write(json.dumps({"question": BENCHMARK}) + "\n")

        with open(f"{CONFIGS}/filter_nl_multilingual.yaml") as f:
            config = yaml.safe_load(f)
        config["input"] = {"root": f"{self.tmp}/data", "source": "cc", "type": "web", "glob": "*.warc.gz", "limit": -1}
        config.update(
            output=f"{self.tmp}/out",
            run_name="e2e",
            languages=["eng_Latn", "hin_Deva"],
            language_configs=f"{CONFIGS}/fineweb2_languages",
            language_overrides=f"{CONFIGS}/indic_overrides",
        )
        config["decontamination"].update(
            enabled=True,
            download=False,
            index=f"{self.tmp}/decontam_index",
            benchmarks=[{"path": f"{self.tmp}/benchmarks", "name_by": "folder"}],
        )
        config["dedup"].update(tasks={"default": 2}, exact_finder_tasks=1, tasks_per_bucket=1)
        config["slurm"].update(tasks=2, venv_path=f"{self.tmp}/venv/bin/activate", sbatch_args={}, avoid_nodes=[])
        self.config = config

    def run_batch(self) -> None:
        """every job, in the order Slurm would run them, on this machine"""
        for slurm_job in self.script.build_executors(self.config, build_index=True):
            LocalPipelineExecutor(
                pipeline=slurm_job.pipeline,
                tasks=slurm_job.tasks,
                workers=1,
                logging_dir=slurm_job.logging_dir.path,
            ).run()

    def removed(self, reason: str, language: str) -> int:
        folder = f"{self.tmp}/out/removed/cc/e2e/{reason}/{language}"
        return self.ops._jsonl_lines(folder) if os.path.isdir(folder) else 0

    def test_whole_batch(self):
        self.run_batch()
        removed = f"{self.tmp}/out/removed/cc/e2e"
        dropped = {  # shown when an assertion fails
            f"{reason}/{lang}": self.removed(reason, lang)
            for reason in os.listdir(removed)
            for lang in os.listdir(f"{removed}/{reason}")
        }
        out = f"{self.tmp}/out/doc_extractor/cc"
        pages = {}
        for language in ("eng_Latn", "hin_Deva"):
            folder = f"{out}/{language}/e2e"
            for name in sorted(os.listdir(folder)):
                for row in pq.read_table(f"{folder}/{name}").to_pylist():
                    pages[row["metadata"]["url"]] = (language, row["text"])

        # stage 1: blocked site and gambling spam dropped, articles kept in their language
        self.assertNotIn("https://www.pornhub.com/video", pages)
        self.assertEqual(self.removed("gambling", "eng_Latn"), 1)
        self.assertEqual(pages["https://hindi.example.org/school"][0], "hin_Deva")
        # stage 2: one page per duplicate group
        self.assertEqual(self.removed("url_dedup", "eng_Latn"), 1, dropped)  # the shorter bakery page
        self.assertEqual(self.removed("exact_dedup", "eng_Latn"), 1)  # the mirror
        self.assertEqual(self.removed("near_dedup", "eng_Latn"), 1)  # the edited copy
        library = [url for url in pages if "library" in url]
        self.assertEqual(len(library), 1, library)
        # decontamination: the benchmark sentence is cut out, the rest of the page stays
        rain = pages["https://farm.example.org/rain"][1]
        self.assertNotIn("ancient traders", rain)
        self.assertIn("Farmers in the valley", rain)
        # pii: phone and email masked, the longer bakery page kept
        bakery = pages["https://shop.example.org/bakery"][1]
        self.assertIn("+91 00000 00000", bakery)
        self.assertNotIn("orders@example-bakery.in", bakery)
        self.assertIn("sweet buns", bakery)
        self.assertEqual(len(pages), 4)  # library, rain, bakery, school

        # the report: same numbers, from the job stats
        report, summary = self.ops.build_report(self.config, "cmd")
        self.assertEqual(summary["final"], 4)
        self.assertEqual(summary["status"], "complete")
        self.assertEqual(
            [summary[k] for k in ("url_dedup_removed", "exact_dedup_removed", "near_dedup_removed")], [1, 1, 1]
        )
        self.assertIn("| hin_Deva | 1 |", report)
