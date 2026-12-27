import os
import shutil
import tempfile
import unittest

import yaml

from datatrove.data import Document
from datatrove.pipeline.filters import AdultContentFilter, GopherQualityFilter, PerLanguageFilter
from datatrove.pipeline.filters.adult_filter import url_is_adult

from ...utils import require_nltk


ROOT = os.path.join(os.path.dirname(__file__), "../../..")
CONFIGS = os.path.join(ROOT, "scripts/configs/fineweb2_languages")
OVERRIDES = os.path.join(ROOT, "scripts/configs/indic_overrides")


def doc(lang_script: str, text: str, score: float = 1.0, url: str = "https://example.com/a") -> Document:
    lang, script = lang_script.split("_")
    metadata = {"language": lang, "language_script": script, "language_score": score, "url": url}
    return Document(text=text, id="1", metadata=metadata)


class TestAdultContentFilter(unittest.TestCase):
    def test_adult_urls(self):
        for url in ("https://xnxx111.foundation/gu/", "https://pornone.top/gu/", "https://camsoda.sex/ur/"):
            self.assertTrue(url_is_adult(url), url)
        for url in ("https://www.essexlive.news/a", "https://sussex.ac.uk/", "https://news.example.com/sexton-wins"):
            self.assertFalse(url_is_adult(url), url)

    def test_sex_story_and_video_sites(self):
        step = AdultContentFilter()
        # site names of sex story and video sites, and "sex" glued to a number or video word in the host
        for url in (
            "https://banglachoti.live/a/",
            "https://kambikathakal.org/b/",
            "https://www.tamilsexstories.app/c/",
            "https://phimsex8k.pro/d/",
            "https://sex1996.net/video/1/",
            "https://sexnhanh.ca/watch/x",
        ):
            self.assertEqual(step.filter(doc("ben_Beng", "গল্প", url=url)), (False, "adult_url"), url)
        # any other host with "sex" needs two adult words in the text
        self.assertTrue(step.filter(doc("eng_Latn", "Tree stump removal.", url="https://sexytrees.com/a")))
        self.assertTrue(step.filter(doc("eng_Latn", "Sensex fell 300 points.", url="https://sensex.example.in/a")))
        self.assertEqual(
            step.filter(doc("eng_Latn", "porn and porn", url="https://sexgaitay.com/a")), (False, "adult_url")
        )
        # sex story words (Bengali, Vietnamese)
        self.assertEqual(step.filter(doc("ben_Beng", "গুদে বাঁড়া চুদতে")), (False, "adult_words"))
        self.assertEqual(step.filter(doc("vie_Latn", "địt lồn cặc")), (False, "adult_words"))

    def test_languages_without_spaces(self):
        step = AdultContentFilter()
        self.assertEqual(step.filter(doc("cmn_Hani", "女优无码成人视频，做爱。")), (False, "adult_words"))
        self.assertEqual(step.filter(doc("tha_Thai", "หนังโป๊ คลิปโป๊ เย็ด")), (False, "adult_words"))
        # news about the porn industry uses 色情 (not a word of the list); a few hits in a long text are kept
        self.assertTrue(step.filter(doc("cmn_Hani", "美国色情产业新闻。色情网站被关闭。")))
        self.assertTrue(step.filter(doc("cmn_Hani", "女优" * 3 + "这是一篇很长的电影新闻。" * 1000)))

    def test_adult_words(self):
        step = AdultContentFilter()
        self.assertEqual(step.filter(doc("guj_Gujr", "સેક્સ વીડિયો સેક્સ સેક્સ")), (False, "adult_words"))
        self.assertEqual(step.filter(doc("hin_Deva", "x", url="https://pornone.top/hi/")), (False, "adult_url"))
        # whole words only: लंड is not matched in नेदरलंड (Netherlands)
        self.assertTrue(step.filter(doc("mar_Deva", "नेदरलंड नेदरलंड नेदरलंड संघाने सामना जिंकला.")))
        # "sex" alone in the URL is not enough: news and shop pages use it
        self.assertTrue(
            step.filter(doc("eng_Latn", "Thousands marched in Paris.", url="https://a.com/same-sex-marriage"))
        )
        self.assertTrue(step.filter(doc("eng_Latn", "Bracelets for all.", url="https://shop.in/uni-sex-jewellery")))
        self.assertEqual(
            step.filter(doc("eng_Latn", "Watch porn videos.", url="https://a.com/sex-chat")), (False, "adult_url")
        )
        self.assertEqual(
            step.filter(doc("eng_Latn", "Book now.", url="https://a.com/escorts/x")), (False, "adult_url")
        )
        # a few mentions in a long article are kept (min_ratio)
        article = "सेक्स शिक्षा पर लेख। " * 3 + "स्वास्थ्य और जानकारी के बारे में बात। " * 200
        self.assertTrue(step.filter(doc("hin_Deva", article)))


class TestGopherAlphaPunctuation(unittest.TestCase):
    # 60 words with letters and 40 punctuation "words": 0.6 of the words have a letter, 1.0 without the punctuation
    TEXT = " ".join(["word", "text", "here", ",", "."] * 20)

    def test_punctuation_ignored_only_when_asked(self):
        def gopher(ignore: bool) -> GopherQualityFilter:
            return GopherQualityFilter(
                min_doc_words=None,
                min_avg_word_length=None,
                max_avg_word_length=None,
                max_symbol_word_ratio=None,
                min_stop_words=None,
                max_non_alpha_words_ratio=0.8,
                alpha_ignore_punctuation=ignore,
            )

        page = Document(text=self.TEXT, id="1")
        self.assertEqual(gopher(False).filter(page), (False, "gopher_below_alpha_threshold"))
        self.assertTrue(gopher(True).filter(page))
        # numbers still count as words without letters
        numbers = Document(text=" ".join(["word", "2023", "15", "40"] * 25), id="1")
        self.assertEqual(gopher(True).filter(numbers), (False, "gopher_below_alpha_threshold"))


@require_nltk
class TestIndicOverrides(unittest.TestCase):
    def test_overrides_replace_only_their_keys(self):
        with open(f"{CONFIGS}/hin_Deva.yml") as f:
            base = yaml.safe_load(f)
        filters = dict(PerLanguageFilter(CONFIGS, override_folder=OVERRIDES).get_filters("hin_Deva"))
        self.assertEqual(filters["language_score"].filter_function(doc("hin_Deva", "x", score=0.55)), True)
        self.assertTrue(filters["gopher_qual"].alpha_ignore_punctuation)
        self.assertEqual(filters["gopher_rep"].dup_line_frac, base["dup_line_frac"])  # not overridden
        # without the overrides: FineWeb-2 values
        plain = dict(PerLanguageFilter(CONFIGS).get_filters("hin_Deva"))
        self.assertFalse(plain["language_score"].filter_function(doc("hin_Deva", "x", score=0.55)))
        self.assertFalse(plain["gopher_qual"].alpha_ignore_punctuation)

    def test_telugu_stopwords_and_min_stop_words(self):
        tel = dict(PerLanguageFilter(CONFIGS, override_folder=OVERRIDES).get_filters("tel_Telu"))["gopher_qual"]
        self.assertIn("మరియు", tel.stop_words)
        self.assertNotIn("గ్రామం", tel.stop_words)  # "village": from village articles, not a common word
        tam = dict(PerLanguageFilter(CONFIGS, override_folder=OVERRIDES).get_filters("tam_Taml"))["gopher_qual"]
        self.assertEqual(tam.min_stop_words, 1)

    def test_every_override_is_a_known_language_and_key(self):
        known = {"alpha_ignore_punctuation", "min_stop_words"}
        for name in os.listdir(OVERRIDES):
            if not name.endswith(".yml"):
                continue
            self.assertTrue(os.path.isfile(f"{CONFIGS}/{name}"), name)
            with open(f"{CONFIGS}/{name}") as f:
                known_keys = known | set(yaml.safe_load(f))
            with open(f"{OVERRIDES}/{name}") as f:
                self.assertLessEqual(set(yaml.safe_load(f)), known_keys, name)

    def test_missing_override_folder_fails(self):
        with self.assertRaises(FileNotFoundError):
            PerLanguageFilter(CONFIGS, override_folder="/no/such/folder")

    def test_adult_and_script_rules(self):
        step = PerLanguageFilter(CONFIGS, adult_filter=True, min_script_share=0.5)
        self.assertEqual(step.get_filters("hin_Deva")[0][0], "adult")
        self.assertEqual(step.filter(doc("hin_Deva", "月曜日 火曜日 水曜日 木曜日 金曜日")), (False, "wrong_script"))
        self.assertEqual(step.filter(doc("hin_Deva", "हिन्दी", url="https://xnxx111.foundation/hi/")), (False, "adult"))
        # off by default: the same pages go on to the FineWeb-2 rules
        self.assertNotIn(PerLanguageFilter(CONFIGS).filter(doc("hin_Deva", "月曜日 火曜日"))[1], ("wrong_script",))


class TestPipelineConfig(unittest.TestCase):
    def test_config_paths_are_resolved(self):
        import importlib.util

        script = os.path.join(ROOT, "scripts/nl_filter/filter_nl_multilingual.py")
        spec = importlib.util.spec_from_file_location("filter_nl_multilingual", script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        path = os.path.join(tmp, "c.yaml")
        with open(path, "w") as f:
            yaml.safe_dump({"language_configs": "langs", "language_overrides": "over"}, f)
        config = module.load_config(path)
        self.assertEqual(config["language_overrides"], os.path.join(tmp, "over"))
        main = module.load_config(os.path.join(ROOT, "scripts/configs/filter_nl_multilingual.yaml"))
        self.assertTrue(os.path.isdir(main["language_overrides"]))


class TestLinePunctTrailingSpace(unittest.TestCase):
    def test_line_ending_with_space_after_full_stop(self):
        """Plain-text sources (e.g. Sangraha) end lines with "। ": the full stop still counts."""
        from datatrove.pipeline.filters import FineWebQualityFilter

        step = FineWebQualityFilter(line_punct_thr=0.5, short_line_thr=999, char_duplicates_ratio=1, new_line_ratio=1)
        text = "\n".join(["पटना मे आइ बहुत लोक सब एकत्रित भेल अछि। "] * 4)
        self.assertTrue(step.filter(Document(text=text, id="1")))
        no_stop = "\n".join(["पटना मे आइ बहुत लोक सब एकत्रित भेल अछि "] * 4)
        self.assertEqual(step.filter(Document(text=no_stop, id="1")), (False, "line_punct_ratio"))


@require_nltk
class TestRenamedAndNormalPagesInOneFile(unittest.TestCase):
    def test_same_metadata_fields(self):
        """Renamed (anp_Deva -> hin_Deva) and normal Hindi pages go to the same parquet file: same fields needed."""
        from datatrove.pipeline.readers import ParquetReader
        from datatrove.pipeline.writers import ParquetWriter

        step = PerLanguageFilter(CONFIGS, language_aliases={"anp_Deva": "hin_Deva"})
        pages = [doc("hin_Deva", "x"), doc("anp_Deva", "x")]
        for page in pages:
            step.filter(page)  # dropped (short text), but the metadata is set before the rules run
        self.assertEqual([p.metadata["glotlid_language"] for p in pages], ["hin_Deva", "anp_Deva"])
        self.assertEqual(set(pages[0].metadata), set(pages[1].metadata))
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        with ParquetWriter(tmp, output_filename="out.parquet", batch_size=1) as writer:
            for i, page in enumerate(pages):
                page.id = str(i)
                writer.write(page, rank=0)
        self.assertEqual(len(list(ParquetReader(tmp).run())), 2)
