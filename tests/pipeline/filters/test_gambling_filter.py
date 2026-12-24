import os
import unittest

from datatrove.data import Document
from datatrove.pipeline.filters import GamblingSpamFilter, PerLanguageFilter
from datatrove.pipeline.filters.gambling_filter import GAMBLING_TERMS, count_gambling_terms, gambling_pattern


ROOT = os.path.join(os.path.dirname(__file__), "../../..")
CONFIGS = os.path.join(ROOT, "scripts/configs/fineweb2_languages")


def doc(lang_script: str, text: str) -> Document:
    lang, script = lang_script.split("_")
    return Document(text=text, id="0", metadata={"language": lang, "language_script": script, "language_score": 1.0})


class TestGamblingSpamFilter(unittest.TestCase):
    def test_spam_pages_are_dropped(self):
        pages = {
            "ind_Latn": "Situs slot gacor hari ini! Main slot online di agen slot terpercaya, deposit pulsa tanpa potongan.",
            "tha_Thai": "สล็อตเว็บตรง แตกง่าย เครดิตฟรี บาคาร่าออนไลน์ สมัครเลย",
            "vie_Latn": "Nhà cái uy tín: cá cược bóng đá, nổ hũ và tài xỉu đổi thưởng.",
            "eng_Latn": "The best online casino with free spins and a no deposit bonus for every new player.",
            "cmn_Hani": "最好的娱乐城，百家乐、老虎机和真人视讯，立即注册。",
            "hin_Deva": "सट्टा किंग रिजल्ट, सट्टा मटका चार्ट और ऑनलाइन कैसीनो गेम।",
        }
        for lang, text in pages.items():
            self.assertEqual(GamblingSpamFilter(lang).filter(doc(lang, text)), (False, "gambling"), lang)

    def test_news_and_normal_pages_are_kept(self):
        # one or two mentions: news about gambling, or a word that is also common elsewhere
        news = {
            "eng_Latn": "The state passed a bill on sports betting. Lawmakers debated the bill for three days.",
            "tha_Thai": "รัฐบาลเสนอร่างกฎหมายคาสิโนเข้าสภา นักวิชาการมีความเห็นแตกต่างกัน",
            # Hindi crime news: the single words सट्टा and जुआ are not in the list, only spam phrases
            "hin_Deva": "पुलिस ने सट्टा खेलते हुए पांच लोगों को गिरफ्तार किया। जुआ खेलने वालों पर सट्टा कानून के तहत केस।",
            "ind_Latn": "Polisi menangkap bandar judi di Medan. Kasus judi ini sedang diselidiki.",
        }
        for lang, text in news.items():
            self.assertTrue(GamblingSpamFilter(lang).filter(doc(lang, text)), lang)

    def test_whole_words_in_latin_script(self):
        self.assertEqual(count_gambling_terms("togel togel togel", "ind_Latn"), 3)
        self.assertEqual(count_gambling_terms("togelan togelan togelan", "ind_Latn"), 0)
        self.assertEqual(count_gambling_terms("SLOT GACOR Slot Gacor", "ind_Latn"), 2)  # any case

    def test_languages_without_a_list_are_kept(self):
        self.assertIsNone(gambling_pattern("tam_Taml"))
        self.assertTrue(GamblingSpamFilter("tam_Taml").filter(doc("tam_Taml", "online casino " * 10)))

    def test_every_list_compiles_and_matches_its_terms(self):
        for lang, terms in GAMBLING_TERMS.items():
            for term in terms:
                self.assertEqual(count_gambling_terms(f" {term} ", lang), 1, (lang, term))

    def test_in_the_per_language_filters(self):
        spam = doc("ind_Latn", "Situs slot gacor, slot online, togel dan judi online terpercaya hari ini.")
        step = PerLanguageFilter(CONFIGS, adult_filter=True, gambling_filter=True)
        self.assertEqual([name for name, _ in step.get_filters("ind_Latn")][:2], ["adult", "gambling"])
        self.assertEqual(step.filter(spam), (False, "gambling"))
        # off by default
        self.assertNotIn("gambling", [name for name, _ in PerLanguageFilter(CONFIGS).get_filters("ind_Latn")])
        # a language without a list gets no gambling step
        self.assertNotIn("gambling", [name for name, _ in step.get_filters("tam_Taml")])
