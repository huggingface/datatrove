import os
import unittest

from datatrove.data import Document
from datatrove.pipeline.filters import GamblingSpamFilter, PerLanguageFilter
from datatrove.pipeline.filters.gambling_filter import BRAND_TERMS, GAMBLING_TERMS, count_gambling_terms, gambling_host


ROOT = os.path.join(os.path.dirname(__file__), "../../..")
CONFIGS = os.path.join(ROOT, "scripts/configs/fineweb2_languages")


def doc(lang_script: str, text: str, url: str = "https://example.com/a") -> Document:
    lang, script = lang_script.split("_")
    metadata = {"language": lang, "language_script": script, "language_score": 1.0, "url": url}
    return Document(text=text, id="0", metadata=metadata)


class TestGamblingSpamFilter(unittest.TestCase):
    def test_spam_pages_are_dropped(self):
        pages = {
            "ind_Latn": "Situs slot gacor hari ini! Main slot online di agen slot terpercaya, deposit pulsa tanpa potongan.",
            "tha_Thai": "สล็อตเว็บตรง แตกง่าย เครดิตฟรี บาคาร่าออนไลน์ สมัครเลย",
            "vie_Latn": "Nhà cái uy tín: cá cược bóng đá, nổ hũ và tài xỉu đổi thưởng.",
            "eng_Latn": "The best online casino with free spins and a no deposit bonus for every new player.",
            "cmn_Hani": "最好的娱乐城，百家乐、老虎机和真人视讯，立即注册。",
            "hin_Deva": "सट्टा किंग रिजल्ट, सट्टा मटका चार्ट और ऑनलाइन कैसीनो गेम।",
            "uzn_Latn": "Onlayn kazinolar va bukmeker idoralari: kazino bonuslari, frispinlar.",
            "kaz_Cyrl": "Ең жақсы онлайн казино, букмекер кеңсесі және фриспиндер.",
            "ben_Beng": "Mostbet বাংলাদেশে অনলাইন ক্যাসিনো এবং ক্রিকেট বেটিং সাইট।",
            # betting brands count in every language, also without a list
            "tam_Taml": "1xbet தமிழ் 1xbet பதிவு 1xbet போனஸ்",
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
            # Uzbek: stavka is an interest rate; Bengali: news about the casino raids
            "uzn_Latn": "Markaziy bank asosiy stavkani 13,5 foizda saqladi. Stavka o'zgarmadi, stavkalar barqaror.",
            "ben_Beng": "ক্যাসিনো কাণ্ডে গ্রেপ্তার। ক্যাসিনো ব্যবসায়ী সম্রাট। ক্যাসিনো মামলা চলছে।",
            "hin_Deva ": "परीक्षा का स्लॉट बुक करें। स्लॉट चुनें। स्लॉट की तारीख बदलें।",
        }
        for lang, text in news.items():
            self.assertTrue(GamblingSpamFilter(lang.strip()).filter(doc(lang.strip(), text)), lang)

    def test_whole_words_in_latin_script(self):
        self.assertEqual(count_gambling_terms("togel togel togel", "ind_Latn"), 3)
        self.assertEqual(count_gambling_terms("togelan togelan togelan", "ind_Latn"), 0)
        self.assertEqual(count_gambling_terms("SLOT GACOR Slot Gacor", "ind_Latn"), 2)  # any case
        # "kazino*" also matches longer words
        self.assertEqual(count_gambling_terms("kazinolar kazinoda kazino", "uzn_Latn"), 3)

    def test_languages_without_a_list(self):
        # only the betting brands and the host check: English terms are not counted in Tamil
        self.assertTrue(GamblingSpamFilter("tam_Taml").filter(doc("tam_Taml", "online casino " * 10)))
        self.assertEqual(count_gambling_terms("1xbet melbet mostbet", "tam_Taml"), 3)

    def test_gambling_hosts(self):
        for url in (
            "https://98winok66.in/viewspace-1.html",
            "https://bet88vn.link/the-thao/",
            "http://7820win.life/live/",
            "https://22bet.com/bn/",
            "https://casinospotz.info/riverside-car-accident/",
            "https://www.vn12betting.com/",
        ):
            self.assertTrue(gambling_host(url), url)
        for url in (
            "https://www.15wing.af.mil/News/",
            "https://all4wine.com.br/a",
            "https://appsforwin10.com/",
            "https://www.win7china.com/tag/",
            "https://www.betterworks.com/",
            "https://example.com/casino-news",  # the path is not checked
        ):
            self.assertFalse(gambling_host(url), url)
        # copied news on a gambling host is dropped, with no gambling term in the text
        page = doc("vie_Latn", "Barcelona thắng Osasuna 3-0.", url="https://7820win.life/osasuna-vs-barcelona")
        self.assertEqual(GamblingSpamFilter("vie_Latn").filter(page), (False, "gambling"))
        self.assertTrue(GamblingSpamFilter("vie_Latn", check_url=False).filter(page))

    def test_every_list_compiles_and_matches_its_terms(self):
        for lang, terms in GAMBLING_TERMS.items():
            for term in terms + BRAND_TERMS:
                self.assertEqual(count_gambling_terms(f" {term.rstrip('*')} ", lang), 1, (lang, term))

    def test_in_the_per_language_filters(self):
        spam = doc("ind_Latn", "Situs slot gacor, slot online, togel dan judi online terpercaya hari ini.")
        step = PerLanguageFilter(CONFIGS, adult_filter=True, gambling_filter=True)
        self.assertEqual([name for name, _ in step.get_filters("ind_Latn")][:2], ["adult", "gambling"])
        self.assertEqual(step.filter(spam), (False, "gambling"))
        # off by default
        self.assertNotIn("gambling", [name for name, _ in PerLanguageFilter(CONFIGS).get_filters("ind_Latn")])
        # every language gets the gambling step (brands and hosts)
        self.assertIn("gambling", [name for name, _ in step.get_filters("tam_Taml")])
