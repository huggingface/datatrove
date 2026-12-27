import re
import string

from datatrove.data import Document
from datatrove.pipeline.filters.base_filter import BaseFilter
from datatrove.pipeline.writers.disk_base import DiskWriter


# parts of a URL (host or path) that mark an adult site. Matched as whole parts of the URL ("sex" is not matched
# in "essex"), except URL_SUBSTRINGS, which are matched anywhere (sites like xnxx111.foundation, pornone.top)
URL_WORDS = {
    "sex", "sexy", "porn", "porno", "xxx", "nude", "nudes", "hentai", "nsfw", "milf", "bokep", "chudai",
    "antarvasna", "escort", "escorts", "callgirl", "callgirls", "xvideos", "xhamster", "redtube", "youporn",
}  # fmt: skip
URL_SUBSTRINGS = (
    "porn", "xnxx", "xvideo", "xhamster", "hentai", "xxx",
    # sex story and video sites in Indic languages and Vietnamese (1 TB run: banglachoti.live, kambikathakal.org,
    # tamilsexstories.app, phimsex8k.pro, javhd.directory)
    "banglachoti", "chotigolpo", "dailychoti", "newchoti", "kambikatha", "kambimalayalam", "kambistor", "kamakathai",
    "tamilsex", "telugusex", "marathisex", "hotmarathistor", "sexstor", "sexkahani", "kamukta", "desikahani",
    "phimsex", "javhd", "sexvideo", "sexmovie", "xemsex", "clipsex", "truyensex",
)  # fmt: skip
# host names with "sex" glued to a number or a video word (sex1996.net, sexnhanh.ca, sexstories.app): adult sites.
# Any other host with "sex" (sexytrees.com, sexymamamaternity.com, but also sexgaitay.com) needs at least
# WEAK_HOST_MIN_WORDS adult words in the text (also essex, sussex, sensex: their pages rarely have two)
HOST_SEX = re.compile(r"sex(?:stor|kahani|video|movie|chat|nhanh|hd|tube|cam|clip)|phimsex|\dsex|sex\d")
WEAK_HOST_MIN_WORDS = 2
# URL words that also appear on news, health and shop pages (same-sex marriage, sex education, uni-sex jewellery):
# alone they need at least one adult word in the text too
WEAK_URL_WORDS = {"sex", "sexy", "nude", "nudes"}

# adult words in the text, in English and in each Indic script. Whole words only (no "लंड" in "नेदरलंड"), and words
# that are rarely used outside adult pages (not e.g. अश्लील "obscene", which news uses)
TEXT_WORDS = {
    # Latin
    "porn", "porno", "xxx", "xnxx", "xvideos", "sex", "sexy", "nude", "nudes", "chudai", "antarvasna", "hentai",
    "pussy", "boobs", "blowjob", "milf", "horny", "fuck", "fucking", "bokep",
    # Devanagari (Hindi, Marathi, Nepali, ...)
    "सेक्स", "सेक्सी", "पोर्न", "चुदाई", "चूत", "लंड", "चोदा", "चोदने", "चुदी", "नंगी",
    # Bengali / Assamese
    "সেক্স", "সেক্সি", "পর্ন", "চোদা", "চুদাচুদি",
    # Gujarati
    "સેક્સ", "સેક્સી", "પોર્ન",
    # Gurmukhi
    "ਸੈਕਸ", "ਸੈਕਸੀ", "ਪੋਰਨ",
    # Odia
    "ସେକ୍ସ", "ପର୍ନ",
    # Tamil
    "செக்ஸ்", "செக்ஸ", "போர்ன்",
    # Telugu
    "సెక్స్", "పోర్న్",
    # Kannada
    "ಸೆಕ್ಸ್", "ಪೋರ್ನ್",
    # Malayalam
    "സെക്സ്", "പോൺ",
    # Arabic script (Urdu, Sindhi, Kashmiri)
    "سیکس", "سیکسی", "پورن", "چدائی",
    # sex story words (1 TB run): Bengali, Malayalam, Tamil, Marathi, Telugu
    "গুদ", "গুদে", "গুদের", "বাঁড়া", "বাঁড়াটা", "চুদে", "চুদতে", "চুদছে", "চোদার", "চোদন", "মাগী",
    "കുണ്ണ", "കുണ്ണയും", "പൂറ്", "പൂറിൽ", "കമ്പിക്കഥ",
    "ஓழ்", "ஓத்து", "கூதி", "சுன்னி", "புண்டை", "காமக்கதை", "காமக்கதைகள்",
    "झवाझवी", "झवले", "पुच्ची", "लवडा", "चोदले",
    "దెంగు", "పూకు", "మొడ్డ", "దెంగుడు",
    # Vietnamese
    "địt", "lồn", "cặc", "nứng",
}  # fmt: skip

# adult words of the languages written without spaces (Chinese, Thai), counted anywhere in the text. Not words that
# news also uses (色情 "pornography", 性爱 "sex": news about the porn industry)
NO_SPACE_WORDS = ("做爱", "无码", "成人视频", "女优", "肏", "乱伦", "自拍偷拍", "口交", "หนังโป๊", "คลิปโป๊", "เย็ด", "เรื่องเสียว")
# ...at least min_words of them, and at least one per NO_SPACE_CHARS characters
NO_SPACE_CHARS = 2000

# punctuation stripped from the ends of words before matching (ASCII and Indic/Urdu punctuation, quotes)
STRIP = string.punctuation + "।॥…“”‘’«»|–—۔،؟"


def url_adult_words(url: str) -> set[str]:
    """The adult words in the URL (host or path), e.g. {"porn"} for pornone.top. Empty for a normal URL."""
    url = url.lower()
    found = {part for part in URL_SUBSTRINGS if part in url}
    return found | {part for part in re.split(r"[^a-z0-9]+", url) if part in URL_WORDS}


def host_has_sex(url: str) -> tuple[bool, bool]:
    """(strong, weak): is "sex" in the host name glued to a number or video word (strong), or anywhere (weak)?"""
    host = url.lower().split("//", 1)[-1].split("/", 1)[0]
    return bool(HOST_SEX.search(host)), "sex" in host


def url_is_adult(url: str) -> bool:
    """Does the URL (host or path) look like an adult site's? (weak words like "sex" count here)"""
    return bool(url_adult_words(url))


class AdultContentFilter(BaseFilter):
    """Drops adult pages: an adult URL, or adult words in the text (in English, an Indic script, Vietnamese, or
    Chinese and Thai, which are written without spaces).

    The URL blocklist of URLFilter misses many new adult sites (e.g. xnxx111.foundation, pornone.top/gu/), which
    often publish machine-translated pages in Indic languages.

    Args:
        min_words: drop if the text has at least this many adult words...
        min_ratio: ...and they are at least this share of all words (so a health article that uses "sex" a few
            times is kept)
        check_url: also drop pages with an adult URL
        exclusion_writer: saves the dropped pages
    """

    name = "🔞 Adult content"

    def __init__(
        self,
        min_words: int = 3,
        min_ratio: float = 0.01,
        check_url: bool = True,
        exclusion_writer: DiskWriter | None = None,
    ):
        super().__init__(exclusion_writer)
        self.min_words = min_words
        self.min_ratio = min_ratio
        self.check_url = check_url

    def filter(self, doc: Document) -> bool | tuple[bool, str]:
        words = [word.strip(STRIP).lower() for word in doc.text.split()]
        hits = sum(word in TEXT_WORDS for word in words)
        if self.check_url:
            url = doc.metadata.get("url") or ""
            url_words = url_adult_words(url)
            # a weak URL word alone (sex, nude) also needs an adult word in the text
            if url_words and (url_words - WEAK_URL_WORDS or hits):
                return False, "adult_url"
            strong, weak = host_has_sex(url)
            if strong or (weak and hits >= WEAK_HOST_MIN_WORDS):
                return False, "adult_url"
        if hits >= self.min_words and hits / max(len(words), 1) >= self.min_ratio:
            return False, "adult_words"
        no_space_hits = sum(doc.text.count(word) for word in NO_SPACE_WORDS)
        if no_space_hits >= self.min_words and no_space_hits * NO_SPACE_CHARS >= len(doc.text):
            return False, "adult_words"
        return True
