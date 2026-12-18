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
URL_SUBSTRINGS = ("porn", "xnxx", "xvideo", "xhamster", "hentai", "xxx")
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
}  # fmt: skip

# punctuation stripped from the ends of words before matching (ASCII and Indic/Urdu punctuation, quotes)
STRIP = string.punctuation + "।॥…“”‘’«»|–—۔،؟"


def url_adult_words(url: str) -> set[str]:
    """The adult words in the URL (host or path), e.g. {"porn"} for pornone.top. Empty for a normal URL."""
    url = url.lower()
    found = {part for part in URL_SUBSTRINGS if part in url}
    return found | {part for part in re.split(r"[^a-z0-9]+", url) if part in URL_WORDS}


def url_is_adult(url: str) -> bool:
    """Does the URL (host or path) look like an adult site's? (weak words like "sex" count here)"""
    return bool(url_adult_words(url))


class AdultContentFilter(BaseFilter):
    """Drops adult pages: an adult URL, or adult words in the text (in English or an Indic script).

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
        url_words = url_adult_words(doc.metadata.get("url") or "") if self.check_url else set()
        # a weak URL word alone (sex, nude) also needs an adult word in the text
        if url_words and (url_words - WEAK_URL_WORDS or hits):
            return False, "adult_url"
        if hits >= self.min_words and hits / max(len(words), 1) >= self.min_ratio:
            return False, "adult_words"
        return True
