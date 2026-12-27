"""
Gambling spam: online casino, slot, lottery and betting pages. They are written as fluent text (often machine
written, often on hacked or expired domains), so the quality filters keep them. Measured on 50 Common Crawl WARC files
of CC-MAIN-2024-51: among the pages kept by the filters, 27% of the Thai, 18% of the Indonesian and 7% of the
Vietnamese ones were such pages (about 1% in English, French, Portuguese, Chinese, Persian and Hindi).
On the 1 TB run (CC-MAIN-2024-51) the first term lists still let through about 8% of the kept Indonesian, 7% of the
Uzbek and 2% of the Vietnamese and Kazakh pages (baccarat, poker, kazino, 1xbet, bắn cá, and gambling hosts with
copied news), so the lists, the betting brands and the host check were added.
"""

import re

from datatrove.data import Document
from datatrove.pipeline.filters.base_filter import BaseFilter
from datatrove.pipeline.writers.disk_base import DiskWriter


# terms of gambling sites, per language. Matched case-insensitively, as whole words in the languages written with
# spaces (Latin and Cyrillic script), anywhere in the others. A term ending in "*" also matches longer words
# ("kazino*": kazinolar, kazinoda). Terms that news also uses on their own are left out (Hindi जुआ "gambling",
# सट्टा "betting", स्लॉट "slot": crime news, exam slots; Bengali ক্যাসিনো: the 2019 casino raids; Uzbek stavka:
# interest rate; Chinese 开云: Kering), or only in a phrase (सट्टा मटका, ऑनलाइन कैसीनो, 开云体育)
GAMBLING_TERMS: dict[str, tuple[str, ...]] = {
    "eng_Latn": (
        "online casino", "casino bonus", "slot machine", "slot machines", "sports betting", "free spins",
        "no deposit bonus", "betting site", "betting sites", "sportsbook", "poker online", "online poker",
        "online slots", "live casino", "casino games", "slot games", "online gambling", "betting tips",
        "casino online",
    ),
    "ind_Latn": (
        "slot gacor", "slot online", "togel", "judi online", "judi bola", "maxwin", "situs slot", "agen slot",
        "bandar togel", "deposit pulsa", "rtp slot", "slot88", "scatter hitam", "link alternatif", "baccarat",
        "poker online", "agen poker", "casino online", "kasino online", "live casino", "judi slot", "judi poker",
        "mix parlay", "parlay bola", "situs judi", "bandar judi", "pragmatic play", "domino99", "taruhan bola",
        "slot", "slots", "taruhan", "jackpot",
    ),
    "vie_Latn": (
        "nhà cái", "cá cược", "nổ hũ", "tài xỉu", "soi kèo", "game bài đổi thưởng", "link vào", "xổ số", "lô đề",
        "bắn cá", "game bài", "casino", "baccarat", "poker", "slot game", "đá gà",
    ),
    "fra_Latn": (
        "casino en ligne", "casinos en ligne", "machines à sous", "paris sportifs", "bonus sans dépôt", "free spins",
        "tours gratuits", "poker en ligne", "jeux de casino", "bonus de bienvenue", "meilleur casino",
    ),
    "por_Latn": (
        "cassino online", "caça-níqueis", "caça níqueis", "apostas esportivas", "bônus de boas-vindas",
        "rodadas grátis", "casas de apostas", "apostas online", "slots",
    ),
    "uzn_Latn": ("kazino*", "bukmeker*", "frispin*", "qimor o*"),
    "uzn_Cyrl": ("казино*", "букмекер*", "фриспин*", "қимор ўйин*"),
    "kaz_Cyrl": ("казино*", "букмекер*", "фриспин*", "құмар ойын*", "слот*"),
    "tha_Thai": (
        "บาคาร่า", "สล็อต", "แทงบอล", "ufabet", "คาสิโน", "เว็บพนัน", "pgslot", "เครดิตฟรี", "เว็บตรง", "พนัน",
        "หวยออนไลน์", "แทงหวย", "ยูฟ่า", "เดิมพัน", "slot",
    ),
    "cmn_Hani": (
        "博彩", "娱乐城", "娛樂城", "赌场", "賭場", "棋牌", "老虎机", "百家乐", "百家樂", "澳门新葡京", "威尼斯人",
        "真人视讯", "体育投注", "网投", "彩票", "博奕", "投注", "彩金", "电子游艺", "電子遊藝", "真人娱乐", "下注",
        "开云体育", "爱游戏",
    ),
    "fas_Arab": ("کازینو", "شرط‌بندی", "شرط بندی", "بازی انفجار", "پوکر آنلاین", "بلک جک"),
    "hin_Deva": (
        "सट्टा किंग", "सट्टा मटका", "ऑनलाइन कैसीनो", "ऑनलाइन सट्टा", "ऑनलाइन बेटिंग", "स्लॉट गेम", "कैसीनो गेम",
        "सट्टेबाजी ऐप", "बेटिंग ऐप", "तीन पत्ती",
    ),
    "ben_Beng": ("বেটিং", "অনলাইন ক্যাসিনো", "ক্যাসিনো গেম", "বেটিং সাইট"),
}  # fmt: skip

# betting brands: counted in every language (with the terms of the language, if it has a list)
BRAND_TERMS = (
    "1xbet", "1win", "melbet", "mostbet", "linebet", "22bet", "betwinner", "parimatch", "ufabet", "sbobet", "bet365",
    "888starz", "dafabet", "fun88", "188bet", "pin-up casino", "pinup casino",
)  # fmt: skip

# host names of gambling sites (any language): a part of the host (split at "." and "-") that contains one of
# these, e.g. casinospotz.info, vn12betting.com...
GAMBLING_HOST_WORDS = re.compile(r"casino|kazino|1xbet|ufabet|sbobet|togel|slotgacor|baccarat|betting|poker")
# ...or is a number with "bet" / "win", e.g. 98winok66.in, bet88vn.link, 7820win.life, 22bet.com (not 15wing,
# all4wine, appsforwin10, win7china)
_HOST_SUFFIX = r"(?:ok|vn|bet|go|vip|club)?\d*"
GAMBLING_HOST_NUMBER = re.compile(rf"\d*(?:bet|win)\d+{_HOST_SUFFIX}|\d+(?:bet|win){_HOST_SUFFIX}")


def gambling_host(url: str) -> bool:
    """Is the host of the URL a gambling site's name? (e.g. https://98winok66.in/..., casinoreviews.net)"""
    host = url.lower().split("//", 1)[-1].split("/", 1)[0].split(":", 1)[0]
    parts = re.split(r"[.-]", host.removeprefix("www."))
    return any(GAMBLING_HOST_WORDS.search(part) or GAMBLING_HOST_NUMBER.fullmatch(part) for part in parts)


def gambling_pattern(lang_script: str) -> re.Pattern:
    """The regex of the gambling terms of a language (e.g. "tha_Thai"): its list, if any, and the betting brands."""
    terms = GAMBLING_TERMS.get(lang_script, ()) + BRAND_TERMS
    alternatives = "|".join(
        re.escape(term[:-1]) + r"\w*" if term.endswith("*") else re.escape(term)
        for term in sorted(set(terms), key=len, reverse=True)
    )
    if lang_script.endswith(("_Latn", "_Cyrl")):  # whole words: "togel" not in "togelan"
        return re.compile(rf"(?<!\w)(?:{alternatives})(?!\w)", re.IGNORECASE)
    return re.compile(f"(?:{alternatives})", re.IGNORECASE)


def count_gambling_terms(text: str, lang_script: str) -> int:
    """How many times gambling terms of the language (and betting brands) appear in the text."""
    return len(gambling_pattern(lang_script).findall(text))


class GamblingSpamFilter(BaseFilter):
    """Drops gambling spam pages (online casino, slots, lottery, betting) of one language: at least `min_terms`
    gambling terms in the text (the terms of the language, see GAMBLING_TERMS, and the betting brands of
    BRAND_TERMS), or a gambling site's host name (see gambling_host).

    On the pages read, 3 terms was the point where nearly every page was a gambling site; news about gambling
    (a casino bill, a betting raid) mostly uses one term once or twice, or terms that are not in the lists. Gambling
    hosts often publish copied news or football articles with no gambling term at all, so the host is enough.

    Args:
        lang_script: the language of the pages, e.g. "tha_Thai"
        min_terms: drop a page with at least this many gambling terms
        check_url: also drop pages whose host name is a gambling site's
        exclusion_writer: saves the dropped pages
    """

    name = "🎰 Gambling spam"

    def __init__(
        self,
        lang_script: str,
        min_terms: int = 3,
        check_url: bool = True,
        exclusion_writer: DiskWriter | None = None,
    ):
        super().__init__(exclusion_writer)
        self.lang_script = lang_script
        self.min_terms = min_terms
        self.check_url = check_url
        self.pattern = gambling_pattern(lang_script)

    def filter(self, doc: Document) -> bool | tuple[bool, str]:
        if self.check_url and gambling_host(doc.metadata.get("url") or ""):
            return False, "gambling"
        if len(self.pattern.findall(doc.text)) >= self.min_terms:
            return False, "gambling"
        return True
