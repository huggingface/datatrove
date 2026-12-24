"""
Gambling spam: online casino, slot, lottery and betting pages. They are written as fluent text (often machine
written, often on hacked or expired domains), so the quality filters keep them. Measured on 50 Common Crawl WARC files
of CC-MAIN-2024-51: among the pages kept by the filters, 27% of the Thai, 18% of the Indonesian and 7% of the
Vietnamese ones were such pages (about 1% in English, French, Portuguese, Chinese, Persian and Hindi).
"""

import re

from datatrove.data import Document
from datatrove.pipeline.filters.base_filter import BaseFilter
from datatrove.pipeline.writers.disk_base import DiskWriter


# terms of gambling sites, per language. Matched case-insensitively, as whole words in the languages written with
# spaces (Latin script), anywhere in the others. Terms that news also uses on their own are left out (Hindi जुआ
# "gambling", सट्टा "betting": crime news), or only in a phrase (सट्टा मटका, ऑनलाइन कैसीनो)
GAMBLING_TERMS: dict[str, tuple[str, ...]] = {
    "eng_Latn": (
        "online casino", "casino bonus", "slot machine", "slot machines", "sports betting", "free spins",
        "no deposit bonus", "betting site", "betting sites", "sportsbook", "poker online", "bet365",
    ),
    "ind_Latn": (
        "slot gacor", "slot online", "togel", "judi online", "judi bola", "maxwin", "situs slot", "agen slot",
        "bandar togel", "deposit pulsa", "rtp slot", "slot88", "scatter hitam", "link alternatif", "sbobet",
    ),
    "vie_Latn": (
        "nhà cái", "cá cược", "nổ hũ", "tài xỉu", "soi kèo", "game bài đổi thưởng", "link vào", "xổ số", "lô đề",
    ),
    "fra_Latn": (
        "casino en ligne", "machines à sous", "paris sportifs", "bonus sans dépôt", "free spins", "tours gratuits",
    ),
    "por_Latn": (
        "cassino online", "caça-níqueis", "apostas esportivas", "bônus de boas-vindas", "rodadas grátis", "bet365",
    ),
    "tha_Thai": ("บาคาร่า", "สล็อต", "แทงบอล", "ufabet", "คาสิโน", "เว็บพนัน", "pgslot", "เครดิตฟรี", "เว็บตรง"),
    "cmn_Hani": (
        "博彩", "娱乐城", "娛樂城", "赌场", "賭場", "棋牌", "老虎机", "百家乐", "百家樂", "澳门新葡京", "威尼斯人",
        "真人视讯", "体育投注", "网投", "彩票",
    ),
    "fas_Arab": ("کازینو", "شرط‌بندی", "شرط بندی", "بازی انفجار", "پوکر آنلاین", "بلک جک"),
    "hin_Deva": (
        "सट्टा किंग", "सट्टा मटका", "ऑनलाइन कैसीनो", "ऑनलाइन सट्टा", "ऑनलाइन बेटिंग", "स्लॉट गेम", "कैसीनो गेम",
        "सट्टेबाजी ऐप", "बेटिंग ऐप", "तीन पत्ती",
    ),
}  # fmt: skip


def gambling_pattern(lang_script: str) -> re.Pattern | None:
    """The regex of the gambling terms of a language (e.g. "tha_Thai"), or None if it has no list."""
    terms = GAMBLING_TERMS.get(lang_script)
    if not terms:
        return None
    alternatives = "|".join(re.escape(term) for term in sorted(terms, key=len, reverse=True))
    if lang_script.endswith("_Latn"):  # whole words: "togel" not in "togelan", "slot online" not in "slot onlines"
        return re.compile(rf"(?<!\w)(?:{alternatives})(?!\w)", re.IGNORECASE)
    return re.compile(f"(?:{alternatives})", re.IGNORECASE)


def count_gambling_terms(text: str, lang_script: str) -> int:
    """How many times gambling terms of the language appear in the text (0 for a language without a list)."""
    pattern = gambling_pattern(lang_script)
    return len(pattern.findall(text)) if pattern else 0


class GamblingSpamFilter(BaseFilter):
    """Drops gambling spam pages (online casino, slots, lottery, betting) of one language: at least `min_terms`
    gambling terms in the text. Keeps every page of a language without a term list (see GAMBLING_TERMS).

    On the pages read, 3 terms was the point where nearly every page was a gambling site; news about gambling
    (a casino bill, a betting raid) mostly uses one term once or twice, or terms that are not in the lists.

    Args:
        lang_script: the language of the pages, e.g. "tha_Thai"
        min_terms: drop a page with at least this many gambling terms
        exclusion_writer: saves the dropped pages
    """

    name = "🎰 Gambling spam"

    def __init__(self, lang_script: str, min_terms: int = 3, exclusion_writer: DiskWriter | None = None):
        super().__init__(exclusion_writer)
        self.lang_script = lang_script
        self.min_terms = min_terms
        self.pattern = gambling_pattern(lang_script)

    def filter(self, doc: Document) -> bool | tuple[bool, str]:
        if self.pattern is None:
            return True
        if len(self.pattern.findall(doc.text)) >= self.min_terms:
            return False, "gambling"
        return True
