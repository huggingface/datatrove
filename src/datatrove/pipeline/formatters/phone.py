import re
import unicodedata

from datatrove.pipeline.formatters.base import BaseFormatter


# no digit, "+" or latin letter right before / after a number: "ORD9876543210" and "9876543210x" are ids, not phones.
# Indic letters may touch it ("फोन9876543210")
_START = r"(?<![\d+A-Za-z_])"
_END = r"(?![\dA-Za-z_])"

# Indian mobile: optional +91 / 0091 / 0, then 10 digits that start with 6-9, written together or in the usual
# groups (5-5, 3-3-4, 4-3-3; space or hyphen): 9876543210, 98765 43210, +91-98765-43210, 0 987 654 3210.
# Other groupings are not phones (an ISBN-10 like 81-7525-766-0)
_MOBILE_GROUPS = r"\d{10}|\d{5}[ -]\d{5}|\d{3}[ -]\d{3}[ -]\d{4}|\d{4}[ -]\d{3}[ -]\d{3}"
INDIAN_MOBILE = re.compile(rf"{_START}(?P<prefix>(?:\+|00)91[ -]?|0[ -]?)?(?P<number>{_MOBILE_GROUPS}){_END}")
# Indian landline: 0 + STD code (2-4 digits), then the number; the code must be set apart by "-", a space or
# brackets: 011-23456789, 0755 2345678, (022) 2345 6789. 11 digits in all
INDIAN_LANDLINE = re.compile(
    rf"{_START}(?P<number>(?:\(0\d{{2,4}}\)[ -]?|0\d{{2,4}}[ -])\d{{3,4}}[ -]?\d{{3,4}}){_END}"
)
# local number of other countries, with the trunk 0 and written in groups of 3-4 digits with one kind of separator
# (space or hyphen): 0812 5985 1001 (Indonesia), 021 555 1234, 028 3829 1234 (Vietnam), 081-259-851-001.
# 9-12 digits in all. Bare runs of digits are left alone (ids, account numbers), and so are mixed separators
# ("0900-1700 0800-1200" opening hours)
LOCAL = re.compile(rf"{_START}(?P<number>0\d{{2,3}}(?P<sep>[ -])\d{{3,4}}(?:(?P=sep)\d{{3,4}}){{0,2}}){_END}")
# any number written with a country code: +1 415 555 0123, +44 (20) 7946 0958, +971-4-123-4567
INTERNATIONAL = re.compile(rf"{_START}(?P<number>\+\d(?:[ ().-]{{0,2}}\d){{6,14}}){_END}")


def _digits(text: str) -> str:
    """The digits of text as ASCII (works for Devanagari, Bengali, ... digits too)."""
    return "".join(str(unicodedata.decimal(c)) for c in text if c.isdecimal())


def _zero(text: str) -> str:
    """Every digit -> the zero of its own script, the rest (spaces, hyphens, brackets, +) unchanged."""
    return "".join(chr(ord(c) - unicodedata.decimal(c)) if c.isdecimal() else c for c in text)


class PhoneFormatter(BaseFormatter):
    """Masks phone numbers: every digit becomes 0, the spacing stays (+91 98765 43210 -> +91 00000 00000).

    Masked: Indian mobiles (10 digits starting with 6-9, with or without +91 / 0), Indian landlines with their
    STD code set apart (011-23456789), local numbers of other countries written in groups after a trunk 0
    (0812 5985 1001), and any number written with a "+" country code. Digits of any script
    (९८७६५४३२१०) are handled. Left alone, to avoid masking normal numbers: years, prices, pin codes, other
    bare numbers (foreign numbers without "+" too) and numbers glued to latin letters (ids like ORD9876543210).

    Args:
        keep_country_code: keep "+91" / "0091" of Indian mobiles (only the number is masked)
    """

    name = "📞 Phone numbers"

    def __init__(self, keep_country_code: bool = True):
        super().__init__()
        self.keep_country_code = keep_country_code

    def _mobile(self, match: re.Match) -> str:
        number = _digits(match.group("number"))
        if number[0] not in "6789":
            return match.group(0)
        self.stat_update("phones_masked")
        prefix = match.group("prefix") or ""
        if not self.keep_country_code or not prefix.startswith(("+", "00")):
            prefix = _zero(prefix)
        return prefix + _zero(match.group("number"))

    def _landline(self, match: re.Match) -> str:
        number = _digits(match.group("number"))
        if len(number) != 11 or number[1] == "0":
            return match.group(0)
        self.stat_update("phones_masked")
        return _zero(match.group(0))

    def _local(self, match: re.Match) -> str:
        number = _digits(match.group("number"))
        # number[1] == "0": already masked, or not a phone (trunk codes don't start with 0)
        if not 9 <= len(number) <= 12 or number[1] == "0":
            return match.group(0)
        self.stat_update("phones_masked")
        return _zero(match.group(0))

    def _international(self, match: re.Match) -> str:
        digits = _digits(match.group("number"))
        # already masked (e.g. +91 00000 00000 from the mobile rule): leave it, keeps the country code
        if not 8 <= len(digits) <= 15 or set(digits[3:]) <= {"0"}:
            return match.group(0)
        self.stat_update("phones_masked")
        return "+" + _zero(match.group(0)[1:])

    def format(self, text: str) -> str:
        text = INDIAN_MOBILE.sub(self._mobile, text)
        text = INDIAN_LANDLINE.sub(self._landline, text)
        text = LOCAL.sub(self._local, text)
        return INTERNATIONAL.sub(self._international, text)
