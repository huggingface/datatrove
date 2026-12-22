"""
Writing systems (ISO 15924 codes, as in GlotLID labels like hin_Deva) and how much of a text is written in one.

Used to check that a page labelled e.g. hin_Deva is really mostly Devanagari: GlotLID sometimes gives an Indic label
to pages of tables, numbers or other scripts.
"""

# Unicode blocks of each script (letters and combining marks)
SCRIPT_RANGES: dict[str, tuple[tuple[int, int], ...]] = {
    "Deva": ((0x0900, 0x097F), (0xA8E0, 0xA8FF)),
    "Beng": ((0x0980, 0x09FF),),
    "Guru": ((0x0A00, 0x0A7F),),
    "Gujr": ((0x0A80, 0x0AFF),),
    "Orya": ((0x0B00, 0x0B7F),),
    "Taml": ((0x0B80, 0x0BFF),),
    "Telu": ((0x0C00, 0x0C7F),),
    "Knda": ((0x0C80, 0x0CFF),),
    "Mlym": ((0x0D00, 0x0D7F),),
    "Sinh": ((0x0D80, 0x0DFF),),
    "Arab": ((0x0600, 0x06FF), (0x0750, 0x077F), (0x08A0, 0x08FF), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF)),
    "Olck": ((0x1C50, 0x1C7F),),
    "Mtei": ((0xABC0, 0xABFF), (0xAAE0, 0xAAFF)),
    "Latn": ((0x0041, 0x005A), (0x0061, 0x007A), (0x00C0, 0x024F), (0x1E00, 0x1EFF)),
    "Cyrl": ((0x0400, 0x04FF),),
    "Grek": ((0x0370, 0x03FF),),
    "Hani": ((0x4E00, 0x9FFF), (0x3400, 0x4DBF), (0xF900, 0xFAFF), (0x20000, 0x2A6DF)),
    "Thai": ((0x0E00, 0x0E7F),),
    "Tibt": ((0x0F00, 0x0FFF),),
    "Mymr": ((0x1000, 0x109F), (0xA9E0, 0xA9FF), (0xAA60, 0xAA7F)),
}


def in_script(char: str, script: str) -> bool:
    """Is this character part of the script's Unicode blocks?"""
    code = ord(char)
    return any(start <= code <= end for start, end in SCRIPT_RANGES.get(script, ()))


def script_share(text: str, script: str) -> float | None:
    """Share of the letters (and combining marks) of text that are in the given script.

    Digits, punctuation and spaces are not counted. Indic vowel signs and viramas are not letters for
    str.isalpha(), so characters inside the script's blocks are always counted.

    Args:
        text: the text
        script: ISO 15924 code, e.g. "Deva"

    Returns:
        a number between 0 and 1, 0.0 for a text without letters, or None if the script is not known
    """
    if script not in SCRIPT_RANGES:
        return None
    letters = inside = 0
    for char in text:
        mine = in_script(char, script)
        if mine or char.isalpha():
            letters += 1
            inside += mine
    return inside / letters if letters else 0.0
