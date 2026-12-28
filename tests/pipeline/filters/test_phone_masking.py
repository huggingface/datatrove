import unittest

from datatrove.pipeline.formatters import PhoneFormatter


MASKED = {
    "Call +91 98765 43210 now": "Call +91 00000 00000 now",
    "+91-98765-43210": "+91-00000-00000",
    "0091 9876543210": "0091 0000000000",
    "मोबाइल: 98765-43210": "मोबाइल: 00000-00000",
    "9876543210": "0000000000",
    "0 987 654 3210": "0 000 000 0000",
    "9876 543 210": "0000 000 000",
    "दिल्ली कार्यालय 011-23456789": "दिल्ली कार्यालय 000-00000000",
    "(022) 2345 6789": "(000) 0000 0000",
    "0755-2345678": "0000-0000000",
    "+1 415 555 0123": "+0 000 000 0000",
    "+44 (20) 7946 0958": "+00 (00) 0000 0000",
    "फोन ९८७६५४३२१० पर": "फोन ०००००००००० पर",  # Devanagari digits stay Devanagari
    "ফোন: ৯৮৭৬৫ ৪৩২১০": "ফোন: ০০০০০ ০০০০০",
    "தொலைபேசி 98400 12345": "தொலைபேசி 00000 00000",
    "98765 43210, 98765 43211": "00000 00000, 00000 00000",
    # local numbers of other countries, trunk 0 and groups
    "Telepon Kami 0812 5985 1001": "Telepon Kami 0000 0000 0000",
    "hub 081-259-851-001": "hub 000-000-000-000",
    "Jakarta 021 555 1234": "Jakarta 000 000 0000",
    "Điện thoại: 028 3829 1234": "Điện thoại: 000 0000 0000",
}

UNCHANGED = [
    "in 2024 the price was ₹45,000",
    "PIN 110001",
    "ORD9876543210",  # id glued to latin letters
    "1234567890",  # 10 digits not starting with 6-9
    "timestamp 1702650000",
    "ISBN 978-3-16-148410-0",
    "ISBN 81-7525-766-0",  # 10 digits, but not grouped like a phone
    "population 1,40,00,00,000",
    "account 12345678901",
    "year range 1999-2004",
    "call 5551234567",  # foreign number without + is not masked
    "+91 00000 00000",  # already masked: the country code stays
    "open 0900-1700 0800-1200",  # opening hours: mixed separators
    "on 01-12-2024",  # date
    "ISBN 0-306-40615-2",
    "code 0812 5985",  # 8 digits: too short
    "081259851001",  # bare digits are left alone
    "account 1010 5323 4403",  # no trunk 0
]


class TestPhoneFormatter(unittest.TestCase):
    def test_masked(self):
        formatter = PhoneFormatter()
        for text, expected in MASKED.items():
            with self.subTest(text=text):
                self.assertEqual(formatter.format(text), expected)

    def test_unchanged(self):
        formatter = PhoneFormatter()
        for text in UNCHANGED:
            with self.subTest(text=text):
                self.assertEqual(formatter.format(text), text)

    def test_country_code_masked_too(self):
        self.assertEqual(PhoneFormatter(keep_country_code=False).format("+91 98765 43210"), "+00 00000 00000")

    def test_masking_twice_changes_nothing(self):
        formatter = PhoneFormatter()
        for text in MASKED:
            once = formatter.format(text)
            self.assertEqual(formatter.format(once), once)
