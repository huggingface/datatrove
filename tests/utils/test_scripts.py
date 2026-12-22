import unittest

from datatrove.utils.scripts import script_share


class TestScriptShare(unittest.TestCase):
    def test_native_text(self):
        self.assertEqual(script_share("हिन्दी भाषा में 2023 ।", "Deva"), 1.0)  # digits and danda are not letters
        self.assertEqual(script_share("தமிழ் செய்திகள் : 4", "Taml"), 1.0)  # vowel signs count as part of the script

    def test_scripts_of_the_other_languages(self):
        # vowel signs and tone marks of Thai, Tibetan and Myanmar are inside their blocks
        self.assertEqual(script_share("ประเทศไทยเป็นประเทศที่สวยงาม", "Thai"), 1.0)
        self.assertEqual(script_share("འབྲུག་ཡུལ་ནི་རྒྱལ་ཁབ་ཅིག་ཨིན།", "Tibt"), 1.0)
        self.assertEqual(script_share("မြန်မာနိုင်ငံသည် အရှေ့တောင်အာရှတွင် ရှိသည်။", "Mymr"), 1.0)
        self.assertEqual(script_share("中国是一个很大的国家。", "Hani"), 1.0)
        self.assertEqual(script_share("ประเทศไทย Thailand", "Mymr"), 0.0)

    def test_other_script(self):
        self.assertEqual(script_share("月曜日 | 火曜日", "Deva"), 0.0)
        self.assertAlmostEqual(script_share("Hindi हिन्दी", "Deva"), 6 / 11)

    def test_no_letters_or_unknown_script(self):
        self.assertEqual(script_share("123 ...", "Deva"), 0.0)
        self.assertIsNone(script_share("text", "Zzzz"))
