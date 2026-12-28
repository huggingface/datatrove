import os
from functools import partial

import yaml

from datatrove.data import Document
from datatrove.pipeline.filters.adult_filter import AdultContentFilter
from datatrove.pipeline.filters.base_filter import BaseFilter, get_filter_result
from datatrove.pipeline.filters.c4_filters import C4QualityFilter
from datatrove.pipeline.filters.fineweb_quality_filter import FineWebQualityFilter
from datatrove.pipeline.filters.gambling_filter import GamblingSpamFilter
from datatrove.pipeline.filters.gopher_quality_filter import GopherQualityFilter
from datatrove.pipeline.filters.gopher_repetition_filter import GopherRepetitionFilter
from datatrove.pipeline.filters.lambda_filter import LambdaFilter
from datatrove.pipeline.writers.disk_base import DiskWriter
from datatrove.utils.scripts import script_share
from datatrove.utils.word_tokenizers import load_word_tokenizer


def above_language_score(doc: Document, threshold: float) -> bool:
    return doc.metadata["language_score"] >= threshold


def english_filters() -> list:
    """the FineWeb (english) filters and settings, as (name, filter) pairs"""
    return [
        ("language_score", LambdaFilter(partial(above_language_score, threshold=0.65))),
        ("gopher_rep", GopherRepetitionFilter(language="eng_Latn")),
        ("gopher_qual", GopherQualityFilter(language="eng_Latn")),
        ("c4", C4QualityFilter(filter_no_terminal_punct=False, language="eng_Latn")),
        ("fineweb_qual", FineWebQualityFilter(language="eng_Latn")),
    ]


def fineweb2_filters(lang_script: str, config: dict) -> list:
    """the FineWeb-2 filters of one language with the thresholds of its config, as (name, filter) pairs.
    Same settings as https://github.com/huggingface/fineweb-2/blob/main/fineweb-2-pipeline.py"""
    return [
        # each language has its own minimum language score
        ("language_score", LambdaFilter(partial(above_language_score, threshold=config["language_score"]))),
        (
            "gopher_rep",
            GopherRepetitionFilter(
                language=lang_script,  # we need this to know which word tokenizer to use
                # disabled in FineWeb-2: trafilatura removes most paragraphs, and fineweb_qual checks duplicates
                dup_para_frac=0,
                dup_line_char_frac=0,
                dup_para_char_frac=0,
                dup_line_frac=config["dup_line_frac"],
                top_n_grams=config["top_n_grams"],
                dup_n_grams=config["dup_n_grams"],
            ),
        ),
        (
            "fineweb_qual",
            FineWebQualityFilter(
                language=lang_script,
                short_line_thr=999,  # disabled in FineWeb-2
                char_duplicates_ratio=0.1,  # 0.01 in FineWeb english
                line_punct_thr=config["line_punct_thr"],
                new_line_ratio=config["new_line_ratio"],
            ),
        ),
        (
            "gopher_qual",
            GopherQualityFilter(
                language=lang_script,
                max_avg_word_length=config["max_avg_word_length"],
                min_avg_word_length=config["min_avg_word_length"],
                stop_words=config["stopwords"],  # the most common words of this language
                max_non_alpha_words_ratio=config["max_non_alpha_words_ratio"],
                min_stop_words=config.get("min_stop_words", 2),  # FineWeb-2: always 2 (can be set in the overrides)
                # not in FineWeb-2: don't count punctuation as words in the alpha rule (set in the overrides)
                alpha_ignore_punctuation=config.get("alpha_ignore_punctuation", False),
            ),
        ),
        # FineWeb-2 does not apply the C4 filters
    ]


DROPPED_PREFIX = "dropped/"  # stats key of the pages dropped per language and reason: dropped/<language>/<reason>


class PerLanguageFilter(BaseFilter):
    """Runs each document through the quality filters of its own language, as in FineWeb-2.
    Needs LanguageFilter(backend="glotlid") before it, which sets the "language" and "language_script" metadata.

    Args:
        config_folder: folder with one <language>_<script>.yml per language (thresholds and stopwords),
            e.g. the FineWeb-2 configs. English has no FineWeb-2 config and gets the FineWeb (english) filters
        languages: languages to keep, e.g. ["hin_Deva", "eng_Latn"]. None = every language that has a config
        exclusion_writer: saves the dropped documents. The drop reason is in the "filter_reason" metadata, so
            output_filename="${filter_reason}/${language}_${language_script}/${rank}.jsonl.gz" gives one folder
            per reason and language
        language_aliases: GlotLID labels to treat as another language, e.g. {"anp_Deva": "hin_Deva"}: GlotLID often
            labels Hindi as a close Hindi-belt language (Angika, Bhojpuri, Magahi, ...). The document then gets the
            new language (and its filters, folder and minimum score). Every page keeps its GlotLID label in
            metadata["glotlid_language"]
        override_folder: optional folder of <language>_<script>.yml files with only the values to change, laid
            over the config_folder ones (e.g. tuned Indic thresholds). Can also set alpha_ignore_punctuation and
            min_stop_words
        adult_filter: first drop adult pages (AdultContentFilter), reason "adult", in every language
        gambling_filter: then drop gambling spam pages (GamblingSpamFilter: 3+ casino, slot, lottery or betting
            terms, or a gambling site's host name), reason "gambling", in every language (languages without a term
            list: betting brands and host names only)
        min_script_share: drop pages where less than this share of the letters is in the script of their language
            label (e.g. a "hin_Deva" page that is mostly Latin or Chinese), reason "wrong_script". None = off.
            Only for scripts known to datatrove.utils.scripts
    """

    name = "🌐 Per-language filters"

    def __init__(
        self,
        config_folder: str,
        languages: list[str] | None = None,
        exclusion_writer: DiskWriter | None = None,
        language_aliases: dict[str, str] | None = None,
        override_folder: str | None = None,
        adult_filter: bool = False,
        gambling_filter: bool = False,
        min_script_share: float | None = None,
    ):
        super().__init__(exclusion_writer)
        if override_folder and not os.path.isdir(override_folder):
            raise FileNotFoundError(f"language override folder {override_folder} does not exist")
        self.override_folder = override_folder
        self.adult_filter = adult_filter
        self.gambling_filter = gambling_filter
        self.min_script_share = min_script_share
        if not os.path.isdir(config_folder):
            raise FileNotFoundError(f"language config folder {config_folder} does not exist")
        self.config_folder = config_folder
        self.languages = languages
        self.language_aliases = dict(language_aliases or {})
        for label, target in self.language_aliases.items():
            if len(target.split("_")) != 2:
                raise ValueError(f"language_aliases: {label} -> {target!r}, the target must look like hin_Deva")
        self._filters = {}  # language -> its filters, or why it is not processed. built the first time it is seen

    def get_filters(self, lang_script: str) -> list | str:
        if lang_script not in self._filters:
            config_file = os.path.join(self.config_folder, f"{lang_script}.yml")
            if self.languages is not None and lang_script not in self.languages:
                self._filters[lang_script] = "not_selected"
            elif lang_script != "eng_Latn" and not os.path.isfile(config_file):
                self._filters[lang_script] = "no_config"
            else:
                try:
                    load_word_tokenizer(lang_script).word_tokenize("test")  # e.g. a missing tokenizer package
                except Exception:
                    self._filters[lang_script] = "no_tokenizer"
                else:
                    if lang_script == "eng_Latn":
                        filters = english_filters()
                    else:
                        with open(config_file) as f:
                            config = yaml.safe_load(f)
                        override_file = os.path.join(self.override_folder or "", f"{lang_script}.yml")
                        if self.override_folder and os.path.isfile(override_file):
                            with open(override_file) as f:
                                config.update(yaml.safe_load(f) or {})
                        filters = fineweb2_filters(lang_script, config)
                    if self.gambling_filter:
                        filters = [("gambling", GamblingSpamFilter(lang_script)), *filters]
                    if self.adult_filter:
                        filters = [("adult", AdultContentFilter()), *filters]
                    self._filters[lang_script] = filters
        return self._filters[lang_script]

    def filter(self, doc: Document) -> bool | tuple[bool, str]:
        lang_script = f"{doc.metadata['language']}_{doc.metadata['language_script']}"
        # on every page, renamed or not: pages of one language are written to the same parquet file, which needs
        # the same metadata fields on all of them
        doc.metadata["glotlid_language"] = lang_script
        if lang_script in self.language_aliases:
            target = self.language_aliases[lang_script]
            self.stat_update(f"renamed_{lang_script}")
            doc.metadata["language"], doc.metadata["language_script"] = target.split("_")
            lang_script = target
        filters = self.get_filters(lang_script)
        if isinstance(filters, str):  # this language is not processed
            return self._drop(lang_script, filters)
        if self.min_script_share is not None:
            share = script_share(doc.text, lang_script.split("_")[-1])
            if share is not None and share < self.min_script_share:
                return self._drop(lang_script, "wrong_script")
        for name, language_filter in filters:
            keep, _ = get_filter_result(language_filter.filter(doc))
            if not keep:
                return self._drop(lang_script, name)  # the first filter that drops it
        self.stat_update(f"kept_{lang_script}")
        return True

    def _drop(self, lang_script: str, reason: str) -> tuple[bool, str]:
        """Drops the page, and counts it per language and reason (stat "dropped/<language>/<reason>"), so the
        batch report needs no count of the removed/ files."""
        self.stat_update(f"{DROPPED_PREFIX}{lang_script}/{reason}")
        return False, reason
