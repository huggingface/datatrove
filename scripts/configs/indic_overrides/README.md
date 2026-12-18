# Indic overrides of the FineWeb-2 filter values

Each `<language>_<script>.yml` here holds **only the values that change**. The pipeline reads the FineWeb-2 file
in `../fineweb2_languages/` first, then applies the file from this folder on top. Every other value stays as FineWeb-2
set it. To turn this off, set `language_overrides: null` in `filter_nl_multilingual.yaml`.

## How the values were chosen

- **Sample.** 12,017 web pages from Common Crawl CC-MAIN-2024-51, selected with the columnar index by CLD2 language.
  At most 5 pages per site and 1,500 per language, covering 15 Indic languages.
- **Audit.** `scripts/nl_filter/audit_filters.py` ran every rule on every page, not only the first rule a page
  fails. This shows which rule alone drops a page.
- **Reading.** Samples of the pages dropped by one rule alone were read by hand. A value was changed only when most
  of those pages were real content (news, articles, literature).
- **Comparison.** `scripts/nl_filter/compare_filters.py` gives the before/after on the same pages.

## Changes

| Value | Languages | FineWeb-2 → here | Why |
|---|---|---|---|
| `alpha_ignore_punctuation` | all 15 | off → on | The Indic word tokenizers return punctuation (। , . - : \|) as words. The "words with a letter" rule then dropped about 1,150 pages that passed every other rule; about 20 of the 25 read were real news and articles. Numbers still count as words without letters. |
| `language_score` | hin_Deva | 0.692 → 0.5 | Good Hindi news scored 0.5–0.69: GlotLID splits its score between Hindi and close languages (Angika, Awadhi). Below 0.5, almost no page passes the other rules. |
| `stopwords` | tel_Telu | 9 words → 22 | The FineWeb-2 list had words from village articles (గ్రామం village, దూరంలో at a distance, కేంద్రం centre). The new list is the words found on the most Telugu pages. |
| `min_stop_words` | tam_Taml, mal_Mlym | 2 → 1 | These languages join words together, so short real news pages have few separate common words. |

## Result on the sample (pages kept, before → after)

hin 40% → 54%, npi 58% → 68%, mar 48% → 61%, mal 31% → 48%, tam 39% → 49%, ben 55% → 63%, tel 30% → 46%,
urd 51% → 57%, snd 48% → 73%, pan 46% → 55%, ory 57% → 74%, kan 41% → 48%, guj 39% → 41%.

Gujarati gained 49 good pages but lost 32 adult pages; the adult filter is set in the main config, not here.

## Not covered

- **No sample:** sat_Olck, mni_Beng, brx_Deva, doi_Deva, gom_Deva and mai_Deva (CLD2 does not tag them), and
  kas_Arab (10 pages). Their FineWeb-2 values are unchanged.
- **Language:** the pages were read for "real content vs junk", not by native speakers.
