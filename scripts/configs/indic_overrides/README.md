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

Small languages that CLD2 cannot tag (Santali, Manipuri, Bodo, Dogri, Konkani, Maithili, Kashmiri) were measured the
same way on up to 500 pages each of [Sangraha](https://huggingface.co/datasets/ai4bharat/sangraha) verified web text.
Sangraha is already cleaned, so this shows good pages that are dropped, not junk that gets through.

## Changes

| Value | Languages | FineWeb-2 → here | Why |
|---|---|---|---|
| `alpha_ignore_punctuation` | all 15 | off → on | The Indic word tokenizers return punctuation (। , . - : \|) as words. The "words with a letter" rule then dropped about 1,150 pages that passed every other rule; about 20 of the 25 read were real news and articles. Numbers still count as words without letters. |
| `language_score` | hin_Deva | 0.692 → 0.5 | Good Hindi news scored 0.5–0.69: GlotLID splits its score between Hindi and close languages (Angika, Awadhi). Below 0.5, almost no page passes the other rules. |
| `stopwords` | tel_Telu | 9 words → 22 | The FineWeb-2 list had words from village articles (గ్రామం village, దూరంలో at a distance, కేంద్రం centre). The new list is the words found on the most Telugu pages. |
| `min_stop_words` | tam_Taml, mal_Mlym | 2 → 1 | These languages join words together, so short real news pages have few separate common words. |
| `alpha_ignore_punctuation` | mai_Deva, mni_Beng, sat_Olck, gom_Deva, brx_Deva, doi_Deva | off → on | Same as above: all 73 alpha-only drops of Manipuri, Konkani, Santali and Bodo pass with it. Dogri had only 12 pages, so it was not measured; the tokenizer issue is the same as Hindi's. |
| `stopwords` | gom_Deva | 9 words → 24 | Village-article words again (गांवांत "in the village", on 6% of pages). They dropped 37 real Goa news pages; all 37 pass with the new list. |
| `stopwords` | brx_Deva | 9 words → 17 | Bodo joins words (आसामाव, आरबनि). The new list rescues 40 of 47 dropped news pages. |

## Result on the sample (pages kept, before → after)

hin 40% → 54%, npi 58% → 68%, mar 48% → 61%, mal 31% → 48%, tam 39% → 49%, ben 55% → 63%, tel 30% → 46%,
urd 51% → 57%, snd 48% → 73%, pan 46% → 55%, ory 57% → 74%, kan 41% → 48%, guj 39% → 41%.

Gujarati gained 49 good pages but lost 32 adult pages; the adult filter is set in the main config, not here.

Result on the Sangraha sample, for pages GlotLID labels as the language (before → after): mai 219 → 310 of 350,
gom 282 → 333 of 339, brx 416 → 461 of 495, mni 357 → 387 of 399, sat 50 → 80 of 110.

A separate fix not in this folder: FineWebQualityFilter's line_punct rule now ignores trailing spaces. Sangraha lines
end with "। " and were dropped (66 Maithili, 15 Santali pages). Trafilatura output has no trailing spaces, so web
results do not change.

## Other languages

The same folder holds measured overrides of non-Indic languages (the pipeline reads any `<language>_<script>.yml`).

| Value | Language | FineWeb-2 → here | Why |
|---|---|---|---|
| `alpha_ignore_punctuation` | vie_Latn | off → on | 2,951 Vietnamese pages of 10 CC-MAIN-2024-51 WARCs: the alpha rule alone dropped 306 pages, mostly real news and government pages full of commas and dates. With it on: kept 872 → 1,165 (30% → 39%), 0 kept pages lost; about 12 of 15 pages read were real content. |
| `alpha_ignore_punctuation` | kas_Arab | off → on | Kashmiri Wikipedia, GlotCC-V1, FineWeb-2: the rule dropped real articles for the "۔" full stop. GlotCC kept 6 → 119 of 176, Wikipedia 298 → 415 of 4,097, 0 kept pages lost. |
| `alpha_ignore_punctuation` | dzo_Tibt | off → on | Bhutanese pages only (.bt / Kuensel, Wikipedia, finepdfs): the rule dropped government pages for the "།" shad. GlotCC 93 → 180 of 229, finepdfs 335 → 531 of 870, 0 lost. |
| `alpha_ignore_punctuation` | mni_Mtei | off → on | Manipuri Wikipedia: Wikipedia 1,079 → 1,188 of 10,822, 0 lost. Most remaining drops are 1-3 line stubs. |
| `line_punct_thr` | bcc_Arab | (Persian copy) 0.2 → 0.12 | Set in ../fineweb2_languages/bcc_Arab.yml. 352 GlotCC-V1 Balochi pages: 146 → 189 kept, real news. |
| `stopwords` + `alpha_ignore_punctuation` | kaz_Cyrl | 24 words → 100; off → on | 7,949 pages of the 1 TB run. The FineWeb-2 list is mostly Wikipedia-bot words and is matched case-sensitively; added 32 common Kazakh words and capitalised copies. Kept 3,482 → 3,937, 0 lost; 10 of 12 rescued samples real. |
| `alpha_ignore_punctuation` | sin_Sinh | off → on | 1 TB run: kept 1,156 → 1,505, 0 lost. About 13 of 20 rescued samples real; the rest mostly one dictionary site and product pages. |
| `alpha_ignore_punctuation` | swh_Latn | off → on | 1 TB run: kept 1,089 → 1,249, 0 lost; about 6 of 8 rescued samples real. |
| `alpha_ignore_punctuation` | uzn_Latn | off → on | 1 TB run: kept 1,268 → 1,337, 0 lost; about 16 of 20 rescued samples real. |
| `alpha_ignore_punctuation` | uzn_Cyrl | off → on | 1 TB run: kept 833 → 887, 0 lost; about 6 of 8 rescued samples real. |

Sources for the 5 low-resource languages (Wikipedia, FineWeb-2, GlotCC-V1, finepdfs): FineWeb-2 data already passed
these filters, so only the other sources show wrong drops. Excluded: finepdfs kas_Arab (mostly Iranian Persian PDFs),
finepdfs bcc_Arab (Persian), Tibetan sites labelled dzo_Tibt. Dogri (doi_Deva) needs no change: FineWeb-2 and GlotCC
keep 93-99%, and the dropped finepdfs pages are mostly Punjabi lyrics and garbled PDF text.

Tried and **not** applied: the same switch on French (42% → 52%), Chinese (35% → 41%), Portuguese (39% → 50%), Indonesian
(43% → 55%) and Thai (36% → 48%). About half of the pages it brings back there are product spec tables, menus,
search pages and footers, so these keep the FineWeb-2 value. Burmese (mya_Mymr) also keeps it: the 24 pages it
brings back in the 1 TB run are mostly dictionary lists.

## Not covered

- **Kashmiri, Dogri:** Sangraha has too few usable pages (broken Kashmiri font encoding, Dogri mostly Hindi); they
  were measured on Wikipedia / GlotCC-V1 / FineWeb-2 / finepdfs instead (see Other languages).
- **GlotLID labels:** romanised Konkani was labelled uzn_Latn (Uzbek) on 63 of 500 pages, and 99 of 500 Manipuri pages
  are romanised (mni_Latn). These go to other language folders; no alias was added.
- **Junk side for the small languages:** not measured, because Sangraha is already cleaned.
- **Language:** the pages were read for "real content vs junk", not by native speakers.
