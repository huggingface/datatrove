# nl_filter: FineWeb base processing on Slurm (no dedup)

`filter_nl.py` is the first stage of `examples/fineweb.py`, with the settings in a YAML file
(`scripts/configs/filter_nl.yaml`) and without deduplication:

```
WarcReader -> URLFilter -> Trafilatura -> LanguageFilter -> GopherRepetitionFilter -> GopherQualityFilter
-> C4QualityFilter -> FineWebQualityFilter -> JsonlWriter
```

```bash
python scripts/nl_filter/filter_nl.py --config scripts/configs/filter_nl.yaml   # on the login node
```

| Folder | What is in it |
|---|---|
| `<output>/output/` | kept documents (jsonl.gz) |
| `<output>/removed/1_url/` | dropped by URLFilter |
| `<output>/removed/2_non_english/<lang>/` | dropped by LanguageFilter |
| `<output>/removed/3_gopher_rep/` | dropped by GopherRepetitionFilter |
| `<output>/removed/4_gopher_qual/` | dropped by GopherQualityFilter |
| `<output>/removed/5_c4/` | dropped by C4QualityFilter |
| `<output>/removed/6_fineweb_qual/` | dropped by FineWebQualityFilter |
| `<output>/logs/stats.json` | documents in / out of every step |

Pages that Trafilatura cannot extract text from are counted in `stats.json` but not written.

Setup once: `uv pip install -e ".[io,processing]" spacy requests aiohttp warcio`, then on a compute node download
the nltk `punkt` + `punkt_tab` data (`nltk.download(...)`). `spacy` (English word tokenizer) and `requests`/`aiohttp`
(language-ID model download) are not in the `processing` extra.
