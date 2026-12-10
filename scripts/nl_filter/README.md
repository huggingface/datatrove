# nl_filter: FineWeb filters on Slurm (no dedup)

`filter_nl.py` runs datatrove's FineWeb filters (as in `examples/fineweb.py`, without extraction and deduplication)
with `SlurmPipelineExecutor`. Settings: `scripts/configs/filter_nl.yaml`.

```bash
python scripts/nl_filter/filter_nl.py --config scripts/configs/filter_nl.yaml   # on the login node
```

Output: `<output>/kept/*.parquet` (input columns + `language`, `language_score`), `<output>/removed/<n>_<filter>/`,
`<output>/logs/stats.json` (counts per filter).

Setup once: `uv pip install -e ".[io,processing]" spacy requests aiohttp`, then on a compute node download the
nltk `punkt` + `punkt_tab` data (`nltk.download(...)`). `spacy` (English word tokenizer) and `requests`/`aiohttp`
(language-ID model download) are not in the `processing` extra.
