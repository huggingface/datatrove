# How to run the EKA pipeline

This guide takes you from Common Crawl WARC files to clean, deduplicated text, one parquet folder per language.
It covers Stage 1 (filtering) and Stage 2 (preprocessing) of the EKA pipeline. Everything runs from one command on
a Slurm login node.

```
Stage 1  WARC -> URL filter -> Trafilatura -> GlotLID -> per-language quality filters -> filtered/
Stage 2  URL dedup -> exact dedup -> MinHash near dedup -> benchmark decontamination -> PII -> doc_extractor/
```

Stage 3 (classification) is not built yet. Stage 4 (tokenization to Megatron `.idx/.bin`) is a separate run, see
[Next: tokenization](#9-next-tokenization).

## 1. What you need

- A login node of a Slurm cluster, where `sbatch`, `squeue` and `sinfo` work.
- Python 3.10 or newer, and [uv](https://docs.astral.sh/uv/).
- Internet on the login node. It downloads the GlotLID model and the benchmarks once.
- WARC files (`*.warc.gz`) in a folder that every compute node can read.
- Disk space: about 1/100 of the WARC size for the final output, and about 4 times that for the work folders and
  the dropped pages. Example: the 1 TB test gave 9 GB of output, 11 GB in `filtered/` and 27 GB in `removed/`.

## 2. Set up the code

```bash
git clone https://github.com/nickfuryavg/soket_datatrove.git
cd soket_datatrove
git checkout feat/eka-scaling
uv venv .venv --python 3.10
source .venv/bin/activate
uv pip install -e ".[io,processing,multilingual]"
```

The `multilingual` extra installs the word tokenizers of all languages. Without it, languages such as Thai, Chinese,
Burmese and the Indic languages are skipped and their pages go to `removed/.../no_tokenizer/`.

Download the GlotLID model once on the login node. Compute nodes download it if it is missing, but often they have
no internet:

```bash
python -c "from datatrove.utils.lid import GlotLID; GlotLID()"
```

## 3. Put the WARC files in place

Either use the standard layout:

```
<root>/raw/<source>/*.warc.gz        e.g. /data/eka/raw/cc/CC-MAIN-...warc.gz
```

or point `input.path` in the config at any folder that holds the files.

To download Common Crawl WARC files yourself (on a node with internet; about 1 GB per file):

```bash
python scripts/nl_filter/download_warc.py --crawl CC-MAIN-2024-51 --out <root>/raw/cc --num 20 --dry-run   # look first
python scripts/nl_filter/download_warc.py --crawl CC-MAIN-2024-51 --out <root>/raw/cc --num 1000 --spread --workers 8
```

`--spread` picks the files evenly over the whole crawl instead of the first ones. Files already there are skipped,
so an interrupted download is resumed by running the same command again.

## 4. Make your own config

Copy the config and edit the copy. Don't edit the one in the repo, because others use it.

```bash
cp scripts/configs/filter_nl_multilingual.yaml my_run.yaml
```

The repo config has `/path/to/...` in place of real folders. **Replace all of them**; the run refuses to start
while one is left (decontamination paths only matter when decontamination is on):

| Key | What to put |
|---|---|
| `input.root` | Your data root (`<root>/raw/<source>/`) |
| `input.path` | Optional: uncomment it to read the WARC files from another folder than `<root>/raw/<source>/` |
| `input.source` | A short name for the data, e.g. `cc` |
| `output` | An empty folder for all results. Keep the same one for every later batch |
| `run_name` | A new name for every batch, e.g. `batch_2027-01-10` |
| `decontamination.index` | Where to keep the benchmark index, e.g. `<output>/../decontam_index` |
| `decontamination.benchmarks` | The `/path/to/benchmarks/...` entries: your benchmark folders (see [step 5](#5-benchmarks-for-decontamination)) |
| `slurm.venv_path` | `<your clone>/.venv/bin/activate` |
| `slurm.job_name` | Anything you will recognise in `squeue` |

These keys usually need a look:

| Key | Default | When to change |
|---|---|---|
| `slurm.tasks` | 1000 | At most the number of WARC files. Keep it the same when you re-run a batch |
| `slurm.partition` | `defq` | The partition name **without** the `*` that `sinfo` shows |
| `slurm.sbatch_args` | `{}` | e.g. `{nodelist: "node[01-04]"}` to use only some nodes |
| `slurm.avoid_nodes` | 4 nodes | Nodes that were slow on our cluster. Set `[]` on another cluster |
| `slurm.cpus_per_task`, `mem_per_cpu_gb` | 1, 10 | A task uses one CPU and up to ~7.6 GB. Raise the memory if tasks fail with out-of-memory errors |
| `dedup.tasks` | per language | Raise it for a whole crawl (e.g. `eng_Latn: 1000`) |
| `dedup.cluster_cpus_per_task`, `cluster_mem_per_cpu_gb` | 4, 4 | For a whole crawl use 8 and 25 |
| `languages` | 39 labels | The language list (see the comments in the config) |
| `input.limit` | -1 | e.g. 2000 for a quick test run |

Leave the filter settings as they are (`language_configs`, `language_overrides`, `adult_filter`,
`gambling_filter`, `min_script_share`, `pii`). They are tuned and tested; see
[indic_overrides/README.md](../scripts/configs/indic_overrides/README.md).

## 5. Benchmarks for decontamination

Decontamination removes text of evaluation benchmarks from the output, so that the model is not trained on test
answers. It needs the benchmark files. You have two choices:

- **Use existing folders:** list them under `decontamination.benchmarks`, each with `name_by: file` (one benchmark
  per file) or `name_by: folder` (one benchmark per sub-folder).
- **Download them:** set `decontamination.download: true`. The benchmarks in
  [decontam_benchmarks.yaml](../scripts/configs/decontam_benchmarks.yaml) are downloaded on the login node into
  the folders listed. Some datasets are gated: accept their terms on huggingface.co, then
  `export HF_TOKEN=<your token>` (or `hf auth login`) before you run.

The eval team's lm-eval benchmark files (about 1,440 tasks) are not on Hugging Face. The first entry of
`decontamination.benchmarks` in the repo config points to where they are on our cluster; see the comment at the
top of `decontam_benchmarks.yaml`.

You don't need to build the index yourself. The run checks it and, if it is missing or out of date, submits a job
that builds it first.

To switch decontamination off, set `decontamination.enabled: false`.

## 6. Check, then run

All commands run on the login node, from the repo folder, with the venv active.

```bash
# only the checks: config, input files, language configs, venv, GlotLID, partition and nodes. Submits nothing
python scripts/nl_filter/filter_nl_multilingual.py --config my_run.yaml --check

# the run: submits all Slurm jobs of Stage 1 and Stage 2, then returns
python scripts/nl_filter/filter_nl_multilingual.py --config my_run.yaml
```

If `sbatch` is not found, add the Slurm binaries to `PATH` and set `SLURM_CONF` as your cluster documents.

Follow the jobs with `squeue -u $USER`. Write the report at any time with:

```bash
python scripts/nl_filter/filter_nl_multilingual.py --config my_run.yaml --report
# -> <output>/logs/<source>/<run_name>/report.md
```

The report lists every job, the tasks that failed with their last error, and per language the pages kept, the
pages dropped by each rule, the duplicates removed and the final count. The finish job writes it too, when
everything is done.

**If something fails,** fix the cause and run the same command again. Finished tasks are skipped, so only the
failed ones run. Keep `run_name` and `slurm.tasks` the same.

Size of a run: the 1 TB test (1,000 WARC files) ran Stage 1 as 1,000 tasks, about 30 minutes each on one CPU. How
long it takes depends on how many nodes are free.

## 7. What you get

All under `output`:

| Folder | What is in it |
|---|---|
| `doc_extractor/<source>/<language>/<run_name>/*.parquet` | **The final result**: columns `text`, `id`, `metadata` (url, date, language, language_score, ...) |
| `filtered/<source>/<run_name>/<language>/` | Pages after Stage 1, before dedup |
| `removed/<source>/<run_name>/<reason>/<language>/` | Every dropped page with its reason (gzip jsonl; read with `zcat`) |
| `logs/<source>/<run_name>/` | Slurm logs, stats, `manifest.json` (config, code version, input files), `report.md` |
| `url_index/`, `exact_index/`, `minhash_index/` | Hashes of all batches so far, used to deduplicate new batches |
| `history.jsonl` | One line per batch |

`removed/` reasons: `url`, `wrong_script`, `adult`, `gambling`, `language_score`, `gopher_rep`, `fineweb_qual`,
`gopher_qual`, `c4` (English only), `not_selected` (not one of the chosen languages), `url_dedup`,
`exact_dedup`, `near_dedup`, `decontam`.

After a batch is complete and checked, you can free the work folders (`filtered/` and `minhash/` of that batch):

```bash
python scripts/nl_filter/filter_nl_multilingual.py --config my_run.yaml --clean --dry-run   # show what goes
python scripts/nl_filter/filter_nl_multilingual.py --config my_run.yaml --clean
```

## 8. More data later

For each new batch, use the same `output` and a **new** `run_name`, then run the same command. The new pages are
also deduplicated against all earlier batches (`dedup.incremental: true`), so only new pages reach
`doc_extractor/`. Only one batch can be in dedup at a time: a second one is refused until the first finishes
(`--force` overrides this; use it only if the first batch is dead).

Non-web data (books, Wikipedia dumps, ...) that is already plain text: set `input.type: non_web` and
`input.format: jsonl` or `parquet`. It skips the URL filter and Trafilatura.

## 9. Next: tokenization

```bash
python scripts/megatron_tokenize/tokenize_megatron.py --per-folder --id-key id --quality-key none \
    --input <output>/doc_extractor/<source> --idxbin <idxbin folder>
```

This gives one Megatron dataset per language and batch. See "Tokenizing for Megatron" in the
[README](../README.md#tokenizing-for-megatron).

## 10. Known limits

- **PII:** emails and IP addresses are always masked. Phone numbers are masked in Indian formats, when written
  with a `+` country code, and when written in groups after a trunk 0 (`0812 5985 1001`, `028 3829 1234`). A
  local number written as one run of digits (`081259851001`) stays, and so do bank account numbers.
- **Weak languages:** Sindhi, Balochi and Dzongkha pages are often another language (Chinese machine
  translation, Persian or Urdu, Tibetan). Read samples before you use them.
- **Small languages:** Common Crawl has very little Bodo, Dogri, Kashmiri, Konkani, Manipuri and Santali text; the
  1 TB test kept fewer than 25 pages of each. These languages need other sources.
- **Decontamination** covers English and Indic benchmarks. Benchmarks for the other foreign languages are not in
  the list yet.

## Results of the 1 TB test (CC-MAIN-2024-51, 1,000 WARC files)

| Step | Pages left |
|---|---|
| WARC | 28,617,820 |
| URL filter | 28,377,893 |
| Trafilatura | 27,148,106 |
| One of the 39 languages | 15,427,285 |
| Per-language quality filters | 5,253,967 |
| URL dedup | 5,252,566 |
| Exact dedup | 4,808,773 |
| Near dedup | 4,516,207 |
| Decontamination + PII (final) | 4,515,085 |

That run was made before the current gambling and adult filters, which drop about 29,000 more spam and porn pages
on the same data.
