# DataTrove Design & Scope

DataTrove is a streaming, sharded pipeline library for large-scale text data.

Its scope is deliberately narrow: put the hard distributed and isolation plumbing in the library, and keep workload-specific logic in user code. Writing a custom filter, classifier step, HTML extractor wrapper, or prompt template is cheap (especially with coding agents), and inline code is easier to inspect and adapt to your data than a framework block.

## Core principle

DataTrove handles the execution plumbing that is expensive to debug at corpus scale: deterministic sharding (`rank` / `world_size`), storage-backed resume (`completions/` markers and chunked inference checkpoints), uniform local / S3 / Hugging Face Hub (`hf://buckets/`, `hf://datasets/`) I/O, process-isolated timeouts and OOM protection (`ExtractorSandbox`), and multi-replica inference lifecycle.

Your own Python code plugs directly into that plumbing. For example, using a newer HTML extractor such as `resiliparse` does not require a PR or a new optional dependency — subclassing `BaseExtractor` in ~10 lines gives you the full timeout/OOM sandbox and stats:

```python
from datatrove.pipeline.extractors.base import BaseExtractor


class ResiliparseExtractor(BaseExtractor):
    def __init__(self, timeout: float = 1):
        super().__init__(timeout)

    def extract(self, text: str) -> str:
        from resiliparse.extract.html2text import extract_plain_text
        from resiliparse.parse.html import HTMLTree

        return extract_plain_text(HTMLTree.parse(text), main_content=True)
```

For custom transforms, filters, readers, or LLM rollouts, subclass `PipelineStep` / `BaseFilter`, pass a plain `(data, rank, world_size)` generator function, set `adapter=`, or write an async `rollout_fn` (see [README.md — Custom blocks](README.md#custom-blocks)).

## What we maintain

Existing blocks stay in DataTrove, but the bar for changes differs by component:

| Scope | Modules | Maintenance bar |
|---|---|---|
| **Active core** | `Document`, `PipelineStep`, `DataFolder` (`fsspec`), core readers (`Parquet`, `Jsonl`, `Csv`, `Warc`, `Ipc`, `HuggingFaceDataset`), core writers (`Parquet`, `Jsonl`, `HuggingFaceDatasetWriter`, `HuggingFaceBucketWriter`); `BaseExtractor` / `ExtractorSandbox`; executors (`Local`, `Slurm`, `Ray`, experimental `Jobs`) + `completions/` and stats merging; `pipeline/dedup` (`MinHash` + Rust `fast_mh3`, exact, sentence) and `pipeline/tokens`; `InferenceRunner` core (`servers/`, pooled HTTP client, chunked checkpointing). | Actively maintained and hardened for correctness, scale, and Hub/executor reliability. |
| **Reference (frozen)** | `pipeline/filters` (FineWeb, C4, Gopher, URL, FastText, language), built-in extractor wrappers (`Trafilatura`, `ReadabilityInscriptis`), `pipeline/formatters`, `pipeline/stats`, `pipeline/decont`, legacy dedup wrappers (`exact_substrings`, `bloom_filter`), and `multilingual` word tokenizers. | Kept as-is so published datasets remain reproducible. Fix real-run crashes only when they do not change filter outputs or add dependencies; do not add new heuristic filters, extractor wrappers, or language-specific dependencies. |
| **Out of scope** | New standalone workflows, YAML config frameworks, or CLI wrappers; user-level custom blocks that do not require core internals; new optional extras or heavy single-block pins; general multimodal/media pipelines (`pipeline/media` is frozen/experimental). | Not expanding. Keep these in your own repository (or as examples if maintainers ask for them). |

## When to use something else

DataTrove is built for **multi-stage, corpus-scale text pipelines**. Reach for a simpler or more specialized tool when:

- **It is a single-stage transform or inference pass:** a standalone PEP 723 `uv` script, `datasets.map`, or a dedicated batch-inference client has less overhead.
- **The primary payload is raw images, audio, or video:** DataTrove is text-first today. Document/OCR pipelines (for example, rendering pages inside an `InferenceRunner` rollout) are experimental; for general multimodal workloads, process media with a media-native tool and hand off to DataTrove once you have text.

For PR approval rules, real-run vs. synthetic edge-case standards, and changes to defaults or filter outputs, see [CONTRIBUTING.md](CONTRIBUTING.md).
