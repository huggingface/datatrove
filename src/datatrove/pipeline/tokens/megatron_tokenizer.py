import hashlib
import json
import re
import struct
from array import array
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from datatrove.data import Document, DocumentsPipeline
from datatrove.io import DataFolder, DataFolderLike, get_datafolder, open_file
from datatrove.pipeline.base import PipelineStep
from datatrove.utils._import_utils import check_required_dependencies
from datatrove.utils.batching import batched
from datatrove.utils.logging import logger
from datatrove.utils.tokenization import PipelineStepWithTokenizer, load_tokenizer


_INDEX_HEADER = b"MMIDIDX\x00\x00"


class MegatronTokenizedFile:
    """Class to write tokenized documents to local/remote folders.
        Handles writing the tokenized document and an index file with specific metadata.

        Inspired by https://github.com/NVIDIA/NeMo/blob/062532770dbe790e73637dcd0926d964628cbaa5/nemo/collections/nlp/data/language_modeling/megatron/indexed_dataset.py#L380-L591

    Args:
        output_folder (DataFolderLike): the output folder where to save the tokenized documents
        filename (str): the filename to use
        upload_block_size (int): the fsspec size of the upload block for remote filesystems (S3)
        token_size (int): size of each token, in bytes

    """

    def __init__(
        self,
        output_folder: DataFolderLike,
        filename: str,
        upload_block_size: int | None = None,
        token_size: int = 2,
    ):
        self.output_folder = get_datafolder(output_folder)
        # compact per-document index (4 + 8 bytes per document; Python lists of ints took ~45)
        self.sequence_lengths = array("i")
        self.filename = filename
        self.upload_block_size = upload_block_size
        self.token_size = token_size
        self.token_dtype = np.int32 if token_size == 4 else np.uint16
        self.token_dtype_code = (
            4 if token_size == 4 else 8
        )  # NOTE(tj.solergibert) Megatron needs this dtype code in the .idx file | https://github.com/NVIDIA/Megatron-LM/blob/64cbae55ac85cd73fbadbc3c0d715c8123c5e13b/megatron/core/datasets/indexed_dataset.py#L41
        self.document_indices = array("q", [0])  # NOTE(tj.solergibert) Megatron needs this document_indices field

        self.bin_file = self.output_folder.open(f"{self.filename}.bin", mode="wb", block_size=upload_block_size)

    def __len__(self):
        return (
            int(np.frombuffer(self.sequence_lengths, dtype=np.int32).sum(dtype=np.int64))
            if self.sequence_lengths
            else 0
        )

    def close(self):
        """Close the files and save the .bin & .idx files"""

        # Save .bin file
        self.bin_file.close()

        # Save .idx file
        # This file has:
        ## 9 Bytes from the _INDEX_HEADER
        ## 8 Byte of metadata (Just a "1")
        ## 1 Byte from the token_dtype_code
        ## 8 Bytes from the number of sequences
        ## 8 Bytes from the number of documents
        ## 8 Bytes from the initial document index
        ## 20 Bytes for every sequence/document
        ### 4 Bytes from the sequence length
        ### 8 bytes from the sequence offset
        ### 8 Bytes from the document index
        # So, if the .bin contains tokens from 35000 text sequences/documents, the .idx will have
        # 9+8+1+8+8+8+20*35000 = 700042 Bytes
        self.idx_file = self.output_folder.open(f"{self.filename}.idx", mode="wb", block_size=self.upload_block_size)
        # Index Header
        self.idx_file.write(_INDEX_HEADER)
        # Version
        self.idx_file.write(struct.pack("<Q", 1))
        # Numeric code for the DType
        self.idx_file.write(struct.pack("<B", self.token_dtype_code))

        lengths = (
            np.frombuffer(self.sequence_lengths, dtype=np.int32) if self.sequence_lengths else np.zeros(0, np.int32)
        )
        sequence_pointers = self._sequence_pointers(lengths)

        # Number of sequences in the dataset
        sequence_count = len(self.sequence_lengths)
        self.idx_file.write(struct.pack("<Q", sequence_count))

        # Number of documents in the dataset
        document_count = len(self.document_indices)
        self.idx_file.write(struct.pack("<Q", document_count))

        # Number of tokens per sequence
        self.idx_file.write(lengths.tobytes(order="C"))

        # Byte offsets for all sequences
        self.idx_file.write(sequence_pointers.tobytes(order="C"))
        del sequence_pointers

        # Sequence indices marking the end of each document
        self.idx_file.write(np.frombuffer(self.document_indices, dtype=np.int64).tobytes(order="C"))

        # Close
        self.idx_file.close()

    def _sequence_pointers(self, sequence_lengths) -> np.ndarray:
        """Build the sequence pointers per the sequence lengths and dtype size

        Args:
            sequence_lengths: The length of each sequence

        Returns:
            np.ndarray: The pointer (int64 byte offset) to the beginning of each sequence
        """
        lengths = np.asarray(sequence_lengths, dtype=np.int64)
        if not len(lengths):
            return np.zeros(0, dtype=np.int64)
        return np.concatenate(([0], np.cumsum(lengths[:-1]))).astype(np.int64) * self.token_size

    def write(self, tokens: list[int]):
        """Write tokens to the files.

        Args:
            tokens (list[int]): the tokens to write
        """

        np_array = np.array(tokens, dtype=self.token_dtype)
        self.bin_file.write(np_array.tobytes(order="C"))
        self.sequence_lengths.append(np_array.size)
        self.document_indices.append(
            len(self.sequence_lengths)
        )  # NOTE(tj.solergibert) Megatron needs this document_indices field


def get_output_filename(save_filename, rank: int, name: str, sub_rank: int = None):
    """Get an output filename for the rank."""
    return "_".join([x for x in [save_filename, f"{rank:05d}", f"{name}"] if x])


class MegatronDocumentTokenizer(PipelineStepWithTokenizer):
    """Tokenize the documents in the pipeline using the HuggingFace fast tokenizers library.
        This pipeline step saves the tokenized documents locally/remotely in a set of files.

    Args:
        output_folder (DataFolderLike): the output folder where to save the tokenized documents
        save_filename (str): the filename to use for the final tokenized files (default: None – use the default filename)
        tokenizer_name_or_path (str): the name or path of the tokenizer to use, from the HuggingFace tokenizers library (default: "gpt2")
        eos_token (str): whether to add the EOS token after each document (default: "<|endoftext|>")
        batch_size (int): batch size for tokenization (default: 1000)
        upload_block_size (int | None): the fsspec size of the upload block for remote filesystems (S3)
            You can set this if your s3 uploads are failing because of "Part number must be an integer between 1 and 10000, inclusive".
            Example: 20 * 2**20 (20MB)
    """

    name = "✍️ Writer"
    type = "🔢 - TOKENIZER"

    def __init__(
        self,
        output_folder: DataFolderLike,
        save_filename: str = None,  # If defined, the final output filename will be this
        tokenizer_name_or_path: str = "gpt2",  # Tokenizer to use, from HF or a local
        eos_token: str = "<|endoftext|>",  # Whether to add the EOS token after each document
        batch_size: int = 10000,  # Batch size for tokenization
        upload_block_size: int | None = None,
        # You can set this if your s3 uploads are failing because of "Part
        # number must be an integer between 1 and 10000, inclusive". Example: 20 * 2**20 (20MB)
    ):
        super().__init__(tokenizer_name_or_path, eos_token)

        self.output_folder = get_datafolder(output_folder)
        self.save_filename = save_filename
        self.batch_size = batch_size
        self.upload_block_size = upload_block_size

    def write_tokens(self, data: DocumentsPipeline, filename: str):
        """Tokenize documents with the tokenizer in batches and write the tokens to a file.

        Args:
            data (DocumentsPipeline): the documents to process
            filename (str): the filename to use for the output file
        """
        from tokenizers import Encoding

        unshuff = MegatronTokenizedFile(
            self.output_folder,
            filename,
            upload_block_size=self.upload_block_size,
            token_size=self.token_size,
        )
        # Tokenize document's text in batches to go faster
        for batch in batched(data, self.batch_size):
            with self.track_time(unit="batch"):
                encoded_batch: list[Encoding] = self.tokenizer.encode_batch([document.text for document in batch])
                for encoded in encoded_batch:
                    tokens = encoded.ids
                    # Write bytes to disk
                    unshuff.write(tokens)
                    # Save stats
                    self.stat_update("tokens", value=len(tokens))
        unshuff.close()
        return unshuff

    def run(self, data: DocumentsPipeline, rank: int = 0, world_size: int = 1) -> DocumentsPipeline:
        """Main method to run the Megatron tokenization.
            We first batch tokenize the documents and write them to a file.

        Args:
            data: DocumentsPipeline
                The data to be processed as a Generator typically created by a Reader initial pipeline step
            rank: int
                The rank of the process
            world_size: int
                The total number of processes
        """
        prefix_filename = get_output_filename(self.save_filename, rank, "tokens")
        logger.info(f'Tokenizing in "{prefix_filename}"...')
        outputfile: MegatronTokenizedFile = self.write_tokens(data, prefix_filename)
        if len(outputfile) == 0:
            logger.warning("No data saved.")
            return


# ---------------------------------------------------------------------------------------------------------------------
# MegatronTokenizer: SentencePiece `.model` or HuggingFace `tokenizer.json` -> Megatron .bin/.idx (+ tokenized parquet)
# ---------------------------------------------------------------------------------------------------------------------

_SIZE_UNITS = {
    "": 1,
    "b": 1,
    "k": 1000,
    "kb": 1000,
    "ki": 1024,
    "kib": 1024,
    "m": 1000**2,
    "mb": 1000**2,
    "mi": 1024**2,
    "mib": 1024**2,
    "g": 1000**3,
    "gb": 1000**3,
    "gi": 1024**3,
    "gib": 1024**3,
    "t": 1000**4,
    "tb": 1000**4,
    "ti": 1024**4,
    "tib": 1024**4,
}
_SIZE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*([a-zA-Z]*)")

_MAX_LIST_OFFSET = np.iinfo(np.int32).max  # largest token count of one parquet row group built from numpy

EMPTY_TEXT_FLAG = "_empty_text"
"""Metadata flag set by `EmptyTextAdapter` on rows whose text is empty or missing (they are skipped and counted)."""

TOKENIZER_BACKENDS = ("auto", "sentencepiece", "huggingface")


def parse_size(value: str | int | None) -> int | None:
    """Parse a human readable size into bytes.

    Args:
        value: e.g. ``"20GB"`` (20 * 1000**3), ``"16GiB"`` (16 * 1024**3), ``"500MB"``, ``"1.5MB"`` or a number of
            bytes. ``None``, ``""``, ``"0"`` and ``0`` all mean "no limit".

    Returns:
        The size in bytes, or ``None`` for no limit.

    Raises:
        ValueError: if the value is negative, has an unknown unit or cannot be parsed.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"invalid size {value!r}; examples: 20GB, 16GiB, 500MB, 21474836480")
    if isinstance(value, int):
        if value < 0:
            raise ValueError(f"invalid size {value!r}: must not be negative")
        return value or None
    text = str(value).strip()
    if not text:
        return None
    match = _SIZE_RE.fullmatch(text)
    if not match or match.group(2).lower() not in _SIZE_UNITS:
        raise ValueError(f"invalid size {value!r}; examples: 20GB, 16GiB, 500MB, 21474836480")
    return int(float(match.group(1)) * _SIZE_UNITS[match.group(2).lower()]) or None


def quality_bucket(label: Any) -> str:
    """Map a quality label to an output bucket.

    ``"high"`` and ``"medium"`` go to ``"high"``; anything else (``"low"``, ``None``, unknown labels) goes to ``"low"``.
    Case and surrounding spaces are ignored, so ``"High"`` and ``" MEDIUM "`` both give ``"high"``.

    Args:
        label: the raw label, usually ``doc.metadata["quality_label"]``.

    Returns:
        ``"high"`` or ``"low"``.
    """
    return "high" if str(label).lower().strip() in ("high", "medium") else "low"


class EmptyTextAdapter:
    """Reader adapter that keeps rows with empty or missing text, so they can be counted instead of silently dropped.

    Datatrove readers drop documents without text before any later step sees them. This adapter gives such rows a
    placeholder text and sets ``metadata[EMPTY_TEXT_FLAG] = True``; `MegatronTokenizer` then skips them and counts
    them in ``documents_skipped``, so ``input rows == documents written + documents skipped``.

    Args:
        metadata_keys: input columns to keep as metadata (default: only ``quality_label``). ``None`` keeps all of them.

    Example:
        ``ParquetReader("in/", id_key="uuid", adapter=EmptyTextAdapter())``
    """

    def __init__(self, metadata_keys: Sequence[str] | None = ("quality_label",)):
        self.metadata_keys = None if metadata_keys is None else tuple(metadata_keys)

    def __call__(self, reader: Any, data: dict, path: str, id_in_file: int | str) -> dict:
        """Convert one input row into a document dict (called by the reader as ``adapter(data, path, id_in_file)``).

        Args:
            reader: the reader this adapter is bound to (gives ``text_key`` and ``id_key``).
            data: the raw row.
            path: the source file.
            id_in_file: the row's position in the file.

        Returns:
            A dict with ``text``, ``id`` and ``metadata``.
        """
        text = data.pop(reader.text_key, None)
        doc_id = data.pop(reader.id_key, None)
        if doc_id is None:
            doc_id = f"{path}/{id_in_file}"
        if self.metadata_keys is None:
            metadata = dict(data)
        else:
            metadata = {key: data.get(key) for key in self.metadata_keys}
        if not isinstance(text, str) or not text:
            text = " "
            metadata[EMPTY_TEXT_FLAG] = True
        return {"text": text, "id": str(doc_id), "metadata": metadata}


def _file_sha256(path: str) -> str | None:
    """sha256 of a (local or remote) file, or None if it cannot be opened (e.g. a HF hub tokenizer name)."""
    try:
        with open_file(path, "rb") as f:
            digest = hashlib.sha256()
            for chunk in iter(lambda: f.read(1 << 20), b""):
                digest.update(chunk)
            return digest.hexdigest()
    except (OSError, ValueError, TypeError):
        return None


class _SentencePieceBackend:
    """SentencePiece `.model` (exact ids of the original EKA Tokenisation pipeline with sentencepiece 0.2.1)."""

    name = "sentencepiece"

    def __init__(self, path: str, num_threads: int = -1):
        import sentencepiece as spm

        with open_file(path, "rb") as f:
            self.sp = spm.SentencePieceProcessor(model_proto=f.read())
        self.num_threads = num_threads
        self.version = spm.__version__
        if self.version != "0.2.1":
            logger.warning(f"sentencepiece {self.version}: ids may differ from data made with 0.2.1 (0.2.2 does)")
        self.vocab_size = self.sp.vocab_size()

    def special_token_ids(self) -> tuple[int, int]:
        """(bos, eos) ids stored in the model."""
        return self.sp.bos_id(), self.sp.eos_id()

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        """Encode texts without BOS/EOS."""
        return self.sp.encode(texts, num_threads=self.num_threads)


class _HuggingFaceBackend:
    """HuggingFace `tokenizer.json` (or hub name), made safe for raw pretraining text.

    With ``protect_special_tokens`` (default), special/added tokens such as ``<EOS>``, ``<user>``, ``<think>`` or
    ``<tool_call>`` that appear *inside the text* are tokenized as ordinary text, never as their id. Text is encoded
    with a copy of the tokenizer in which:
      1. the added-token table is empty, so nothing in the text is matched as an added/special token;
      2. Unigram models only: the added tokens' pieces in the model vocab are renamed to a string that cannot occur
         in text (the unknown-token piece is kept). HF conversions of SentencePiece models keep these pieces as
         ordinary vocab entries (SentencePiece marks them "control" and never emits them), so without this the
         splitter itself would still produce them. Scores are left alone, so unknown characters are handled as before.
    The original tokenizer is kept unchanged for the vocab size, token ids and decoding, and the file on disk is never
    changed. Ids of ordinary pieces are the same in both, so the output decodes with the original tokenizer.
    """

    name = "huggingface"

    def __init__(
        self,
        name_or_path: str,
        protect_special_tokens: bool = True,
        keep_reference: bool = True,
        lookup_tokens: Sequence[str] = (),
    ):
        """Load the tokenizer.

        Args:
            name_or_path: ``tokenizer.json`` path or HF hub name.
            protect_special_tokens: encode with the protected copy (see the class docstring).
            keep_reference: keep the original tokenizer (``reference``) for ids and decoding. With ``False`` it is
                released before the protected copy is built (about half the memory); only the vocab size and the
                ids of ``lookup_tokens`` stay available through `token_id`.
            lookup_tokens: tokens whose ids `token_id` must answer when the reference is not kept.
        """
        from tokenizers import Tokenizer
        from tokenizers import __version__ as tokenizers_version

        self.reference = load_tokenizer(name_or_path)
        self.vocab_size = self.reference.get_vocab_size(with_added_tokens=True)
        self._token_ids = {token: self.reference.token_to_id(token) for token in lookup_tokens if token is not None}
        config = json.loads(self.reference.to_str())
        added = config.get("added_tokens", [])
        self.special_ids = {token["id"] for token in added}
        self.tokenizer = self.reference
        if protect_special_tokens and added and not keep_reference:
            self.reference = self.tokenizer = None  # free it before building the copy, so its memory is reused
        if protect_special_tokens and added:
            model = config.get("model", {})
            if model.get("type") == "Unigram":
                vocab, unk_id = model["vocab"], model.get("unk_id")
                for token_id in self.special_ids:
                    if token_id < len(vocab) and token_id != unk_id:
                        vocab[token_id][0] = f"\x00datatrove-unreachable-{token_id}\x00"
            else:
                logger.warning(
                    f"{model.get('type')} model: only the added-token matcher is disabled; check the output for "
                    "special ids (verify_megatron_output does)"
                )
            config["added_tokens"] = []
            self.tokenizer = Tokenizer.from_str(json.dumps(config))
        self.version = tokenizers_version

    def token_id(self, token: str) -> int | None:
        """Id of a token string in the original tokenizer, or None if it is not in the vocab.

        Raises:
            KeyError: if the reference was released and ``token`` was not in ``lookup_tokens``.
        """
        if self.reference is not None:
            return self.reference.token_to_id(token)
        if token not in self._token_ids:
            raise KeyError(f"{token!r} was not looked up before the reference tokenizer was released")
        return self._token_ids[token]

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        """Encode texts without the tokenizer's own post-processing (BOS/EOS are added by the step)."""
        return [encoding.ids for encoding in self.tokenizer.encode_batch(texts, add_special_tokens=False)]


class _ParquetBucketWriter:
    """Writes (uuid, tokens, num_tokens) rows to ``tokenized_<rank>_<part>.parquet``, ``rows_per_file`` per file."""

    def __init__(self, folder: DataFolder, rank: int, rows_per_file: int, row_group_size: int):
        import pyarrow as pa

        self.pa = pa
        self.folder = folder
        self.rank = rank
        self.rows_per_file = rows_per_file
        self.row_group_size = row_group_size
        self.schema = pa.schema([("uuid", pa.string()), ("tokens", pa.list_(pa.int64())), ("num_tokens", pa.int64())])
        self.part = 0
        self.file = self.writer = None
        self.rows_in_file = 0
        self.buffer: list[tuple[str, np.ndarray]] = []
        self.rows = 0
        self.files: list[str] = []

    def _open(self) -> None:
        import pyarrow.parquet as pq

        name = f"tokenized_{self.rank:05d}_{self.part:04d}.parquet"
        self.file = self.folder.open(name, "wb")
        self.writer = pq.ParquetWriter(self.file, self.schema, compression="zstd")
        self.files.append(name)
        self.part += 1
        self.rows_in_file = 0

    def _flush(self) -> None:
        if not self.buffer:
            return
        if self.writer is None:
            self._open()
        self.writer.write_table(self._table(), row_group_size=self.row_group_size)
        self.rows_in_file += len(self.buffer)
        self.buffer = []
        if self.rows_in_file >= self.rows_per_file:
            self._close_file()

    def _close_file(self) -> None:
        if self.writer is not None:
            self.writer.close()
            self.file.close()
        self.file = self.writer = None
        self.rows_in_file = 0  # the next file starts empty (otherwise its first row becomes its own row group)

    def _table(self):
        """The buffered rows as an Arrow table, built from numpy (values + offsets) instead of Python lists."""
        pa = self.pa
        uuids = [uuid for uuid, _ in self.buffer]
        arrays = [tokens for _, tokens in self.buffer]
        lengths = np.fromiter((len(a) for a in arrays), np.int64, len(arrays))
        offsets = np.concatenate(([0], np.cumsum(lengths)))
        if offsets[-1] > _MAX_LIST_OFFSET:  # beyond 32-bit list offsets: let Arrow build it from lists
            return pa.table(
                {"uuid": uuids, "tokens": [a.tolist() for a in arrays], "num_tokens": lengths.tolist()},
                schema=self.schema,
            )
        values = np.concatenate(arrays).astype(np.int64, copy=False) if arrays else np.zeros(0, np.int64)
        tokens = pa.ListArray.from_arrays(pa.array(offsets.astype(np.int32)), pa.array(values))
        return pa.Table.from_arrays([pa.array(uuids, pa.string()), tokens, pa.array(lengths)], schema=self.schema)

    def write(self, uuid: str, tokens: np.ndarray | list[int]) -> None:
        """Buffer one row; flush a row group when it is full or the current file has no room left."""
        self.buffer.append((uuid, np.asarray(tokens, dtype=np.int64)))
        self.rows += 1
        room = self.rows_per_file - self.rows_in_file
        if len(self.buffer) >= min(self.row_group_size, room):
            self._flush()

    def close(self) -> None:
        """Flush what is left and close the current file."""
        self._flush()
        self._close_file()


class MegatronTokenizer(PipelineStep):
    """Tokenize documents and write Megatron ``.bin/.idx`` (and optionally a tokenized parquet) in one pass.

    Unlike `MegatronDocumentTokenizer`, this step:
      - works with a SentencePiece ``.model`` *or* a HuggingFace ``tokenizer.json`` (``tokenizer_backend``);
      - writes every document as ``[BOS] + ids + [EOS]`` (int32 when the vocab is larger than 65536);
      - keeps special tokens written inside the text as plain text (HF backend, ``protect_special_tokens``);
      - splits documents into buckets (``high`` / ``low`` from ``quality_label`` by default, or ``bucket_fn``);
      - skips documents shorter than ``min_tokens`` (including BOS/EOS) and rows marked empty by
        `EmptyTextAdapter`, and counts them;
      - starts a new ``.bin/.idx`` shard when the next document would push it past ``target_shard_size``;
      - writes ``<output>/manifests/<rank>.json`` with the counts, shards, tokenizer and its sha256.

    Output, per task (rank) and bucket::

        <output_folder>/<bucket>/<rank:05d>_<shard:04d>.bin / .idx / .uuids.txt   [BOS] + ids + [EOS]
        <parquet_folder>/<bucket>/tokenized_<rank:05d>_<part:04d>.parquet         uuid, tokens, num_tokens (no BOS/EOS)
        <output_folder>/manifests/<rank:05d>.json

    Args:
        output_folder: where the ``.bin/.idx`` shards and manifests go.
        tokenizer_name_or_path: path to a SentencePiece ``.model`` or a HF ``tokenizer.json`` (or a HF hub name).
        parquet_folder: also write the tokenized parquet here (``None`` = do not write it).
        tokenizer_backend: ``"auto"`` (``.model`` -> sentencepiece, anything else -> huggingface),
            ``"sentencepiece"`` or ``"huggingface"``.
        bos_id: BOS id written before each document.
        eos_id: EOS id written after each document.
        vocab_size: expected vocab size, checked against the tokenizer (``None`` = take it from the tokenizer).
        bos_token: HF backend only: if set, its id must equal ``bos_id``.
        eos_token: HF backend only: if set, its id must equal ``eos_id``.
        protect_special_tokens: HF backend only: special tokens inside the text are tokenized as plain text.
        tokenizer_sha256: if set, the tokenizer file must have this sha256 (pins the exact file).
        quality_key: metadata key used for the high/low split (``None`` = no split, everything in ``default_bucket``).
        bucket_fn: custom ``Document -> bucket name`` function; overrides ``quality_key``.
        default_bucket: bucket used when there is no split.
        min_tokens: skip documents with fewer tokens than this, counting BOS and EOS (minimum 3).
        batch_size: texts encoded per tokenizer call.
        spm_threads: sentencepiece threads per worker (-1 = sentencepiece default); ``num_threads`` overrides it.
        num_threads: tokenizer threads per task, for both backends (sentencepiece ``num_threads``, HF
            ``RAYON_NUM_THREADS``). ``None`` = each library's default (all CPUs). Only speed changes, never the ids.
        parquet_rows_per_file: rows per tokenized parquet file.
        parquet_row_group_size: rows per parquet row group.
        save_uuids: write a ``.uuids.txt`` next to each shard (document order).
        target_shard_size: max ``.bin`` size per shard, e.g. ``"20GB"``, ``"16GiB"``; ``None``/``""``/``0`` = one shard
            per task and bucket. Documents are never split.
        upload_block_size: fsspec upload block size for remote filesystems.
    """

    name = "✍️ Megatron .bin/.idx (SentencePiece / HF)"
    type = "🔢 - TOKENIZER"
    _requires_dependencies = ["pyarrow"]

    def __init__(
        self,
        output_folder: DataFolderLike,
        tokenizer_name_or_path: str,
        parquet_folder: DataFolderLike | None = None,
        tokenizer_backend: str = "auto",
        bos_id: int = 1,
        eos_id: int = 2,
        vocab_size: int | None = None,
        bos_token: str | None = None,
        eos_token: str | None = None,
        protect_special_tokens: bool = True,
        tokenizer_sha256: str | None = None,
        quality_key: str | None = "quality_label",
        bucket_fn: Callable[[Document], str] | None = None,
        default_bucket: str = "all",
        min_tokens: int = 3,
        batch_size: int = 1000,
        spm_threads: int = -1,
        num_threads: int | None = None,
        parquet_rows_per_file: int = 10000,
        parquet_row_group_size: int = 2048,
        save_uuids: bool = True,
        target_shard_size: str | int | None = "20GB",
        upload_block_size: int | None = None,
    ):
        super().__init__()
        if tokenizer_backend not in TOKENIZER_BACKENDS:
            raise ValueError(f"tokenizer_backend must be one of {TOKENIZER_BACKENDS}, got {tokenizer_backend!r}")
        if tokenizer_backend == "auto":
            tokenizer_backend = "sentencepiece" if str(tokenizer_name_or_path).endswith(".model") else "huggingface"
        if tokenizer_backend == "sentencepiece":
            check_required_dependencies(self.__class__.__name__, ["sentencepiece"])
        if bos_id == eos_id:
            raise ValueError(f"bos_id and eos_id must differ, both are {bos_id}")
        if min_tokens < 3:
            raise ValueError(f"min_tokens must be >= 3 (BOS + at least one token + EOS), got {min_tokens}")
        for arg, value in (
            ("batch_size", batch_size),
            ("parquet_rows_per_file", parquet_rows_per_file),
            ("parquet_row_group_size", parquet_row_group_size),
        ):
            if value < 1:
                raise ValueError(f"{arg} must be >= 1, got {value}")
        if not (default_bucket and "/" not in default_bucket):
            raise ValueError(f"invalid default_bucket {default_bucket!r}")
        self.output_folder = get_datafolder(output_folder)
        self.parquet_folder = get_datafolder(parquet_folder) if parquet_folder else None
        self.tokenizer_name_or_path = str(tokenizer_name_or_path)
        self.tokenizer_backend = tokenizer_backend
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.vocab_size = vocab_size
        self.bos_token = bos_token
        self.eos_token = eos_token
        self.protect_special_tokens = protect_special_tokens
        self.tokenizer_sha256 = tokenizer_sha256.lower() if tokenizer_sha256 else None
        self.quality_key = quality_key
        self.bucket_fn = bucket_fn
        self.default_bucket = default_bucket
        self.min_tokens = min_tokens
        self.batch_size = batch_size
        if num_threads is not None and num_threads < 1:
            raise ValueError(f"num_threads must be >= 1 or None, got {num_threads}")
        self.spm_threads = spm_threads
        self.num_threads = num_threads
        self.parquet_rows_per_file = parquet_rows_per_file
        self.parquet_row_group_size = parquet_row_group_size
        self.save_uuids = save_uuids
        self.target_shard_bytes = parse_size(target_shard_size)
        self.upload_block_size = upload_block_size

    def load_tokenizer(self) -> _SentencePieceBackend | _HuggingFaceBackend:
        """Load the tokenizer and check it against the configured sha256, vocab size and BOS/EOS ids.

        Called inside `run` (tokenizers are not sent to the workers). Also useful to check a config up front.

        Returns:
            The tokenizer backend.

        Raises:
            ValueError: if the file, vocab size or BOS/EOS ids do not match the configuration.
        """
        if self.tokenizer_sha256:
            actual = _file_sha256(self.tokenizer_name_or_path)
            if actual != self.tokenizer_sha256:
                raise ValueError(
                    f"tokenizer {self.tokenizer_name_or_path} sha256 is {actual}, expected {self.tokenizer_sha256}"
                )
        if self.tokenizer_backend == "sentencepiece":
            backend = _SentencePieceBackend(self.tokenizer_name_or_path, self.num_threads or self.spm_threads)
            model_bos, model_eos = backend.special_token_ids()
            if (model_bos, model_eos) != (self.bos_id, self.eos_id):
                raise ValueError(
                    f"tokenizer BOS/EOS ({model_bos}, {model_eos}) != configured ({self.bos_id}, {self.eos_id})"
                )
        else:
            backend = _HuggingFaceBackend(
                self.tokenizer_name_or_path,
                self.protect_special_tokens,
                keep_reference=False,  # only the ids below are needed: about half the memory per worker
                lookup_tokens=(self.bos_token, self.eos_token),
            )
            for label, token, expected in (("BOS", self.bos_token, self.bos_id), ("EOS", self.eos_token, self.eos_id)):
                if token is not None and backend.token_id(token) != expected:
                    raise ValueError(
                        f"tokenizer {label} {token!r} has id {backend.token_id(token)}, expected {expected}"
                    )
        if self.vocab_size is not None and backend.vocab_size != self.vocab_size:
            raise ValueError(f"tokenizer vocab {backend.vocab_size} != vocab_size {self.vocab_size}")
        for label, token_id in (("bos_id", self.bos_id), ("eos_id", self.eos_id)):
            if not 0 <= token_id < backend.vocab_size:
                raise ValueError(f"{label} {token_id} is outside the vocab (size {backend.vocab_size})")
        return backend

    def _bucket(self, doc: Document) -> str:
        if self.bucket_fn is not None:
            name = self.bucket_fn(doc)
            if not isinstance(name, str) or not name or "/" in name:
                raise ValueError(f"bucket_fn returned an invalid bucket name {name!r}")
            return name
        if self.quality_key:
            return quality_bucket(doc.metadata.get(self.quality_key))
        return self.default_bucket

    def run(self, data: DocumentsPipeline, rank: int = 0, world_size: int = 1) -> DocumentsPipeline:
        """Tokenize this task's documents and write the ``.bin/.idx`` shards, parquet and manifest.

        Args:
            data: the documents, usually from a reader using `EmptyTextAdapter`.
            rank: this task's rank (used in the file names).
            world_size: total number of tasks.
        """
        if self.num_threads and self.tokenizer_backend == "huggingface":
            # HF tokenizers' thread pool reads this when it starts (first encode_batch in this process)
            import os

            os.environ["RAYON_NUM_THREADS"] = str(self.num_threads)
        tokenizer = self.load_tokenizer()
        vocab_size = tokenizer.vocab_size
        token_size = 4 if vocab_size > np.iinfo(np.uint16).max + 1 else 2
        name = f"{rank:05d}"
        buckets: dict[str, dict] = {}

        def open_shard(b: dict) -> None:
            shard = f"{name}_{len(b['shards']):04d}"
            b["file"] = MegatronTokenizedFile(
                b["folder"], shard, upload_block_size=self.upload_block_size, token_size=token_size
            )
            b["uuids"] = b["folder"].open(f"{shard}.uuids.txt", "w") if self.save_uuids else None
            b["shard_bytes"] = 0
            b["shards"].append(f"{b['name']}/{shard}")
            b["shard_documents"].append(0)
            b["shard_bin_bytes"].append(0)

        def close_shard(b: dict) -> None:
            b["file"].close()
            if b["uuids"] is not None:
                b["uuids"].close()

        def get_bucket(bucket_name: str) -> dict:
            if bucket_name not in buckets:
                buckets[bucket_name] = {
                    "name": bucket_name,
                    "folder": get_datafolder(self.output_folder.path + "/" + bucket_name),
                    "shards": [],
                    "file": None,
                    "uuids": None,
                    "shard_bytes": 0,
                    "parquet": _ParquetBucketWriter(
                        get_datafolder(self.parquet_folder.path + "/" + bucket_name),
                        rank,
                        self.parquet_rows_per_file,
                        self.parquet_row_group_size,
                    )
                    if self.parquet_folder
                    else None,
                    "shard_documents": [],
                    "shard_bin_bytes": [],
                    "documents_written": 0,
                    "documents_skipped": 0,
                    "tokens_written": 0,
                }
            return buckets[bucket_name]

        for batch in batched(data, self.batch_size):
            with self.track_time(unit="batch"):
                encoded = tokenizer.encode_batch([doc.text for doc in batch])
                for doc, ids in zip(batch, encoded):
                    bucket_name = self._bucket(doc)
                    b = get_bucket(bucket_name)
                    num_tokens = len(ids) + 2
                    if doc.metadata.get(EMPTY_TEXT_FLAG) or num_tokens < self.min_tokens:
                        b["documents_skipped"] += 1
                        self.stat_update("documents_skipped")
                        continue
                    ids = np.asarray(ids, dtype=np.int64)  # converted once, used for the parquet and the .bin
                    if b["parquet"] is not None:
                        b["parquet"].write(doc.id, ids)  # tokenized parquet: no BOS/EOS
                    doc_bytes = num_tokens * token_size
                    if b["file"] is None:
                        open_shard(b)
                    elif (
                        self.target_shard_bytes
                        and b["shard_bytes"] > 0
                        and b["shard_bytes"] + doc_bytes > self.target_shard_bytes
                    ):
                        close_shard(b)  # roll over between documents, never inside one
                        open_shard(b)
                    b["file"].write(np.concatenate(([self.bos_id], ids, [self.eos_id])))
                    b["shard_bytes"] += doc_bytes
                    b["shard_documents"][-1] += 1
                    b["shard_bin_bytes"][-1] += doc_bytes
                    if b["uuids"] is not None:
                        b["uuids"].write(f"{doc.id}\n")
                    b["documents_written"] += 1
                    b["tokens_written"] += num_tokens
                    self.stat_update("documents", bucket_name)
                    self.stat_update("tokens", value=num_tokens)

        manifest = {
            "rank": rank,
            "world_size": world_size,
            "tokenizer": self.tokenizer_name_or_path,
            "tokenizer_backend": tokenizer.name,
            "tokenizer_library_version": tokenizer.version,
            "tokenizer_threads": self.num_threads
            or (self.spm_threads if tokenizer.name == "sentencepiece" and self.spm_threads != -1 else None),
            "tokenizer_sha256": _file_sha256(self.tokenizer_name_or_path),
            "protect_special_tokens": self.protect_special_tokens if tokenizer.name == "huggingface" else None,
            "bos_id": self.bos_id,
            "eos_id": self.eos_id,
            "vocab_size": vocab_size,
            "token_size": token_size,
            "min_tokens": self.min_tokens,
            "target_shard_bytes": self.target_shard_bytes,
            "save_uuids": self.save_uuids,
            "buckets": {},
        }
        for bucket_name, b in buckets.items():
            if b["file"] is not None:
                close_shard(b)
            entry = {
                "shards": b["shards"],
                "shard_documents": b["shard_documents"],
                "shard_bin_bytes": b["shard_bin_bytes"],
                "documents_written": b["documents_written"],
                "documents_skipped": b["documents_skipped"],
                "tokens_written": b["tokens_written"],
                "bin_bytes": b["tokens_written"] * token_size,
            }
            if b["parquet"] is not None:
                b["parquet"].close()
                entry["parquet_files"] = [f"{bucket_name}/{f}" for f in b["parquet"].files]
                entry["parquet_rows"] = b["parquet"].rows
            manifest["buckets"][bucket_name] = entry
        with self.output_folder.open(f"manifests/{name}.json", "w") as f:
            json.dump(manifest, f, indent=2)
        if not buckets:
            logger.warning(f"rank {rank}: no documents")


class EkaSpmMegatronTokenizer(MegatronTokenizer):
    """`MegatronTokenizer` with the argument names and defaults of the original EKA step (``final/`` scripts).

    Args:
        output_folder: where the ``.bin/.idx`` shards and manifests go.
        tokenizer_model: path to the tokenizer (``.model`` or ``tokenizer.json``).
        parquet_folder: also write the tokenized parquet here.
        vocab_size: expected vocab size (default 256000, the EKA tokenizer).
        default_quality: bucket used when ``quality_key`` is ``None``.
        **kwargs: any other `MegatronTokenizer` argument.
    """

    def __init__(
        self,
        output_folder: DataFolderLike,
        tokenizer_model: str,
        parquet_folder: DataFolderLike | None = None,
        vocab_size: int | None = 256000,
        default_quality: str = "all",
        **kwargs: Any,
    ):
        super().__init__(
            output_folder,
            tokenizer_model,
            parquet_folder=parquet_folder,
            vocab_size=vocab_size,
            default_bucket=default_quality,
            **kwargs,
        )
