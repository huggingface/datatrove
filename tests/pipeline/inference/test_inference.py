import asyncio
import dataclasses
import json
import socket
import sys
import tempfile
import threading
import types
import unittest
from collections import Counter
from contextlib import contextmanager
from functools import partial
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from datatrove.data import Document
from datatrove.executor.local import LocalPipelineExecutor
from datatrove.pipeline.inference.checkpointing import CheckpointManager, ChunkAlreadyCompleteError
from datatrove.pipeline.inference.metrics import MetricsKeeper, QueueSizesKeeper
from datatrove.pipeline.inference.run_inference import InferenceConfig, InferenceRunner
from datatrove.pipeline.inference.servers.dummy_server import DummyHandler, DummyServer
from datatrove.pipeline.inference.servers.endpoint_server import EndpointServer
from datatrove.pipeline.inference.types import InferenceError, ServerError
from datatrove.pipeline.readers.jsonl import JsonlReader
from datatrove.pipeline.writers import JsonlWriter


class StaticResponseServer:
    """Minimal server stub for testing response parsing."""

    def __init__(self, response):
        self.response = response
        self.payloads = []

    async def make_request(self, payload):
        self.payloads.append(payload.copy())
        return self.response


class ControlledRollout:
    """Rollout function that can be configured to fail at specific document IDs or after a certain count."""

    def __init__(self, fail_at_ids=None, fail_after_count=None):
        self.fail_at_ids = fail_at_ids or set()
        self.fail_after_count = fail_after_count
        self.processed_count = 0

    async def __call__(self, document, generate):
        self.processed_count += 1

        if self.fail_after_count and self.processed_count > self.fail_after_count:
            raise RuntimeError(f"Simulated failure after processing {self.fail_after_count} documents")

        if document.id in self.fail_at_ids:
            raise RuntimeError(f"Simulated failure for document {document.id}")

        result = await generate(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": document.text},
                        ],
                    }
                ],
                "max_tokens": 100,
            }
        )

        return {
            "text": result.text,
            "finish_reason": result.finish_reason,
            "usage": result.usage,
        }


def test_inference_config_sets_default_concurrency():
    config = InferenceConfig(
        server_type="dummy",
        model_name_or_path="test-model",
        model_max_context=4096,
        metric_interval=60,
        rollouts_per_document=3,
        max_concurrent_generations=8,
        max_concurrent_documents=None,
    )

    assert config.max_concurrent_documents == 2


@pytest.mark.parametrize(
    ("field_name", "value", "message"),
    [
        ("server_start_timeout_sec", 0, "server_start_timeout_sec must be > 0."),
        ("server_ready_max_attempts", 0, "server_ready_max_attempts must be >= 1."),
        ("server_ready_delay_sec", 0, "server_ready_delay_sec must be > 0."),
        ("server_start_max_retries", -1, "server_start_max_retries must be >= 0."),
    ],
)
def test_inference_config_validates_server_startup_policy(field_name, value, message):
    config_kwargs = {
        "server_type": "dummy",
        "model_name_or_path": "test-model",
        "model_max_context": 4096,
        "metric_interval": 60,
        "rollouts_per_document": 1,
        "max_concurrent_generations": 1,
        "max_concurrent_documents": 1,
    }
    config_kwargs[field_name] = value

    with pytest.raises(ValueError, match=message):
        InferenceConfig(**config_kwargs)


def test_chat_request_preserves_reasoning(tmp_path):
    async def _run():
        runner = InferenceRunner(
            rollout_fn=lambda document, generate: generate({}),
            config=InferenceConfig(
                server_type="dummy",
                model_name_or_path="test-model",
                max_concurrent_generations=1,
            ),
            output_writer=JsonlWriter(str(tmp_path), output_filename="${rank}.jsonl", compression=None),
        )
        server = StaticResponseServer(
            {
                "choices": [
                    {
                        "message": {"content": "final answer", "reasoning": "reasoning trace"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
            }
        )

        result = await runner._send_request(server, {}, asyncio.Semaphore(1))

        assert result.text == "final answer"
        assert result.reasoning == "reasoning trace"
        assert result.finish_reason == "stop"
        assert result.usage == {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}

    asyncio.run(_run())


def test_chat_request_preserves_reasoning_only_response(tmp_path):
    async def _run():
        runner = InferenceRunner(
            rollout_fn=lambda document, generate: generate({}),
            config=InferenceConfig(
                server_type="dummy",
                model_name_or_path="test-model",
                max_concurrent_generations=1,
            ),
            output_writer=JsonlWriter(str(tmp_path), output_filename="${rank}.jsonl", compression=None),
        )
        server = StaticResponseServer(
            {
                "choices": [
                    {
                        "message": {"content": None, "reasoning": "still thinking"},
                        "finish_reason": "length",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 256, "total_tokens": 257},
            }
        )

        result = await runner._send_request(server, {}, asyncio.Semaphore(1))

        assert result.text == ""
        assert result.reasoning == "still thinking"
        assert result.finish_reason == "length"

    asyncio.run(_run())


def test_chat_request_supports_reasoning_content_alias(tmp_path):
    async def _run():
        runner = InferenceRunner(
            rollout_fn=lambda document, generate: generate({}),
            config=InferenceConfig(
                server_type="dummy",
                model_name_or_path="test-model",
                max_concurrent_generations=1,
            ),
            output_writer=JsonlWriter(str(tmp_path), output_filename="${rank}.jsonl", compression=None),
        )
        server = StaticResponseServer(
            {
                "choices": [
                    {
                        "message": {"content": "", "reasoning_content": "provider reasoning"},
                        "finish_reason": "length",
                    }
                ],
                "usage": {},
            }
        )

        result = await runner._send_request(server, {}, asyncio.Semaphore(1))

        assert result.text == ""
        assert result.reasoning == "provider reasoning"

    asyncio.run(_run())


def test_completion_request_has_empty_reasoning(tmp_path):
    async def _run():
        runner = InferenceRunner(
            rollout_fn=lambda document, generate: generate({}),
            config=InferenceConfig(
                server_type="dummy",
                model_name_or_path="test-model",
                use_chat=False,
                max_concurrent_generations=1,
            ),
            output_writer=JsonlWriter(str(tmp_path), output_filename="${rank}.jsonl", compression=None),
        )
        server = StaticResponseServer(
            {
                "choices": [{"text": "completion output", "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1},
            }
        )

        result = await runner._send_request(server, {}, asyncio.Semaphore(1))

        assert result.text == "completion output"
        assert result.reasoning == ""

    asyncio.run(_run())


def test_cached_request_defaults_missing_reasoning(tmp_path):
    async def _run():
        checkpoints_dir = tmp_path / "checkpoints"
        payload = {"messages": [{"role": "user", "content": "hello"}]}

        seed_runner = InferenceRunner(
            rollout_fn=lambda document, generate: generate({}),
            config=InferenceConfig(
                server_type="dummy",
                model_name_or_path="test-model",
                max_concurrent_generations=1,
            ),
            output_writer=JsonlWriter(
                str(tmp_path / "seed"),
                output_filename="${rank}_${chunk_index}.jsonl",
                compression=None,
            ),
            checkpoints_local_dir=str(checkpoints_dir),
        )
        await seed_runner.request_cache.initialize(rank=0)
        payload_hash = seed_runner.request_cache.prepare_payload(payload)
        await seed_runner.request_cache.store_result(
            chunk_index=0,
            doc_id="doc-1",
            rollout_idx=0,
            result={"text": "cached answer", "finish_reason": "stop", "usage": {"prompt_tokens": 1}},
            payload_hash=payload_hash,
        )
        await seed_runner.request_cache.flush()
        await seed_runner.request_cache.close()

        runner = InferenceRunner(
            rollout_fn=lambda document, generate: generate({}),
            config=InferenceConfig(
                server_type="dummy",
                model_name_or_path="test-model",
                max_concurrent_generations=1,
            ),
            output_writer=JsonlWriter(
                str(tmp_path / "resume"),
                output_filename="${rank}_${chunk_index}.jsonl",
                compression=None,
            ),
            checkpoints_local_dir=str(checkpoints_dir),
        )
        await runner.request_cache.initialize(rank=0)
        server = StaticResponseServer(
            {
                "choices": [
                    {
                        "message": {"content": "should not be called"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {},
            }
        )

        result = await runner._cached_request(
            payload,
            asyncio.Semaphore(1),
            server,
            doc_id="doc-1",
            rollout_idx=0,
            chunk_index=0,
        )

        assert result.text == "cached answer"
        assert result.reasoning == ""
        assert server.payloads == []

        await runner.request_cache.close(delete_file=True)

    asyncio.run(_run())


def test_multiple_rollouts_collect_results(tmp_path):
    output_dir = tmp_path / "multi_rollouts"
    documents = [Document(text="hello world", id="multi-1")]

    async def multi_rollout(document, generate, **kwargs):
        await asyncio.sleep(0)
        return "multi-result"

    config = InferenceConfig(
        server_type="dummy",
        model_name_or_path="test-model",
        model_max_context=2048,
        metric_interval=60,
        rollouts_per_document=3,
        max_concurrent_generations=3,
        max_concurrent_documents=None,
    )

    runner = InferenceRunner(
        rollout_fn=multi_rollout,
        config=config,
        output_writer=JsonlWriter(str(output_dir), output_filename="${rank}.jsonl", compression=None),
    )

    asyncio.run(runner.run_async(documents, rank=0))

    doc = documents[0]
    assert doc.metadata["rollout_results"] == ["multi-result", "multi-result", "multi-result"]

    output_file = output_dir / "00000.jsonl"
    assert output_file.exists()
    saved = json.loads(output_file.read_text().strip())
    assert saved["metadata"]["rollout_results"] == ["multi-result", "multi-result", "multi-result"]


def test_custom_metadata_key(tmp_path):
    output_dir = tmp_path / "custom_metadata"
    documents = [Document(text="hello", id="custom-1")]

    async def custom_rollout(document, generate, **kwargs):
        return {"value": document.id}

    config = InferenceConfig(
        server_type="dummy",
        model_name_or_path="test-model",
        model_max_context=2048,
        metric_interval=60,
        rollouts_per_document=1,
        max_concurrent_generations=1,
        max_concurrent_documents=None,
    )

    runner = InferenceRunner(
        rollout_fn=custom_rollout,
        config=config,
        output_writer=JsonlWriter(str(output_dir), output_filename="${rank}.jsonl", compression=None),
        metadata_key="custom_results",
    )

    asyncio.run(runner.run_async(documents, rank=0))

    doc = documents[0]
    assert "rollout_results" not in doc.metadata
    assert doc.metadata["custom_results"] == [{"value": "custom-1"}]

    output_file = output_dir / "00000.jsonl"
    assert output_file.exists()
    saved = json.loads(output_file.read_text().strip())
    assert "rollout_results" not in saved["metadata"]
    assert saved["metadata"]["custom_results"] == [{"value": "custom-1"}]


def test_chunked_checkpoint_requires_chunk_index(tmp_path):
    config = InferenceConfig(
        server_type="dummy",
        model_name_or_path="test-model",
        model_max_context=2048,
        metric_interval=60,
        rollouts_per_document=1,
        max_concurrent_generations=1,
        max_concurrent_documents=1,
    )

    with pytest.raises(ValueError, match="chunk_index"):
        InferenceRunner(
            rollout_fn=lambda document, generate, **kwargs: generate({}),
            config=config,
            output_writer=JsonlWriter(
                str(tmp_path / "no_chunk"),
                output_filename="${rank}.jsonl",
                compression=None,
            ),
            checkpoints_local_dir=str(tmp_path / "checkpoints"),
            records_per_chunk=10,
        )

    try:
        InferenceRunner(
            rollout_fn=lambda document, generate, **kwargs: generate({}),
            config=config,
            output_writer=JsonlWriter(
                str(tmp_path / "with_chunk"),
                output_filename="${rank}_chunk_${chunk_index}.jsonl",
                compression=None,
            ),
            checkpoints_local_dir=str(tmp_path / "checkpoints_ok"),
            records_per_chunk=10,
        )
    except ValueError as exc:  # pragma: no cover - explicit failure message
        pytest.fail(f"InferenceRunner should allow chunk_index templates: {exc}")


def test_rollout_handles_multiple_parts(tmp_path):
    parts = ["first chunk", "second chunk", "third chunk"]

    async def chunked_rollout(document, generate, **kwargs):
        document.metadata["rollout_calls"] = document.metadata.get("rollout_calls", 0) + 1
        document.metadata.setdefault("parts_served", [])

        generations = []
        previous_generation = ""

        for index, part in enumerate(parts):
            document.metadata["parts_served"].append(index)
            payload = {
                "messages": [
                    {
                        "role": "user",
                        "content": f"Process part {index}: {part}\nPrevious: {previous_generation}",
                    }
                ],
                "max_tokens": 128,
            }
            result = await generate(payload)
            previous_generation = result.text
            generations.append(result.text)

        return {"parts": generations}

    output_dir = tmp_path / "callback_output"
    documents = [Document(text="dummy", id="callback-doc")]

    config = InferenceConfig(
        server_type="dummy",
        model_name_or_path="test-model",
        model_max_context=4096,
        metric_interval=60,
        rollouts_per_document=1,
        max_concurrent_generations=1,
        max_concurrent_documents=1,
    )

    runner = InferenceRunner(
        rollout_fn=chunked_rollout,
        config=config,
        output_writer=JsonlWriter(str(output_dir), output_filename="${rank}.jsonl", compression=None),
    )

    asyncio.run(runner.run_async(documents, rank=0))

    doc = documents[0]
    assert doc.metadata["rollout_calls"] == 1
    assert doc.metadata["parts_served"] == [0, 1, 2]
    assert len(doc.metadata["rollout_results"]) == 1
    assert len(doc.metadata["rollout_results"][0]["parts"]) == len(parts)

    output_file = output_dir / "00000.jsonl"
    assert output_file.exists(), "Expected output document to be saved"
    with output_file.open() as f:
        lines = [line.strip() for line in f if line.strip()]

    assert len(lines) == 1, "Document should be written once after callbacks finish"
    saved_doc = json.loads(lines[0])
    assert saved_doc["id"] == "callback-doc"
    assert len(saved_doc["metadata"]["rollout_results"][0]["parts"]) == len(parts)


def test_query_builder_none_payload_skips_document(tmp_path):
    output_dir = tmp_path / "none_payload_output"
    documents = [Document(text="skip me", id="skip-none")]

    async def none_rollout(document, generate, **kwargs):
        return None

    config = InferenceConfig(
        server_type="dummy",
        model_name_or_path="test-model",
        model_max_context=2048,
        metric_interval=60,
        rollouts_per_document=1,
        max_concurrent_generations=1,
        max_concurrent_documents=1,
    )

    runner = InferenceRunner(
        rollout_fn=none_rollout,
        config=config,
        output_writer=JsonlWriter(str(output_dir), output_filename="${rank}.jsonl", compression=None),
    )

    asyncio.run(runner.run_async(documents, rank=0))

    doc = documents[0]
    assert doc.metadata.get("rollout_results") == [], (
        "Document should have no rollout results when rollout returns None"
    )
    output_file = output_dir / "00000.jsonl"
    assert not output_file.exists() or output_file.read_text().strip() == "", (
        "No output should be written when rollout returns None"
    )


def test_async_query_builder_none_payload_skips_document(tmp_path):
    output_dir = tmp_path / "none_async_output"
    documents = [Document(text="skip me async", id="skip-async")]

    async def none_async_rollout(document, generate, **kwargs):
        await asyncio.sleep(0)
        return None

    config = InferenceConfig(
        server_type="dummy",
        model_name_or_path="test-model",
        model_max_context=2048,
        metric_interval=60,
        rollouts_per_document=1,
        max_concurrent_generations=1,
        max_concurrent_documents=1,
    )

    runner = InferenceRunner(
        rollout_fn=none_async_rollout,
        config=config,
        output_writer=JsonlWriter(str(output_dir), output_filename="${rank}.jsonl", compression=None),
    )

    asyncio.run(runner.run_async(documents, rank=0))

    doc = documents[0]
    assert doc.metadata.get("rollout_results") == [], (
        "Document should have no rollout results when async rollout returns None"
    )
    output_file = output_dir / "00000.jsonl"
    assert not output_file.exists() or output_file.read_text().strip() == "", (
        "No output should be written when rollout returns None"
    )


def test_bad_request_raises_by_default(tmp_path):
    output_dir = tmp_path / "bad_request_default"
    documents = [Document(text="bad doc", id="bad-default")]

    async def bad_rollout(document, generate, **kwargs):
        raise InferenceError(document, "Got BadRequestError from server: invalid request")

    config = InferenceConfig(
        server_type="dummy",
        model_name_or_path="test-model",
        model_max_context=2048,
        metric_interval=60,
        rollouts_per_document=1,
        max_concurrent_generations=1,
        max_concurrent_documents=1,
    )

    runner = InferenceRunner(
        rollout_fn=bad_rollout,
        config=config,
        output_writer=JsonlWriter(str(output_dir), output_filename="${rank}.jsonl", compression=None),
    )

    with pytest.raises(InferenceError, match="BadRequestError"):
        asyncio.run(runner.run_async(documents, rank=0))


def test_skip_bad_requests_continues_processing(tmp_path):
    output_dir = tmp_path / "skip_bad_request_output"
    documents = [Document(text="bad doc", id="bad"), Document(text="good doc", id="good")]

    async def mixed_rollout(document, generate, **kwargs):
        if document.id == "bad":
            raise InferenceError(
                document,
                "Got BadRequestError from server: invalid request",
                payload={"doc_id": document.id},
            )
        result = await generate(
            {
                "messages": [{"role": "user", "content": [{"type": "text", "text": document.text}]}],
                "max_tokens": 100,
            }
        )
        return {
            "text": result.text,
            "finish_reason": result.finish_reason,
            "usage": result.usage,
        }

    config = InferenceConfig(
        server_type="dummy",
        model_name_or_path="test-model",
        model_max_context=2048,
        metric_interval=60,
        rollouts_per_document=1,
        max_concurrent_generations=1,
        max_concurrent_documents=1,
    )

    runner = InferenceRunner(
        rollout_fn=mixed_rollout,
        config=config,
        output_writer=JsonlWriter(str(output_dir), output_filename="${rank}.jsonl", compression=None),
        skip_bad_requests=True,
    )

    asyncio.run(runner.run_async(documents, rank=0))

    bad_doc = documents[0]
    good_doc = documents[1]
    assert bad_doc.metadata["rollout_results"] == [], "Skipped bad-request document should record empty rollouts"
    assert bad_doc.metadata["__no_rollouts_remove"] is True
    assert "rollout_results" in good_doc.metadata, "Other documents should keep processing"
    assert len(good_doc.metadata["rollout_results"]) == 1

    output_file = output_dir / "00000.jsonl"
    assert output_file.exists()
    with output_file.open("r") as f:
        lines = [line for line in f if line.strip()]
    assert len(lines) == 1, "Only non-skipped documents should be written"
    saved_doc = json.loads(lines[0])
    assert saved_doc["id"] == "good"


def test_skip_bad_requests_advances_checkpoint_progress(tmp_path):
    output_dir = tmp_path / "skip_bad_request_checkpoint_output"
    checkpoints_dir = tmp_path / "checkpoints"
    documents = [
        Document(text="bad doc 0", id="bad-0"),
        Document(text="bad doc 1", id="bad-1"),
        Document(text="bad doc 2", id="bad-2"),
    ]

    async def bad_rollout(document, generate, **kwargs):
        raise InferenceError(
            document,
            "Got BadRequestError from server: invalid request",
            payload={"doc_id": document.id},
        )

    config = InferenceConfig(
        server_type="dummy",
        model_name_or_path="test-model",
        model_max_context=2048,
        metric_interval=60,
        rollouts_per_document=1,
        max_concurrent_generations=1,
        max_concurrent_documents=1,
    )

    runner = InferenceRunner(
        rollout_fn=bad_rollout,
        config=config,
        records_per_chunk=2,
        checkpoints_local_dir=str(checkpoints_dir),
        output_writer=JsonlWriter(
            str(output_dir),
            output_filename="${rank}_chunk_${chunk_index}.jsonl",
            compression=None,
        ),
        skip_bad_requests=True,
    )

    asyncio.run(runner.run_async(documents, rank=0))

    rank_output_chunk_0 = output_dir / "00000_chunk_0.jsonl"
    rank_output_chunk_1 = output_dir / "00000_chunk_1.jsonl"
    assert not rank_output_chunk_0.exists() or rank_output_chunk_0.read_text().strip() == ""
    assert not rank_output_chunk_1.exists() or rank_output_chunk_1.read_text().strip() == ""

    last_chunk_file = checkpoints_dir / "last_chunk" / "00000.txt"
    assert last_chunk_file.exists()
    assert last_chunk_file.read_text().strip() == "1"
    assert not (checkpoints_dir / "00000").exists()


def read_output_files(output_path):
    """Helper to read all output files and return document data"""
    output_path = Path(output_path)
    # Look for files matching the pattern used by JsonlWriter
    output_files = sorted(output_path.glob("*_chunk_*.jsonl"))
    all_docs = []

    for output_file in output_files:
        with open(output_file, "r") as f:
            for line in f:
                if line.strip():
                    doc_data = json.loads(line.strip())
                    all_docs.append(doc_data)

    return all_docs, output_files


def test_parse_existing_checkpoints_skips_replay_for_existing_full_chunk(tmp_path):
    output_path = tmp_path / "output"
    checkpoints_path = tmp_path / "checkpoints"
    rank_checkpoints = checkpoints_path / "00000"
    rank_checkpoints.mkdir(parents=True, exist_ok=True)

    records_per_chunk = 2
    chunk_0_docs = [
        Document(text="chunk0-a", id="0"),
        Document(text="chunk0-b", id="1"),
    ]
    chunk_1_doc = Document(text="chunk1-a", id="2")

    with (rank_checkpoints / "chunk_00000.jsonl").open("w") as f:
        for doc in chunk_0_docs:
            f.write(json.dumps(dataclasses.asdict(doc)) + "\n")
    with (rank_checkpoints / "chunk_00001.jsonl").open("w") as f:
        f.write(json.dumps(dataclasses.asdict(chunk_1_doc)) + "\n")

    output_path.mkdir(parents=True, exist_ok=True)
    existing_full_chunk_output = output_path / "00000_chunk_0.jsonl"
    with existing_full_chunk_output.open("w") as f:
        for doc in chunk_0_docs:
            f.write(json.dumps(dataclasses.asdict(doc)) + "\n")

    checkpoint_manager = CheckpointManager(
        checkpoints_local_dir=str(checkpoints_path),
        records_per_chunk=records_per_chunk,
    )
    output_writer = JsonlWriter(
        str(output_path),
        output_filename="${rank}_chunk_${chunk_index}.jsonl",
        compression=None,
    )

    with output_writer as output_writer_context:
        documents_to_skip, processed_records = asyncio.run(
            checkpoint_manager.parse_existing_checkpoints(rank=0, output_writer_context=output_writer_context)
        )

    assert documents_to_skip == records_per_chunk
    assert processed_records.record_idxs == set()
    assert processed_records.legacy_ids == Counter({"0": 1, "1": 1, "2": 1})

    with existing_full_chunk_output.open("r") as f:
        existing_chunk_lines = [line for line in f if line.strip()]
    assert len(existing_chunk_lines) == records_per_chunk

    partial_chunk_output = output_path / "00000_chunk_1.jsonl"
    assert partial_chunk_output.exists()
    with partial_chunk_output.open("r") as f:
        partial_chunk_lines = [line for line in f if line.strip()]
    assert len(partial_chunk_lines) == 1

    assert not (rank_checkpoints / "chunk_00000.jsonl").exists()
    assert (rank_checkpoints / "chunk_00001.jsonl").exists()


def test_parse_existing_checkpoints_skips_chunks_before_last_chunk(tmp_path, monkeypatch):
    output_path = tmp_path / "output"
    checkpoints_path = tmp_path / "checkpoints"
    rank_checkpoints = checkpoints_path / "00000"
    rank_checkpoints.mkdir(parents=True, exist_ok=True)
    (checkpoints_path / "last_chunk").mkdir(parents=True, exist_ok=True)
    (checkpoints_path / "last_chunk" / "00000.txt").write_text("0")

    records_per_chunk = 2
    chunk_0_docs = [
        Document(text="chunk0-a", id="0"),
        Document(text="chunk0-b", id="1"),
    ]
    chunk_1_doc = Document(text="chunk1-a", id="2")

    with (rank_checkpoints / "chunk_00000.jsonl").open("w") as f:
        for doc in chunk_0_docs:
            f.write(json.dumps(dataclasses.asdict(doc)) + "\n")
    with (rank_checkpoints / "chunk_00001.jsonl").open("w") as f:
        f.write(json.dumps(dataclasses.asdict(chunk_1_doc)) + "\n")

    output_path.mkdir(parents=True, exist_ok=True)
    checkpoint_manager = CheckpointManager(
        checkpoints_local_dir=str(checkpoints_path),
        records_per_chunk=records_per_chunk,
    )
    output_writer = JsonlWriter(
        str(output_path),
        output_filename="${rank}_chunk_${chunk_index}.jsonl",
        compression=None,
    )

    original_read_file = JsonlReader.read_file
    read_file_calls: list[str] = []

    def tracking_read_file(self, filepath):
        read_file_calls.append(filepath)
        yield from original_read_file(self, filepath)

    monkeypatch.setattr(JsonlReader, "read_file", tracking_read_file)

    with output_writer as output_writer_context:
        documents_to_skip, processed_records = asyncio.run(
            checkpoint_manager.parse_existing_checkpoints(rank=0, output_writer_context=output_writer_context)
        )

    assert documents_to_skip == records_per_chunk
    assert processed_records.legacy_ids == Counter({"2": 1})
    assert read_file_calls == ["00000/chunk_00001.jsonl"]

    docs_after_resume = []
    for index, document in enumerate([Document(text=f"d{i}", id=str(i)) for i in range(5)]):
        if index < documents_to_skip:
            continue
        if processed_records.consume(index, document.id):
            continue
        docs_after_resume.append(document.id)
    assert docs_after_resume == ["3", "4"]


def test_checkpoint_recovery_and_completeness():
    """
    Comprehensive test that verifies:
    1. Checkpoint creation when pipeline fails mid-execution
    2. Successful recovery and resumption from checkpoints
    3. Complete and correct output after recovery
    4. Proper chunking behavior
    """
    num_docs = 35
    records_per_chunk = 10  # Should create 4 chunks: [0-9], [10-19], [20-29], [30-34]
    fail_after_docs = 22  # Fail after processing 22 docs (middle of chunk 2)

    with tempfile.TemporaryDirectory() as temp_dir:
        output_path = Path(temp_dir) / "output"
        checkpoint_path = Path(temp_dir) / "checkpoints"

        # Create test documents
        def make_documents():
            return [Document(text=f"Test document {i}", id=str(i)) for i in range(num_docs)]

        config = InferenceConfig(
            server_type="dummy",
            model_name_or_path="test-model",
            model_max_context=8192,
            metric_interval=120,
            rollouts_per_document=1,
            max_concurrent_generations=2,  # Low concurrency to ensure predictable chunk completion
            max_concurrent_documents=2,
        )

        # === FIRST RUN: Should fail partway through ===
        failing_rollout = ControlledRollout(fail_after_count=fail_after_docs)

        def make_runner(rollout_fn):
            return InferenceRunner(
                rollout_fn=rollout_fn,
                config=config,
                records_per_chunk=records_per_chunk,
                checkpoints_local_dir=str(checkpoint_path),
                output_writer=JsonlWriter(
                    str(output_path),
                    output_filename="${rank}_chunk_${chunk_index}.jsonl",
                    compression=None,
                ),
            )

        failing_runner = make_runner(failing_rollout)

        # Run first pass - should fail due to rollout exception
        try:
            failing_runner.run(make_documents(), rank=0, world_size=1)
            assert False, "Expected pipeline to fail, but it completed successfully"  # noqa: B011  # TODO: the except below also catches this assert
        except Exception as e:
            # Pipeline should fail when query_builder raises exceptions
            print(f"Pipeline failed as expected: {e}")

        # === VERIFY CHECKPOINT STATE ===
        assert checkpoint_path.exists(), "Checkpoint directory should exist after failure"

        # Check checkpoint files exist
        checkpoint_files = list(checkpoint_path.rglob("chunk_*.jsonl"))
        assert len(checkpoint_files) > 0, "Should have checkpoint files after partial processing"

        # Check last_chunk tracking file
        last_chunk_file = checkpoint_path / "last_chunk" / "00000.txt"
        if last_chunk_file.exists():
            with open(last_chunk_file, "r") as f:
                last_completed_chunk = int(f.read().strip())
                assert last_completed_chunk >= 0, "Should have completed at least one chunk"

        # Verify partial output exists
        partial_docs, partial_files = read_output_files(output_path)
        assert len(partial_docs) > 0, "Should have some processed documents from first run"
        assert len(partial_docs) <= fail_after_docs, f"Should not have more than {fail_after_docs} docs from first run"

        # === SECOND RUN: Should resume from checkpoint ===
        success_rollout = ControlledRollout()  # No failures this time

        success_runner = make_runner(success_rollout)

        # Run second pass - should complete successfully
        success_runner.run(make_documents(), rank=0, world_size=1)

        # === VERIFY COMPLETE OUTPUT ===
        final_docs, final_files = read_output_files(output_path)

        # Check total document count
        assert len(final_docs) == num_docs, f"Expected {num_docs} documents, got {len(final_docs)}"

        # Check all document IDs are present and unique
        final_ids = {doc["id"] for doc in final_docs}
        expected_ids = {str(i) for i in range(num_docs)}
        assert final_ids == expected_ids, (
            f"Missing IDs: {expected_ids - final_ids}, Extra IDs: {final_ids - expected_ids}"
        )

        # Verify no duplicates (each document processed exactly once)
        final_ids_list = [doc["id"] for doc in final_docs]
        assert len(final_ids_list) == len(set(final_ids_list)), "Found duplicate documents in output"

        # === VERIFY CHUNKING ===
        expected_chunks = (num_docs + records_per_chunk - 1) // records_per_chunk
        assert len(final_files) == expected_chunks, f"Expected {expected_chunks} chunk files, got {len(final_files)}"

        # Verify chunk sizes
        for i, output_file in enumerate(final_files):
            with open(output_file, "r") as f:
                chunk_docs = [json.loads(line.strip()) for line in f if line.strip()]

            if i < expected_chunks - 1:  # All chunks except last should be full
                assert len(chunk_docs) == records_per_chunk, (
                    f"Chunk {i} should have {records_per_chunk} docs, got {len(chunk_docs)}"
                )
            else:  # Last chunk may be partial
                expected_last_chunk_size = num_docs - (expected_chunks - 1) * records_per_chunk
                assert len(chunk_docs) == expected_last_chunk_size, (
                    f"Last chunk should have {expected_last_chunk_size} docs, got {len(chunk_docs)}"
                )

        # === VERIFY INFERENCE RESULTS ===
        for doc in final_docs:
            assert "metadata" in doc, f"Document {doc['id']} missing metadata"
            assert "rollout_results" in doc["metadata"], f"Document {doc['id']} missing rollout_results"

            rollout_results = doc["metadata"]["rollout_results"]
            assert len(rollout_results) > 0, f"Document {doc['id']} has no rollout results"

            # Verify rollout result structure (dummy server should return success)
            for result in rollout_results:
                assert "text" in result, f"Rollout result missing 'text' field for doc {doc['id']}"
                assert "finish_reason" in result, f"Rollout result missing 'finish_reason' field for doc {doc['id']}"
                assert "usage" in result, f"Rollout result missing 'usage' field for doc {doc['id']}"


DUPLICATE_IDS = ["a", "b", "a", "c", "d", "e", "f", "g"]


def make_duplicate_id_documents():
    return [Document(text=f"doc {i}", id=doc_id) for i, doc_id in enumerate(DUPLICATE_IDS)]


def make_duplicate_id_runner(tmp_path, rollout_fn, max_concurrent_documents=1, records_per_chunk=4):
    config = InferenceConfig(
        server_type="dummy",
        model_name_or_path="test-model",
        model_max_context=8192,
        metric_interval=120,
        rollouts_per_document=1,
        max_concurrent_generations=max_concurrent_documents,
        max_concurrent_documents=max_concurrent_documents,
    )
    return InferenceRunner(
        rollout_fn=rollout_fn,
        config=config,
        records_per_chunk=records_per_chunk,
        checkpoints_local_dir=str(tmp_path / "checkpoints"),
        output_writer=JsonlWriter(
            str(tmp_path / "output"),
            output_filename="${rank}_chunk_${chunk_index}.jsonl",
            compression=None,
        ),
    )


def assert_complete_duplicate_id_output(tmp_path, records_per_chunk=4):
    final_docs, final_files = read_output_files(tmp_path / "output")
    assert sorted(doc["text"] for doc in final_docs) == sorted(doc.text for doc in make_duplicate_id_documents())
    assert len(final_files) == 2
    for output_file in final_files:
        with open(output_file, "r") as f:
            assert len([line for line in f if line.strip()]) == records_per_chunk
    for doc in final_docs:
        assert "__checkpoint_record_idx" not in doc["metadata"]
        assert "__checkpoint_record_idx" not in doc


class DelayedFailureRollout(ControlledRollout):
    """Fails at `fail_at_ids` only after a delay, so that concurrently running documents are checkpointed first."""

    async def __call__(self, document, generate):
        if document.id in self.fail_at_ids:
            await asyncio.sleep(0.5)
        return await super().__call__(document, generate)


@pytest.mark.parametrize("max_concurrent_documents", [1, 4])
def test_checkpoint_recovery_with_duplicate_ids(tmp_path, max_concurrent_documents):
    """Resuming must not truncate a completed chunk when an unfinished chunk contains duplicate ids."""
    # the first run checkpoints a, b, a (and possibly later documents) and then fails on c
    failing_rollout = DelayedFailureRollout(fail_at_ids={"c"})
    failing_runner = make_duplicate_id_runner(tmp_path, failing_rollout, max_concurrent_documents)
    with pytest.raises(InferenceError):
        asyncio.run(failing_runner.run_async(make_duplicate_id_documents(), rank=0))

    resumed_runner = make_duplicate_id_runner(tmp_path, ControlledRollout(), max_concurrent_documents)
    asyncio.run(resumed_runner.run_async(make_duplicate_id_documents(), rank=0))

    assert_complete_duplicate_id_output(tmp_path)


def test_checkpoint_recovery_with_duplicate_ids_legacy_checkpoint(tmp_path):
    """Checkpoints written without record positions are matched by id, counting duplicates."""
    rank_checkpoints = tmp_path / "checkpoints" / "00000"
    rank_checkpoints.mkdir(parents=True)
    with (rank_checkpoints / "chunk_00000.jsonl").open("w") as f:
        for doc in make_duplicate_id_documents()[:3]:
            doc.metadata["rollout_results"] = [{"text": "cached"}]
            f.write(json.dumps(dataclasses.asdict(doc)) + "\n")

    runner = make_duplicate_id_runner(tmp_path, ControlledRollout())
    asyncio.run(runner.run_async(make_duplicate_id_documents(), rank=0))

    assert_complete_duplicate_id_output(tmp_path)


def test_write_document_refuses_to_overflow_chunk(tmp_path):
    checkpoint_manager = CheckpointManager(checkpoints_local_dir=str(tmp_path / "checkpoints"), records_per_chunk=1)
    output_writer = JsonlWriter(
        str(tmp_path / "output"), output_filename="${rank}_chunk_${chunk_index}.jsonl", compression=None
    )

    async def write_twice(output_writer_context):
        await checkpoint_manager.write_document(Document(text="first", id="a"), 0, 0, output_writer_context)
        await checkpoint_manager.write_document(Document(text="second", id="a"), 0, 0, output_writer_context)

    with output_writer as output_writer_context:
        with pytest.raises(ChunkAlreadyCompleteError, match="records_per_chunk=1"):
            asyncio.run(write_twice(output_writer_context))

    with (tmp_path / "output" / "00000_chunk_0.jsonl").open("r") as f:
        assert [json.loads(line)["text"] for line in f] == ["first"]


def test_save_document_propagates_complete_chunk_error(tmp_path):
    """Writing to a complete chunk must fail the task instead of being logged as a failed document."""
    runner = make_duplicate_id_runner(tmp_path, ControlledRollout(), records_per_chunk=1)

    async def save_twice(output_writer_context):
        await runner._save_document(Document(text="first", id="a"), output_writer_context, 0, 0, record_idx=0)
        await runner._save_document(Document(text="second", id="a"), output_writer_context, 0, 0, record_idx=1)

    with runner.output_writer as output_writer_context:
        with pytest.raises(ChunkAlreadyCompleteError):
            asyncio.run(save_twice(output_writer_context))

    assert "failed_documents" not in runner.stats.stats


def test_complete_pipeline_with_various_scenarios():
    """
    Test complete pipeline execution matching the original bug scenario:
    1. 1005 documents (matches original bug report)
    2. 500 documents per chunk (matches original bug report)
    3. High concurrency to stress-test the fix
    4. Validates all documents are saved (vs original bug where only ~7 were saved)
    """
    num_docs = 1005
    records_per_chunk = 500  # Creates 3 chunks: [0-499], [500-999], [1000-1004]

    with tempfile.TemporaryDirectory() as temp_dir:
        output_path = Path(temp_dir) / "output"
        checkpoint_path = Path(temp_dir) / "checkpoints"
        logs_path = Path(temp_dir) / "logs"

        # Create test documents matching original bug scenario
        documents = [Document(text="What's the weather in Tokyo?", id=str(i)) for i in range(num_docs)]

        # Normal query builder that doesn't cause pipeline failures
        async def normal_rollout(document, generate, **kwargs):
            result = await generate(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": document.text},
                            ],
                        }
                    ],
                    "max_tokens": 4096,
                }
            )
            return {
                "text": result.text,
                "finish_reason": result.finish_reason,
                "usage": result.usage,
            }

        config = InferenceConfig(
            server_type="dummy",
            model_name_or_path="reducto/RolmOCR",
            model_max_context=8192,
            metric_interval=120,
            rollouts_per_document=1,
            max_concurrent_generations=10,  # Reduced from 500 for CI compatibility
            max_concurrent_documents=10,  # Reduced from 500 for CI compatibility
        )

        pipeline_executor = LocalPipelineExecutor(
            pipeline=[
                documents,
                InferenceRunner(
                    rollout_fn=normal_rollout,
                    config=config,
                    records_per_chunk=records_per_chunk,
                    checkpoints_local_dir=str(checkpoint_path),
                    output_writer=JsonlWriter(
                        str(output_path),
                        output_filename="${rank}_chunk_${chunk_index}.jsonl",
                        compression=None,
                    ),
                ),
            ],
            logging_dir=str(logs_path / "complete_test_run"),
            tasks=1,
        )

        # Run pipeline - should complete successfully and save ALL documents
        pipeline_executor.run()

        # === VERIFY COMPLETE PROCESSING ===
        final_docs, final_files = read_output_files(output_path)

        # This is the key test - ALL documents should be processed (original bug only saved ~7)
        assert len(final_docs) == num_docs, f"Expected {num_docs} documents, got {len(final_docs)}"

        # Verify all document IDs present
        processed_ids = {doc["id"] for doc in final_docs}
        expected_ids = {str(i) for i in range(num_docs)}
        assert processed_ids == expected_ids, "Not all documents were processed"

        # === VERIFY SUCCESSFUL RESULTS ===
        for doc in final_docs:
            rollout_results = doc["metadata"]["rollout_results"]
            assert len(rollout_results) > 0, f"Document {doc['id']} has no rollout results"

            # All results should be successful (dummy server always succeeds)
            for result in rollout_results:
                assert "text" in result, "Success result should have text"
                assert "finish_reason" in result, "Success result should have finish_reason"
                assert "usage" in result, "Success result should have usage stats"
                assert "error" not in result, "Should not have error in successful result"

        # === VERIFY CHUNKING CORRECTNESS ===
        expected_chunks = (num_docs + records_per_chunk - 1) // records_per_chunk  # Should be 3 chunks
        assert len(final_files) == expected_chunks, f"Expected {expected_chunks} chunks, got {len(final_files)}"

        # Verify chunk contents
        chunk_doc_counts = []
        for output_file in final_files:
            with open(output_file, "r") as f:
                chunk_docs = [json.loads(line.strip()) for line in f if line.strip()]
                chunk_doc_counts.append(len(chunk_docs))

        # First two chunks should have exactly 500 documents each
        for i, count in enumerate(chunk_doc_counts[:-1]):
            assert count == records_per_chunk, f"Chunk {i} should have {records_per_chunk} docs, got {count}"

        # Last chunk should have remaining 5 documents (1000-1004)
        expected_last_count = num_docs - (expected_chunks - 1) * records_per_chunk  # Should be 5
        assert chunk_doc_counts[-1] == expected_last_count, (
            f"Last chunk should have {expected_last_count} docs, got {chunk_doc_counts[-1]}"
        )


def test_shared_context_as_dict(tmp_path):
    """Test that shared_context as a dict passes kwargs to rollout_fn."""
    output_dir = tmp_path / "shared_context_dict"
    documents = [Document(text="test", id="shared-1")]

    async def rollout_with_context(document, generate, custom_value=None, another_param=None):
        assert custom_value == "test_value", "custom_value should be passed from shared_context"
        assert another_param == 42, "another_param should be passed from shared_context"
        result = await generate(
            {
                "messages": [{"role": "user", "content": [{"type": "text", "text": document.text}]}],
                "max_tokens": 100,
            }
        )
        return {"custom_value": custom_value, "another_param": another_param, "result": result.text}

    config = InferenceConfig(
        server_type="dummy",
        model_name_or_path="test-model",
        model_max_context=2048,
        metric_interval=60,
        rollouts_per_document=1,
        max_concurrent_generations=1,
        max_concurrent_documents=1,
    )

    runner = InferenceRunner(
        rollout_fn=rollout_with_context,
        config=config,
        output_writer=JsonlWriter(str(output_dir), output_filename="${rank}.jsonl", compression=None),
        shared_context={"custom_value": "test_value", "another_param": 42},
    )

    asyncio.run(runner.run_async(documents, rank=0))

    doc = documents[0]
    assert len(doc.metadata["rollout_results"]) == 1
    assert doc.metadata["rollout_results"][0]["custom_value"] == "test_value"
    assert doc.metadata["rollout_results"][0]["another_param"] == 42


def test_shared_context_as_callable(tmp_path):
    """Test that shared_context as a callable passes kwargs to rollout_fn."""
    output_dir = tmp_path / "shared_context_callable"
    documents = [Document(text="test", id="shared-2")]

    call_count = {"count": 0}

    def make_shared_context():
        call_count["count"] += 1
        return {"dynamic_value": f"value_{call_count['count']}"}

    async def rollout_with_context(document, generate, dynamic_value=None):
        assert dynamic_value is not None, "dynamic_value should be passed from shared_context"
        await generate(
            {
                "messages": [{"role": "user", "content": [{"type": "text", "text": document.text}]}],
                "max_tokens": 100,
            }
        )
        return {"dynamic_value": dynamic_value}

    config = InferenceConfig(
        server_type="dummy",
        model_name_or_path="test-model",
        model_max_context=2048,
        metric_interval=60,
        rollouts_per_document=1,
        max_concurrent_generations=1,
        max_concurrent_documents=1,
    )

    runner = InferenceRunner(
        rollout_fn=rollout_with_context,
        config=config,
        output_writer=JsonlWriter(str(output_dir), output_filename="${rank}.jsonl", compression=None),
        shared_context=make_shared_context,
    )

    asyncio.run(runner.run_async(documents, rank=0))

    doc = documents[0]
    assert len(doc.metadata["rollout_results"]) == 1
    assert doc.metadata["rollout_results"][0]["dynamic_value"] == "value_1"
    assert call_count["count"] == 1, "shared_context callable should be called once"


def test_shared_context_as_context_manager(tmp_path):
    """Test that shared_context as a context manager properly manages resources."""
    output_dir = tmp_path / "shared_context_cm"
    documents = [Document(text="test", id="shared-3")]

    cleanup_called = {"called": False}

    class TestContextManager:
        def __init__(self):
            self.value = "context_value"
            self.entered = False

        def __enter__(self):
            self.entered = True
            return {"context_value": self.value}

        def __exit__(self, exc_type, exc_val, exc_tb):
            cleanup_called["called"] = True
            return False

    async def rollout_with_context(document, generate, context_value=None):
        assert context_value == "context_value", "context_value should be passed from shared_context"
        await generate(
            {
                "messages": [{"role": "user", "content": [{"type": "text", "text": document.text}]}],
                "max_tokens": 100,
            }
        )
        return {"context_value": context_value}

    config = InferenceConfig(
        server_type="dummy",
        model_name_or_path="test-model",
        model_max_context=2048,
        metric_interval=60,
        rollouts_per_document=1,
        max_concurrent_generations=1,
        max_concurrent_documents=1,
    )

    cm = TestContextManager()
    runner = InferenceRunner(
        rollout_fn=rollout_with_context,
        config=config,
        output_writer=JsonlWriter(str(output_dir), output_filename="${rank}.jsonl", compression=None),
        shared_context=cm,
    )

    asyncio.run(runner.run_async(documents, rank=0))

    doc = documents[0]
    assert len(doc.metadata["rollout_results"]) == 1
    assert doc.metadata["rollout_results"][0]["context_value"] == "context_value"
    assert cm.entered, "Context manager should have been entered"
    assert cleanup_called["called"], "Context manager cleanup should have been called"


def test_shared_context_none(tmp_path):
    """Test that rollout_fn works without shared_context (no kwargs passed)."""
    output_dir = tmp_path / "shared_context_none"
    documents = [Document(text="test", id="shared-4")]

    async def rollout_no_context(document, generate, **kwargs):
        # This should work fine without any kwargs
        result = await generate(
            {
                "messages": [{"role": "user", "content": [{"type": "text", "text": document.text}]}],
                "max_tokens": 100,
            }
        )
        return {"result": result.text}

    config = InferenceConfig(
        server_type="dummy",
        model_name_or_path="test-model",
        model_max_context=2048,
        metric_interval=60,
        rollouts_per_document=1,
        max_concurrent_generations=1,
        max_concurrent_documents=1,
    )

    runner = InferenceRunner(
        rollout_fn=rollout_no_context,
        config=config,
        output_writer=JsonlWriter(str(output_dir), output_filename="${rank}.jsonl", compression=None),
        shared_context=None,  # Explicitly None
    )

    asyncio.run(runner.run_async(documents, rank=0))

    doc = documents[0]
    assert len(doc.metadata["rollout_results"]) == 1
    assert "result" in doc.metadata["rollout_results"][0]


def test_shared_context_callable_returns_context_manager(tmp_path):
    """Test that a callable that returns a context manager works correctly."""
    output_dir = tmp_path / "shared_context_callable_cm"
    documents = [Document(text="test", id="shared-5")]

    cleanup_called = {"called": False}

    @contextmanager
    def test_context_manager(value: str):
        cleanup_called["called"] = False
        try:
            yield {"test_value": value}
        finally:
            cleanup_called["called"] = True

    async def rollout_with_context(document, generate, test_value=None):
        assert test_value == "test_value", "test_value should be passed from shared_context"
        await generate(
            {
                "messages": [{"role": "user", "content": [{"type": "text", "text": document.text}]}],
                "max_tokens": 100,
            }
        )
        return {"test_value": test_value}

    config = InferenceConfig(
        server_type="dummy",
        model_name_or_path="test-model",
        model_max_context=2048,
        metric_interval=60,
        rollouts_per_document=1,
        max_concurrent_generations=1,
        max_concurrent_documents=1,
    )

    # Test 1: Callable that returns a context manager (using partial)
    cleanup_called["called"] = False
    runner1 = InferenceRunner(
        rollout_fn=rollout_with_context,
        config=config,
        output_writer=JsonlWriter(str(output_dir / "test1"), output_filename="${rank}.jsonl", compression=None),
        shared_context=partial(test_context_manager, "test_value"),
    )

    asyncio.run(runner1.run_async(documents, rank=0))

    doc = documents[0]
    assert len(doc.metadata["rollout_results"]) == 1
    assert doc.metadata["rollout_results"][0]["test_value"] == "test_value"
    assert cleanup_called["called"], "Context manager cleanup should have been called (callable version)"

    # Test 2: Direct context manager (calling the function and passing the result)
    cleanup_called["called"] = False
    runner2 = InferenceRunner(
        rollout_fn=rollout_with_context,
        config=config,
        output_writer=JsonlWriter(str(output_dir / "test2"), output_filename="${rank}.jsonl", compression=None),
        shared_context=test_context_manager("test_value"),
    )

    asyncio.run(runner2.run_async(documents, rank=0))

    doc = documents[0]
    assert len(doc.metadata["rollout_results"]) == 1
    assert doc.metadata["rollout_results"][0]["test_value"] == "test_value"
    assert cleanup_called["called"], "Context manager cleanup should have been called (direct version)"


def test_endpoint_server(tmp_path):
    """Test EndpointServer with a mock HTTP server."""
    output_dir = tmp_path / "endpoint_test"
    documents = [Document(text="hello endpoint", id="endpoint-1")]

    # Find an available port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        port = s.getsockname()[1]

    # Start a simple HTTP server with DummyHandler
    server = HTTPServer(("localhost", port), DummyHandler)
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    # Give the server a moment to start
    asyncio.run(asyncio.sleep(0.1))

    try:

        async def endpoint_rollout(document, generate):
            result = await generate(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": [{"type": "text", "text": document.text}],
                        }
                    ],
                    "max_tokens": 100,
                }
            )
            return {
                "text": result.text,
                "finish_reason": result.finish_reason,
                "usage": result.usage,
            }

        config = InferenceConfig(
            server_type="endpoint",
            model_name_or_path="test-model",
            model_max_context=2048,
            endpoint_url=f"http://localhost:{port}",
            metric_interval=60,
            rollouts_per_document=1,
            max_concurrent_generations=1,
            max_concurrent_documents=None,
        )

        runner = InferenceRunner(
            rollout_fn=endpoint_rollout,
            config=config,
            output_writer=JsonlWriter(str(output_dir), output_filename="${rank}.jsonl", compression=None),
        )

        asyncio.run(runner.run_async(documents, rank=0))

        doc = documents[0]
        assert "rollout_results" in doc.metadata
        assert len(doc.metadata["rollout_results"]) == 1
        assert "text" in doc.metadata["rollout_results"][0]

        output_file = output_dir / "00000.jsonl"
        assert output_file.exists()
        saved = json.loads(output_file.read_text().strip())
        assert saved["metadata"]["rollout_results"][0]["text"] == doc.metadata["rollout_results"][0]["text"]
    finally:
        server.shutdown()
        server.server_close()


OPENAI_ERROR_NAMES = (
    "APIConnectionError",
    "APITimeoutError",
    "AuthenticationError",
    "BadRequestError",
    "InternalServerError",
    "NotFoundError",
    "PermissionDeniedError",
    "RateLimitError",
)


def install_fake_openai(monkeypatch):
    """Stand-in for the `openai` package (not installed in CI) exposing the exceptions EndpointServer handles."""
    fake_openai = types.ModuleType("openai")
    for name in OPENAI_ERROR_NAMES:
        setattr(fake_openai, name, type(name, (Exception,), {}))
    monkeypatch.setitem(sys.modules, "openai", fake_openai)
    return fake_openai


class FakeOpenAIClient:
    """Fake AsyncOpenAI client: chat completions return or raise `outcomes` in order and record the model sent."""

    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.models = []
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self._create))

    async def _create(self, model, **kwargs):
        self.models.append(model)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


FAKE_CHAT_RESPONSE = types.SimpleNamespace(
    choices=[types.SimpleNamespace(message=types.SimpleNamespace(content="hi"), finish_reason="stop")],
    usage=types.SimpleNamespace(prompt_tokens=1, completion_tokens=1, total_tokens=2),
)


def send_endpoint_request(tmp_path, monkeypatch, client, payload):
    """Run InferenceRunner._send_request against an EndpointServer that uses `client`, without retry backoff."""
    original_sleep = asyncio.sleep

    async def no_backoff(delay, *args, **kwargs):
        await original_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", no_backoff)
    config = InferenceConfig(
        server_type="endpoint",
        model_name_or_path="test-model",
        endpoint_url="http://localhost:1",
        metric_interval=120,
        rollouts_per_document=1,
    )
    runner = InferenceRunner(
        rollout_fn=ControlledRollout(),
        config=config,
        output_writer=JsonlWriter(str(tmp_path / "output"), output_filename="${rank}.jsonl", compression=None),
    )

    async def send():
        server = EndpointServer(config, rank=0)
        # pretend the endpoint is remote and already reachable
        server.client = client
        server._server_ready.set_result(True)
        return await runner._send_request(server, payload, asyncio.Semaphore(1))

    return runner, asyncio.run(send())


def test_endpoint_server_keeps_model_on_retry(tmp_path, monkeypatch):
    fake_openai = install_fake_openai(monkeypatch)
    client = FakeOpenAIClient([fake_openai.InternalServerError("Error code: 500"), FAKE_CHAT_RESPONSE])
    payload = {"messages": [{"role": "user", "content": "hello"}]}

    _, result = send_endpoint_request(tmp_path, monkeypatch, client, payload)

    assert result.text == "hi"
    assert client.models == ["test-model", "test-model"]
    assert payload["model"] == "test-model", "the caller's payload must not be modified"


def test_endpoint_server_bad_request_is_detected(tmp_path, monkeypatch):
    fake_openai = install_fake_openai(monkeypatch)
    client = FakeOpenAIClient([fake_openai.BadRequestError("Error code: 400 - context length exceeded")])

    with pytest.raises(InferenceError) as exc_info:
        send_endpoint_request(tmp_path, monkeypatch, client, {"messages": []})

    assert InferenceRunner._is_bad_request_error(exc_info.value)
    assert "context length exceeded" in str(exc_info.value)
    assert exc_info.value.payload["model"] == "test-model"


@pytest.mark.parametrize("error_name", ["AuthenticationError", "NotFoundError", "PermissionDeniedError"])
def test_endpoint_server_other_client_errors_are_not_bad_requests(tmp_path, monkeypatch, error_name):
    """These would fail for every document, so skip_bad_requests must not skip them."""
    fake_openai = install_fake_openai(monkeypatch)
    client = FakeOpenAIClient([getattr(fake_openai, error_name)("Error code: 401")])

    with pytest.raises(InferenceError) as exc_info:
        send_endpoint_request(tmp_path, monkeypatch, client, {"messages": []})

    assert not InferenceRunner._is_bad_request_error(exc_info.value)


class OpenAICompatibleHandler(BaseHTTPRequestHandler):
    """Chat completions endpoint that answers with the queued status codes (200 once the queue is empty)."""

    statuses: list[int] = []
    models: list[str] = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).models.append(body.get("model"))
        status = type(self).statuses.pop(0) if type(self).statuses else 200
        if status == 200:
            response = {
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 0,
                "model": body.get("model"),
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            }
        else:
            response = {"error": {"message": "context length exceeded", "type": "invalid_request_error"}}
        data = json.dumps(response).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.mark.parametrize("statuses", [[500], [400]])
def test_endpoint_server_with_openai_client(tmp_path, monkeypatch, statuses):
    """Same behaviour with the real openai client against an OpenAI-compatible HTTP server."""
    openai = pytest.importorskip("openai")
    OpenAICompatibleHandler.statuses = list(statuses)
    OpenAICompatibleHandler.models = []
    http_server = HTTPServer(("127.0.0.1", 0), OpenAICompatibleHandler)
    threading.Thread(target=http_server.serve_forever, daemon=True).start()
    # max_retries=0: let datatrove's own retry handle the 500 instead of the client's
    client = openai.AsyncOpenAI(
        api_key="test", base_url=f"http://127.0.0.1:{http_server.server_port}/v1", max_retries=0
    )
    try:
        if statuses == [500]:
            _, result = send_endpoint_request(tmp_path, monkeypatch, client, {"messages": []})
            assert result.text == "hi"
            assert OpenAICompatibleHandler.models == ["test-model", "test-model"]
        else:
            with pytest.raises(InferenceError) as exc_info:
                send_endpoint_request(tmp_path, monkeypatch, client, {"messages": []})
            assert InferenceRunner._is_bad_request_error(exc_info.value)
    finally:
        http_server.shutdown()
        http_server.server_close()


def test_simple_startup_and_cleanup():
    """
    Scenario 1: Simple scenario - check that resources are correctly deallocated.

    Verifies:
    - Server starts successfully
    - Server becomes ready
    - Server can handle requests
    - All resources are properly cleaned up on exit
    """

    async def run_test():
        config = InferenceConfig(
            server_type="dummy",
            model_name_or_path="dummy",
        )
        server = DummyServer(config, rank=0)

        async with server:
            await server._server_ready

            print("Server is ready! Verifying port...")
            # Verify port was assigned
            assert server._port is not None
            assert server._port >= 3000
            assert server._port <= 65535

            print("Sending test request...")
            # Send a test request
            response = await server.make_request({"messages": [{"role": "user", "content": "test"}]})
            assert "dummy text content" in response["choices"][0]["message"]["content"]
            print("Test assertions passed, exiting context manager...")

        # Verify server process is cleaned up
        if server._server_process:
            assert server._server_process.returncode is not None

        # Verify monitoring task is cancelled
        if server._server_monitoring_task:
            assert server._server_monitoring_task.cancelled() or server._server_monitoring_task.done()

        # Verify background start task is cancelled
        assert server._bg_start_server_task.cancelled() or server._bg_start_server_task.done()

    asyncio.run(run_test())


def test_server_auto_restart_turn_off():
    async def run_test():
        config = InferenceConfig(
            server_type="dummy",
            model_name_or_path="dummy",
        )
        server = DummyServer(config, rank=0)

        async with server:
            await server._server_ready

            # kill the server process
            server.kill_server()

            # Ensure we have enough time for server to notice
            await asyncio.sleep(3)

            # Verify requests work
            with pytest.raises(ServerError):
                await server.make_request({"messages": [{"role": "user", "content": "test"}]})

    asyncio.run(run_test())


class FailingDummyServer(DummyServer):
    def __init__(self, config, rank):
        super().__init__(config, rank)
        self.start_attempts = 0

    async def start_server(self):
        self.start_attempts += 1
        raise Exception("Simulated start failure")

    async def _wait_until_ready(self, max_attempts=1, delay_sec=0.1):
        # Override to avoid waiting in tests
        pass


def test_server_retries():
    config = InferenceConfig(
        server_type="dummy", model_name_or_path="test-model", model_max_context=100, metric_interval=60
    )

    server = None

    # We expect an exception because it fails every time
    async def run_test():
        nonlocal server
        server = FailingDummyServer(config, rank=0)
        # "async open the server"
        async with server:
            # Wait until it fails
            with pytest.raises(ServerError):
                await server.make_request({})

    asyncio.run(run_test())

    # Should attempt 2 times: initial attempt (0) + 1 retry (1) => loop runs for 0, 1.
    assert server.start_attempts == 2


def test_custom_server(tmp_path):
    """Test CustomServer with a small python script."""
    output_dir = tmp_path / "custom_test"
    documents = [Document(text="hello custom", id="custom-1")]

    # Create the server script
    script_path = tmp_path / "server_script.py"
    script_path.write_text(
        """
import argparse
import json
from http.server import HTTPServer, BaseHTTPRequestHandler
import sys

class SimpleHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path == "/v1/chat/completions":
            content_length = int(self.headers['Content-Length'])
            post_data = self.rfile.read(content_length)
            response = {
                "id": "chatcmpl-123",
                "object": "chat.completion",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "Hello from custom server!"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 10, "completion_tokens": 10}
            }
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps(response).encode('utf-8'))
        else:
             self.send_error(404)

    def do_GET(self):
        if self.path == "/v1/models":
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps({"object": "list", "data": []}).encode('utf-8'))
        else:
            self.send_error(404)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    args, unknown = parser.parse_known_args()
    print("Application startup complete", flush=True)
    HTTPServer(('127.0.0.1', args.port), SimpleHandler).serve_forever()
"""
    )

    async def custom_rollout(document, generate):
        result = await generate({"messages": [{"role": "user", "content": document.text}]})
        return {"text": result.text}

    config = InferenceConfig(
        server_type="custom",
        model_name_or_path="test-model",
        model_max_context=2048,
        model_kwargs={"server_script": str(script_path)},
        metric_interval=60,
        rollouts_per_document=1,
        max_concurrent_generations=1,
    )

    runner = InferenceRunner(
        rollout_fn=custom_rollout,
        config=config,
        output_writer=JsonlWriter(str(output_dir), output_filename="${rank}.jsonl", compression=None),
    )

    asyncio.run(runner.run_async(documents, rank=0))

    doc = documents[0]
    rollout_results = doc.metadata["rollout_results"]
    first_result = rollout_results[0]
    assert isinstance(first_result, dict)
    assert first_result["text"] == "Hello from custom server!"


class TestInferenceErrorMessage(unittest.TestCase):
    def test_message_includes_doc_id_and_payload(self):
        doc = Document(text="hello", id="doc1")
        err = InferenceError(document=doc, error="timeout", payload={"model": "gpt2"})
        msg = str(err)
        assert "doc1" in msg
        assert "timeout" in msg
        assert "gpt2" in msg

    def test_none_document_uses_placeholder(self):
        err = InferenceError(document=None, error="connection failed")
        assert "?" in str(err)

    def test_wraps_exception_objects(self):
        original = ValueError("original error")
        err = InferenceError(document=None, error=original)
        assert err.error is original
        assert "original error" in str(err)


class TestServerErrorMessage(unittest.TestCase):
    def test_nested_server_error_avoids_double_wrapping(self):
        inner = ServerError(error="inner issue")
        outer = ServerError(error=inner)
        assert str(outer).count("unrecoverable") <= 1


class TestMetricsKeeper(unittest.TestCase):
    def test_cumulative_metrics_accumulate(self):
        mk = MetricsKeeper()
        mk.add_metrics(requests=3, tokens=50)
        mk.add_metrics(requests=7, tokens=150)
        assert mk.total_metrics["requests"] == 10
        assert mk.total_metrics["tokens"] == 200

    def test_window_evicts_old_metrics(self):
        import time

        mk = MetricsKeeper(window=0.1)
        mk.add_metrics(old_metric=10)
        time.sleep(0.15)
        mk.add_metrics(new_metric=5)
        assert "old_metric" not in mk.window_sum
        assert mk.total_metrics["old_metric"] == 10
        assert mk.window_sum["new_metric"] == 5

    def test_reset_clears_everything(self):
        mk = MetricsKeeper()
        mk.add_metrics(requests=5)
        mk.reset()
        assert len(mk.total_metrics) == 0
        assert len(mk.window_metrics) == 0
        assert len(mk.window_sum) == 0


class TestQueueSizesKeeper(unittest.TestCase):
    def test_change_queues_with_multiple_ops(self):
        qk = QueueSizesKeeper()
        qk.change_queues({"input": 10, "output": 5})
        qk.change_queues({"input": -3, "output": 2})
        assert qk.queue_sizes["input"] == 7
        assert qk.queue_sizes["output"] == 7

    def test_queue_floor_at_zero(self):
        qk = QueueSizesKeeper()
        qk.change_queues({"input": 2})
        qk.change_queues({"input": -10})
        assert qk.queue_sizes["input"] == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
