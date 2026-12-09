"""Tests for the pooled HTTP client that InferenceServer uses to talk to inference servers."""

import asyncio

import pytest

from datatrove.pipeline.inference.run_inference import InferenceConfig
from datatrove.pipeline.inference.servers.base import InferenceServer
from datatrove.pipeline.inference.types import ServerError


class _LocalServer(InferenceServer):
    """An InferenceServer pointed at a test socket server, with no process to manage."""

    def __init__(self, config: InferenceConfig, port: int, base_url: str | None = None):
        super().__init__(config, rank=0)
        self._port = port
        self._base_url = base_url

    def get_base_url(self) -> str:
        # 127.0.0.1, not localhost: the test servers bind IPv4 only
        return self._base_url or f"http://127.0.0.1:{self._port}"

    async def start_server(self) -> None:
        return None

    async def monitor_health(self) -> None:
        await asyncio.Future()


async def _start_socket_server(handle) -> tuple[asyncio.Server, int]:
    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    return server, server.sockets[0].getsockname()[1]


async def _read_request(reader: asyncio.StreamReader) -> None:
    content_length = 0
    while (line := await reader.readline()) not in (b"\r\n", b""):
        if line.lower().startswith(b"content-length:"):
            content_length = int(line.split(b":")[1])
    await reader.readexactly(content_length)


def _config(**kwargs) -> InferenceConfig:
    return InferenceConfig(server_type="dummy", model_name_or_path="dummy", **kwargs)


def test_dropped_connection_raises_connection_error():
    """A connection closed without a response must be retryable, not reported as a server error."""
    received = asyncio.Event()

    async def drop(reader, writer):
        await _read_request(reader)
        received.set()
        writer.close()

    async def run():
        server, port = await _start_socket_server(drop)
        client = _LocalServer(_config(), port)
        try:
            with pytest.raises(ConnectionError):
                await client._make_request({"messages": []})
            assert received.is_set(), "the request never reached the server"
        finally:
            await client.server_cleanup()
            server.close()

    asyncio.run(run())


def test_truncated_response_body_raises_connection_error():
    """A response body cut short by a dropped connection must be retryable too."""

    async def truncate(reader, writer):
        await _read_request(reader)
        writer.write(b'HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 100\r\n\r\n{"choi')
        await writer.drain()
        writer.close()

    async def run():
        server, port = await _start_socket_server(truncate)
        client = _LocalServer(_config(), port)
        try:
            with pytest.raises(ConnectionError):
                await client._make_request({"messages": []})
        finally:
            await client.server_cleanup()
            server.close()

    asyncio.run(run())


def test_redirect_is_not_followed():
    """A 3xx response is an error status, as with the previous client. The redirect target must not be requested."""
    requests = 0

    async def redirect(reader, writer):
        nonlocal requests
        await _read_request(reader)
        requests += 1
        writer.write(b"HTTP/1.1 302 Found\r\nLocation: /elsewhere\r\nContent-Length: 0\r\n\r\n")
        await writer.drain()
        writer.close()

    async def run():
        from datatrove.pipeline.inference.run_inference import InferenceError

        server, port = await _start_socket_server(redirect)
        client = _LocalServer(_config(), port)
        try:
            with pytest.raises(InferenceError, match="302"):
                await client._make_request({"messages": []})
            assert not await client.is_ready()
            assert requests == 2, "a redirect was followed"
        finally:
            await client.server_cleanup()
            server.close()

    asyncio.run(run())


def test_request_timeout_is_applied():
    """A server that accepts the request but never answers must not hang the request."""

    async def hang(reader, writer):
        await _read_request(reader)
        await asyncio.sleep(30)

    async def run():
        server, port = await _start_socket_server(hang)
        client = _LocalServer(_config(request_timeout=0.5), port)
        loop = asyncio.get_running_loop()
        start = loop.time()
        try:
            with pytest.raises(asyncio.TimeoutError):
                # the outer limit only stops a hang from blocking the test suite
                await asyncio.wait_for(client._make_request({"messages": []}), timeout=10)
            assert loop.time() - start < 5, "request_timeout was not applied"
        finally:
            await client.server_cleanup()
            server.close()

    asyncio.run(run())


def test_connection_pool_matches_max_concurrent_generations():
    async def run():
        client = _LocalServer(_config(max_concurrent_generations=1234), port=1)
        session = client._get_http_session()
        try:
            assert session.connector.limit == 1234
            assert session.timeout.total is None
        finally:
            await client.server_cleanup()

    asyncio.run(run())


@pytest.mark.parametrize(
    "base_url, trust_env",
    [
        (None, False),  # local server: never sent through a proxy
        ("http://localhost:8000", False),
        ("https://my-endpoint.example.com", True),  # remote endpoint: honour HTTP(S)_PROXY, like httpx did
    ],
)
def test_proxy_settings_only_apply_to_remote_servers(base_url, trust_env):
    async def run():
        client = _LocalServer(_config(), port=1, base_url=base_url)
        try:
            assert client._get_http_session().trust_env is trust_env
        finally:
            await client.server_cleanup()

    asyncio.run(run())


def test_cleanup_closes_session_even_if_it_fails():
    """server_cleanup must close the session even if stopping the server process raises."""

    class _BrokenProcess:
        def terminate(self):
            raise RuntimeError("cannot stop the process")

    async def run():
        client = _LocalServer(_config(), port=1)
        session = client._get_http_session()
        client._server_process = _BrokenProcess()
        with pytest.raises(RuntimeError):
            await client.server_cleanup()
        assert session.closed
        # the next request gets a new, open session
        assert client._get_http_session() is not session
        client._server_process = None
        await client.server_cleanup()

    asyncio.run(run())


def test_inference_server_checks_aiohttp_dependency_on_init(monkeypatch):
    """InferenceServer must fail immediately on init if aiohttp is missing, even when a subclass sets its own deps."""
    from datatrove.utils import _import_utils

    class _SubclassWithOwnDep(_LocalServer):
        _requires_dependencies = ["custom_dep"]

    monkeypatch.setattr(_import_utils, "_is_package_available", lambda pkg: pkg != "aiohttp")

    async def run():
        with pytest.raises(ImportError, match="aiohttp"):
            _LocalServer(_config(), port=1)
        with pytest.raises(ImportError, match="aiohttp"):
            _SubclassWithOwnDep(_config(), port=1)

    asyncio.run(run())


def test_wait_until_ready_does_not_swallow_import_error():
    """Missing optional dependencies in is_ready() must propagate immediately rather than sleeping until timeout."""

    class _MissingDepServer(_LocalServer):
        async def is_ready(self) -> bool:
            raise ModuleNotFoundError("No module named 'aiohttp'")

    async def run():
        server = _MissingDepServer(_config(), port=1)
        with pytest.raises(ModuleNotFoundError, match="aiohttp"):
            await asyncio.wait_for(server._wait_until_ready(max_attempts=5, delay_sec=10.0), timeout=2.0)

    asyncio.run(run())


def test_bg_start_server_does_not_retry_import_error():
    """ImportError during startup must not be retried server_start_max_retries times."""
    start_calls = 0

    class _MissingDepServer(_LocalServer):
        async def start_server(self) -> None:
            nonlocal start_calls
            start_calls += 1
            return None

        async def is_ready(self) -> bool:
            raise ModuleNotFoundError("No module named 'aiohttp'")

    async def run():
        server = _MissingDepServer(_config(server_start_max_retries=3, server_ready_delay_sec=10.0), port=1)
        await asyncio.wait_for(server.bg_start_server(), timeout=2.0)
        assert start_calls == 1
        assert server._server_ready.done()
        exc = server._server_ready.exception()
        assert isinstance(exc, ServerError)
        assert isinstance(exc.error, ModuleNotFoundError)
        assert "aiohttp" in str(exc)
        assert server._server_monitoring_task is None

    asyncio.run(run())


def test_bg_start_server_cleanup_error_does_not_mask_startup_error():
    """An exception inside server_cleanup() during startup abort must not escape bg_start_server or mask ServerError."""

    class _BrokenCleanupServer(_LocalServer):
        started = False

        async def start_server(self) -> None:
            self.started = True
            raise ModuleNotFoundError("No module named 'vllm'")

        async def server_cleanup(self) -> None:
            if self.started:
                raise ModuleNotFoundError("No module named 'ray'")

    async def run():
        server = _BrokenCleanupServer(_config(server_start_max_retries=1), port=1)
        # Must not raise the cleanup ModuleNotFoundError out of bg_start_server()
        await asyncio.wait_for(server.bg_start_server(), timeout=2.0)
        assert server._server_ready.done()
        exc = server._server_ready.exception()
        assert isinstance(exc, ServerError)
        assert isinstance(exc.error, ModuleNotFoundError)
        assert "vllm" in str(exc)

    asyncio.run(run())
