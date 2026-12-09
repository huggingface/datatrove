import gzip
import multiprocessing
import os
import shutil
import stat
import tempfile
import threading
import time
import unittest
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import boto3
import moto
from huggingface_hub import HfFileSystem
from huggingface_hub.utils import httpx

from datatrove.io import DataFolder, download_file, get_datafolder, get_shard_from_paths_file, safely_create_file


EXAMPLE_DIRS = ("/home/testuser/somedir", "file:///home/testuser2/somedir", "s3://test-bucket/somedir")
FULL_PATHS = (
    "/home/testuser/somedir/file.txt",
    "/home/testuser2/somedir/file.txt",
    "s3://test-bucket/somedir/file.txt",
)


def fake_do_download(cc, ll):
    time.sleep(0.5)
    with ll:
        cc.value += 1


@moto.mock_aws
class TestIO(unittest.TestCase):
    def setUp(self):
        s3 = boto3.client("s3", region_name="us-east-1")
        s3.create_bucket(Bucket="test-bucket")

        self.tmp_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp_dir)

    def test_resolve_paths(self):
        for example, full in zip(EXAMPLE_DIRS, FULL_PATHS):
            self.assertEqual(get_datafolder(example).resolve_paths("file.txt"), full)

    def test_make_dirs(self):
        df = get_datafolder(self.tmp_dir)
        with df.open("subdir1/subdir2/some_path.txt", "wt") as f:
            f.write("hello")
        assert df.isdir("subdir1/subdir2")

    def test_safely_create_file_locking(self):
        for runi, (completed_exists, lock_exists, expec_calls) in enumerate(
            (
                (True, True, 0),
                (False, True, 1),
                (False, False, 1),
            )
        ):
            manager = multiprocessing.Manager()
            try:
                counter = manager.Value("i", 0)
                lock = manager.Lock()

                file_path = os.path.join(self.tmp_dir, str(runi), "myfile")
                os.makedirs(os.path.join(self.tmp_dir, str(runi)))

                with manager.Pool(2) as pool:
                    if completed_exists:
                        open(file_path + ".completed", "a").close()
                    if lock_exists:
                        open(file_path + ".lock", "a").close()

                    pool.starmap(
                        partial(safely_create_file, do_processing=partial(fake_do_download, cc=counter, ll=lock)),
                        [(file_path,) for _ in range(2)],
                    )

                    self.assertEqual(counter.value, expec_calls)
            finally:
                manager.shutdown()

    def test_get_shard_from_paths_file_with_compression(self):
        """Test that get_shard_from_paths_file supports compression='infer'"""
        # Create a compressed paths file
        paths_file = Path(self.tmp_dir) / "paths.txt.gz"
        test_paths = ["path1.txt", "path2.txt", "path3.txt"]

        with gzip.open(paths_file, "wt") as f:
            for path in test_paths:
                f.write(path + "\n")

        # Read with compression='infer' (automatically added in the diff)
        shard_paths = list(get_shard_from_paths_file(str(paths_file), rank=0, world_size=1))

        # Should successfully read all paths
        self.assertEqual(shard_paths, test_paths)

    def test_get_shard_from_paths_file_sharding(self):
        """Test that get_shard_from_paths_file correctly shards paths"""
        # Create a paths file
        paths_file = Path(self.tmp_dir) / "paths.txt"
        test_paths = [f"path{i}.txt" for i in range(10)]

        paths_file.write_text("\n".join(test_paths))

        # Test rank 0 with world_size 2
        shard_0 = list(get_shard_from_paths_file(str(paths_file), rank=0, world_size=2))
        # Test rank 1 with world_size 2
        shard_1 = list(get_shard_from_paths_file(str(paths_file), rank=1, world_size=2))

        # Verify sharding
        # rank 0 should get indices 0, 2, 4, 6, 8
        # rank 1 should get indices 1, 3, 5, 7, 9
        self.assertEqual(shard_0, ["path0.txt", "path2.txt", "path4.txt", "path6.txt", "path8.txt"])
        self.assertEqual(shard_1, ["path1.txt", "path3.txt", "path5.txt", "path7.txt", "path9.txt"])

        # Verify no overlap
        self.assertEqual(set(shard_0) & set(shard_1), set())

        # Verify complete coverage
        self.assertEqual(set(shard_0) | set(shard_1), set(test_paths))


class TestIOBuckets(unittest.TestCase):
    """Tests for DataFolder when used with hf://buckets/ paths.

    These exercise the integration with HfFileSystem (fsspec) without hitting
    the network: HfFileSystem methods are mocked at the instance level.
    """

    BUCKET_URL = "hf://buckets/myorg/my-bucket/data"

    def test_get_datafolder_bucket_url_uses_hf_filesystem(self) -> None:
        df = get_datafolder(self.BUCKET_URL)
        self.assertIsInstance(df, DataFolder)
        self.assertIsInstance(df.fs, HfFileSystem)
        self.assertFalse(df.is_local())

    def test_resolve_paths_bucket(self) -> None:
        df = get_datafolder(self.BUCKET_URL)
        resolved = df.resolve_paths("file.parquet")
        self.assertEqual(resolved, "hf://buckets/myorg/my-bucket/data/file.parquet")

    def test_list_files_bucket_uses_expand_info_false(self) -> None:
        df = get_datafolder(self.BUCKET_URL)
        # ``find`` is the underlying fsspec call used by ``list_files``.
        fake_listing = {
            "buckets/myorg/my-bucket/data/a.parquet": {"type": "file"},
            "buckets/myorg/my-bucket/data/sub/b.parquet": {"type": "file"},
        }
        with patch.object(df, "find", return_value=fake_listing) as mock_find:
            files = df.list_files()
        # Files come back sorted with the directory prefix stripped.
        self.assertEqual(
            files,
            [
                "buckets/myorg/my-bucket/data/a.parquet",
                "buckets/myorg/my-bucket/data/sub/b.parquet",
            ],
        )
        # The HF speed-up (expand_info=False) must be passed through.
        _, kwargs = mock_find.call_args
        self.assertEqual(kwargs.get("expand_info"), False)
        self.assertEqual(kwargs.get("detail"), True)

    def test_get_shard_bucket(self) -> None:
        df = get_datafolder(self.BUCKET_URL)
        files = [f"file_{i}.parquet" for i in range(6)]
        with patch.object(df, "list_files", return_value=files):
            shard_0 = df.get_shard(0, 3)
            shard_1 = df.get_shard(1, 3)
            shard_2 = df.get_shard(2, 3)
        self.assertEqual(shard_0, ["file_0.parquet", "file_3.parquet"])
        self.assertEqual(shard_1, ["file_1.parquet", "file_4.parquet"])
        self.assertEqual(shard_2, ["file_2.parquet", "file_5.parquet"])


class TestDownloadFile(unittest.TestCase):
    PAYLOAD = b"datatrove-http-download-test-payload\n" * 1024

    @classmethod
    def setUpClass(cls) -> None:
        payload = cls.PAYLOAD

        class _Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                path = self.path.split("?", 1)[0]
                if path == "/file.bin":
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                elif path == "/redirect":
                    self.send_response(302)
                    self.send_header("Location", "/file.bin")
                    self.end_headers()
                elif path == "/no-length":
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(payload)
                elif path == "/gzip":
                    compressed = gzip.compress(payload)
                    self.send_response(200)
                    self.send_header("Content-Encoding", "gzip")
                    self.send_header("Content-Length", str(len(compressed)))
                    self.end_headers()
                    self.wfile.write(compressed)
                else:
                    self.send_response(500)
                    self.end_headers()

            def log_message(self, format: str, *args) -> None:
                return None

        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        cls.base_url = f"http://127.0.0.1:{cls.server.server_port}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)

    def setUp(self) -> None:
        self.tmp_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp_dir)

    def test_download_http_bypasses_fsspec(self) -> None:
        dest = os.path.join(self.tmp_dir, "nested", "file.bin")
        with patch("datatrove.io.get_fs_token_paths", side_effect=AssertionError("fsspec must not be called")):
            download_file(f"{self.base_url}/file.bin", dest, progress=False)
        self.assertEqual(Path(dest).read_bytes(), self.PAYLOAD)
        self.assertEqual(os.listdir(os.path.dirname(dest)), ["file.bin"])

    def test_download_http_follows_redirects_with_progress(self) -> None:
        dest = os.path.join(self.tmp_dir, "redirected.bin")
        with patch("datatrove.io.get_fs_token_paths", side_effect=AssertionError("fsspec must not be called")):
            download_file(f"{self.base_url}/redirect", dest, progress=True)
        self.assertEqual(Path(dest).read_bytes(), self.PAYLOAD)

    def test_download_http_without_content_length(self) -> None:
        dest = os.path.join(self.tmp_dir, "no_length.bin")
        download_file(f"{self.base_url}/no-length", dest, progress=True)
        self.assertEqual(Path(dest).read_bytes(), self.PAYLOAD)

    def test_download_http_status_error_leaves_no_file(self) -> None:
        dest = os.path.join(self.tmp_dir, "missing.bin")
        with self.assertRaises(httpx.HTTPStatusError):
            download_file(f"{self.base_url}/error", dest, progress=False)
        self.assertFalse(os.path.exists(dest))
        self.assertEqual(os.listdir(self.tmp_dir), [])

    def test_download_http_mid_stream_error_cleans_up_part_file(self) -> None:
        dest = os.path.join(self.tmp_dir, "partial.bin")

        class _FailingResponse:
            headers: dict[str, str] = {}

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb) -> None:
                return None

            def raise_for_status(self) -> None:
                return None

            def iter_bytes(self, chunk_size: int = 65536):
                yield b"partial-data"
                raise RuntimeError("connection dropped")

        with patch("datatrove.io.httpx.stream", return_value=_FailingResponse()):
            with self.assertRaisesRegex(RuntimeError, "connection dropped"):
                download_file("https://example.invalid/file.bin", dest, progress=False)

        self.assertFalse(os.path.exists(dest))
        self.assertEqual(os.listdir(self.tmp_dir), [])

    def test_download_http_gzip_content_encoding(self) -> None:
        dest = os.path.join(self.tmp_dir, "decoded.bin")
        with patch("datatrove.io.tqdm") as mock_tqdm:
            mock_tqdm.return_value.__enter__.return_value = mock_tqdm.return_value
            download_file(f"{self.base_url}/gzip", dest, progress=True)
        self.assertEqual(Path(dest).read_bytes(), self.PAYLOAD)
        self.assertIsNone(mock_tqdm.call_args.kwargs["total"])

    def test_download_http_respects_umask_permissions(self) -> None:
        dest = os.path.join(self.tmp_dir, "perms.bin")
        ref = os.path.join(self.tmp_dir, "ref.bin")
        with open(ref, "wb") as f:
            f.write(b"x")
        download_file(f"{self.base_url}/file.bin", dest, progress=False)
        self.assertEqual(stat.S_IMODE(os.stat(dest).st_mode), stat.S_IMODE(os.stat(ref).st_mode))

    def test_download_http_strips_query_from_progress_desc(self) -> None:
        dest = os.path.join(self.tmp_dir, "query.bin")
        with patch("datatrove.io.tqdm") as mock_tqdm:
            mock_tqdm.return_value.__enter__.return_value = mock_tqdm.return_value
            download_file(f"{self.base_url}/file.bin?token=secret", dest, progress=True)
        self.assertEqual(Path(dest).read_bytes(), self.PAYLOAD)
        self.assertNotIn("secret", mock_tqdm.call_args.kwargs["desc"])
        self.assertIn("file.bin", mock_tqdm.call_args.kwargs["desc"])

    def test_download_non_http_uses_fsspec(self) -> None:
        src = os.path.join(self.tmp_dir, "src.bin")
        dest = os.path.join(self.tmp_dir, "dest.bin")
        Path(src).write_bytes(b"local-bytes")
        download_file(src, dest, progress=False)
        self.assertEqual(Path(dest).read_bytes(), b"local-bytes")

    def test_download_non_http_accepts_pathlib_path(self) -> None:
        src = Path(self.tmp_dir) / "src_path.bin"
        dest = Path(self.tmp_dir) / "dest_path.bin"
        src.write_bytes(b"pathlib-bytes")
        download_file(src, dest, progress=False)
        self.assertEqual(dest.read_bytes(), b"pathlib-bytes")


if __name__ == "__main__":
    unittest.main()
