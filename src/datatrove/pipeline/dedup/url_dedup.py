"""
URL deduplication: helpers for the exact dedup blocks (ExactDedupSignature -> ExactFindDedups -> ExactDedupFilter).

Pages with the same (normalized) URL are duplicates; the longest page of each URL is kept:

    config = ExactDedupConfig(content_getter=document_url, document_priority=text_length_priority)

Exact text dedup uses the same blocks with content_getter=document_text.
These are module-level functions so that Slurm jobs can unpickle them.
"""

from urllib.parse import urlsplit, urlunsplit

from datatrove.data import Document


def normalize_url(url: str) -> str:
    """Lowercase scheme and host, drop the fragment (#...), the default port and a trailing slash.

    Args:
        url: the page's URL

    Returns:
        the normalized URL ("" for an empty one)
    """
    url = (url or "").strip()
    if not url:
        return ""
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:  # e.g. a port that is not a number
        return url
    host = (parts.hostname or "").lower()
    if port and (parts.scheme, port) not in (("http", 80), ("https", 443)):
        host = f"{host}:{port}"
    path = parts.path.rstrip("/") if parts.path not in ("", "/") else ""
    return urlunsplit((parts.scheme.lower(), host, path, parts.query, ""))


def document_url(doc: Document) -> str:
    """The normalized URL of a page; its id if it has no URL (so pages without a URL are never duplicates)."""
    return normalize_url(doc.metadata.get("url") or "") or f"id:{doc.id}"


def document_text(doc: Document) -> str:
    """The text of a page, for exact text dedup."""
    return doc.text


def text_length_priority(doc: Document) -> int:
    """Priority for URL dedup: the longest page of a URL is kept (in steps of 100 characters, 1..65535)."""
    return min(len(doc.text) // 100 + 1, 65535)
