"""Fetch book synopses from Open Library, then optionally Gemini."""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Optional

from .utils import get_api_key

_OPEN_LIBRARY_TIMEOUT = 6  # seconds; keep the UI snappy on a miss
_USER_AGENT = "BookMatchAI/1.0 (educational project)"


@dataclass
class Synopsis:
    text: Optional[str]
    source: str

    @property
    def label(self) -> str:
        return {
            "open_library": "From Open Library",
            "gemini": "AI-generated summary",
            "none": "No synopsis available",
        }.get(self.source, "")

    @property
    def found(self) -> bool:
        return bool(self.text)


def _http_get_json(url: str) -> Optional[dict]:
    """GET a URL and parse JSON, returning None on any failure."""
    try:
        req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
        with urllib.request.urlopen(req, timeout=_OPEN_LIBRARY_TIMEOUT) as resp:
            if resp.status != 200:
                return None
            return json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception:
        return None


def _coerce_description(desc) -> Optional[str]:
    """Normalize the Open Library description field."""
    if isinstance(desc, dict):
        desc = desc.get("value")
    if isinstance(desc, str):
        cleaned = desc.strip()
        for sep in ("\r\n----", "\n----", "([source]"):
            if sep in cleaned:
                cleaned = cleaned.split(sep)[0].strip()
        return cleaned or None
    return None


def _open_library_by_isbn(isbn: str) -> Optional[str]:
    isbn = str(isbn).replace("-", "").strip()
    if not isbn:
        return None
    data = _http_get_json(f"https://openlibrary.org/isbn/{isbn}.json")
    if not data:
        return None
    desc = _coerce_description(data.get("description"))
    if desc:
        return desc
    works = data.get("works") or []
    if works and isinstance(works[0], dict) and works[0].get("key"):
        work = _http_get_json(f"https://openlibrary.org{works[0]['key']}.json")
        if work:
            return _coerce_description(work.get("description"))
    return None


def _open_library_by_title(title: str, author: Optional[str]) -> Optional[str]:
    params = {"title": title, "limit": 1}
    if author:
        params["author"] = author
    url = "https://openlibrary.org/search.json?" + urllib.parse.urlencode(params)
    data = _http_get_json(url)
    docs = (data or {}).get("docs") or []
    if not docs:
        return None
    work_key = docs[0].get("key")
    if not work_key:
        return None
    work = _http_get_json(f"https://openlibrary.org{work_key}.json")
    if not work:
        return None
    return _coerce_description(work.get("description"))


def from_open_library(title: str, author: Optional[str] = None,
                      isbn: Optional[str] = None) -> Optional[str]:
    """Return a real description from Open Library, or None."""
    if isbn:
        desc = _open_library_by_isbn(isbn)
        if desc:
            return desc
    if title:
        return _open_library_by_title(title, author)
    return None


_GEMINI_PROMPT = (
    "Write a concise, spoiler-free 2-3 sentence synopsis for the book "
    "\"{title}\"{by_author}. If you are not confident the book exists, reply "
    "with exactly: UNKNOWN. Do not invent plot details for a book you don't "
    "recognize."
)


def from_gemini(title: str, author: Optional[str] = None,
                api_key: Optional[str] = None) -> Optional[str]:
    """Return a short AI-generated blurb, or None (incl. the safety 'UNKNOWN')."""
    key = api_key or get_api_key("GEMINI_API_KEY")
    if not key or not title:
        return None
    try:
        import google.generativeai as genai

        genai.configure(api_key=key)
        model = genai.GenerativeModel("gemini-2.5-flash")
        by_author = f" by {author}" if author else ""
        prompt = _GEMINI_PROMPT.format(title=title, by_author=by_author)
        resp = model.generate_content(prompt)
        text = (resp.text or "").strip()
    except Exception:
        return None
    if not text or text.upper().startswith("UNKNOWN"):
        return None
    return text


def fetch_synopsis(title: str, author: Optional[str] = None,
                   isbn: Optional[str] = None,
                   allow_gemini: bool = True,
                   api_key: Optional[str] = None) -> Synopsis:
    """Try Open Library first, then Gemini if allowed."""
    desc = from_open_library(title, author, isbn)
    if desc:
        return Synopsis(text=desc, source="open_library")

    if allow_gemini:
        ai = from_gemini(title, author, api_key=api_key)
        if ai:
            return Synopsis(text=ai, source="gemini")

    return Synopsis(text=None, source="none")
