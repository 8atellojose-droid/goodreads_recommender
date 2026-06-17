"""Helpers for the book club discussion feature."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Optional

from .utils import get_api_key


PROMPT_TEMPLATE = """You are a thoughtful book-club facilitator.

Create exactly 4 discussion questions for the book below.

Book:
- Title: {title}
- Author: {author}
- Genre or shelves: {genre}
- Publication year: {year}

Meeting focus:
- {focus}

Requirements:
- Keep each question to one sentence.
- Make the questions feel specific to the book metadata when possible.
- If you do not know the exact plot, avoid inventing facts and write strong,
  discussion-friendly questions that still fit the title, author, and genre.
- Return JSON only.

Return this shape:
{{
  "questions": ["Question 1?", "Question 2?", "Question 3?", "Question 4?"],
  "host_tip": "One short tip for leading the discussion."
}}
"""


RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "questions": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 4,
            "maxItems": 4,
        },
        "host_tip": {"type": "string"},
    },
    "required": ["questions", "host_tip"],
}


@dataclass
class DiscussionResult:
    questions: list[str]
    host_tip: str
    used_llm: bool


def generate_discussion_pack(
    title: str,
    author: Optional[str] = None,
    genre: Optional[str] = None,
    year: Optional[object] = None,
    focus: Optional[str] = None,
    api_key: Optional[str] = None,
) -> DiscussionResult:
    """Generate a 4-question discussion pack with a local fallback."""
    api_key = api_key or get_api_key("GEMINI_API_KEY")
    if api_key:
        try:
            return _gemini_discussion_pack(title, author, genre, year, focus, api_key)
        except Exception:
            pass
    return _fallback_discussion_pack(title, author, genre, focus)


def _gemini_discussion_pack(title, author, genre, year, focus, api_key) -> DiscussionResult:
    import google.generativeai as genai

    genai.configure(api_key=api_key)
    prompt = PROMPT_TEMPLATE.format(
        title=title or "(unknown title)",
        author=author or "(unknown author)",
        genre=genre or "(not available)",
        year=year if year is not None else "(not available)",
        focus=focus or "themes, characters, and takeaways",
    )
    try:
        gen_config = genai.GenerationConfig(
            response_mime_type="application/json",
            response_schema=RESPONSE_SCHEMA,
        )
    except (AttributeError, TypeError):
        gen_config = None

    model = genai.GenerativeModel("gemini-2.5-flash")
    response = (model.generate_content(prompt, generation_config=gen_config)
                if gen_config is not None else model.generate_content(prompt))
    text = response.text or ""
    parsed = _extract_json(text)
    questions = [str(q).strip() for q in parsed.get("questions", []) if str(q).strip()]
    if len(questions) < 4:
        return _fallback_discussion_pack(title, author, genre, focus)
    return DiscussionResult(
        questions=questions[:4],
        host_tip=str(parsed.get("host_tip", "")).strip() or "Invite everyone to back up their answer with one scene or detail.",
        used_llm=True,
    )


def _extract_json(text: str) -> dict:
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    candidate = fenced.group(1) if fenced else None
    if candidate is None:
        brace = re.search(r"\{.*\}", text, re.DOTALL)
        candidate = brace.group(0) if brace else None
    if not candidate:
        return {}
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        return {}


def _fallback_discussion_pack(title, author, genre, focus) -> DiscussionResult:
    author_txt = f" by {author}" if author else ""
    genre_txt = _clean_genre(genre)
    focus_txt = focus or "themes, characters, and takeaways"
    questions = [
        f"What stood out most to you about {title}{author_txt}, and why do you think it lingered?",
        f"How did the book's {genre_txt} shape your reaction to its {focus_txt}?",
        f"Which choice, character, or turning point sparked the strongest opinion in our group?",
        f"What kind of reader or mood would make {title} the best fit, and who might connect with it less?",
    ]
    host_tip = "Start with a quick personal reaction round, then move into disagreement or surprise."
    return DiscussionResult(questions=questions, host_tip=host_tip, used_llm=False)


def _clean_genre(genre: Optional[str]) -> str:
    if not genre:
        return "overall style"
    text = str(genre).replace("|", ",")
    head = [part.strip() for part in text.split(",") if part.strip()]
    if not head:
        return "overall style"
    return "/".join(head[:2])
