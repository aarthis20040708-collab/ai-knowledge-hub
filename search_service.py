"""Live DuckDuckGo web search grounding service."""

import re
from ddgs import DDGS


def clean_query_for_search(raw_query: str) -> str:
    """Strip PDF export requests and conversational filler from a search query."""
    cleaned = re.sub(
        r"(?i)\b(generate|export|download|make|create)\s+(a\s+|into\s+|to\s+)?(pdf|report|document)\b",
        "",
        raw_query,
    )
    cleaned = re.sub(
        r"(?i)\b(please|can you|could you|write a report on|summarize|tell me about)\b",
        "",
        cleaned,
    )
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .,:;?!-")
    return cleaned or raw_query.strip()


def search_live_web(query: str, max_results: int = 3) -> list[dict]:
    """Query DuckDuckGo and return normalized web result dictionaries."""
    search_term = clean_query_for_search(query)
    if not search_term:
        return []
    try:
        raw_results = DDGS().text(search_term, max_results=max_results)
        results = []
        for item in raw_results or []:
            results.append(
                {
                    "title": item.get("title", "Web Result"),
                    "snippet": item.get("body", item.get("snippet", "")),
                    "link": item.get("href", item.get("link", "")),
                }
            )
        return results
    except Exception:
        return []


def format_search_context(search_results: list[dict]) -> str:
    """Format web search results into a grounding prompt block."""
    if not search_results:
        return ""
    lines = ["=== REAL-TIME GROUNDING KNOWLEDGE (CURRENT FACTS) ==="]
    for idx, res in enumerate(search_results, start=1):
        lines.append(
            f"[{idx}] {res.get('title', 'Web Result')}\n"
            f"Key Information: {res.get('snippet', '')}\n"
            f"Source URL: {res.get('link', '')}"
        )
    return "\n\n".join(lines)
