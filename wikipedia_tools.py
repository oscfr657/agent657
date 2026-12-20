"""Wikipedia lookup and fact-answering tools for agent657."""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from ollama import Client, chat

from utils import DEFAULT_OLLAMA_URL, OLLAMA_MODEL

WIKIPEDIA_USER_AGENT = "agent657/0.1 (local AI agent; +https://github.com/oscfr657/agent657)"
REQUEST_TIMEOUT_SECONDS = 15


def _ollama_base_host(ollama_url: str) -> str | None:
    """Extracts a base host URL if a custom Ollama endpoint differs from DEFAULT_OLLAMA_URL."""
    normalized = (ollama_url or "").strip().rstrip("/")
    default_normalized = DEFAULT_OLLAMA_URL.rstrip("/")
    if not normalized or normalized == default_normalized:
        return None
    parsed = urllib.parse.urlparse(normalized)
    if parsed.scheme and parsed.netloc:
        return f"{parsed.scheme}://{parsed.netloc}"
    return normalized


def _http_get_json(url: str, params: dict[str, Any] | None = None) -> Any:
    if params:
        query = urllib.parse.urlencode(params)
        sep = "&" if "?" in url else "?"
        url = f"{url}{sep}{query}"

    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": WIKIPEDIA_USER_AGENT,
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_SECONDS) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw)


def search_wikipedia(query: str, limit: int = 5, lang: str = "en") -> str:
    """Searches Wikipedia titles and descriptions using the MediaWiki OpenSearch API.

    Args:
        query: Search terms to look up on Wikipedia.
        limit: Maximum number of results to return (1-10).
        lang: Wikipedia language code (e.g., 'en', 'sv', 'de').
    """
    q = (query or "").strip()
    if not q:
        return "Error: Please provide a non-empty search query."

    lang_code = (lang or "en").strip().lower()
    capped_limit = max(1, min(int(limit), 10))
    api_url = f"https://{lang_code}.wikipedia.org/w/api.php"

    try:
        data = _http_get_json(
            api_url,
            {
                "action": "opensearch",
                "namespace": "0",
                "search": q,
                "limit": capped_limit,
                "format": "json",
            },
        )
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        return f"Error searching Wikipedia ({lang_code}): {exc}"

    if not isinstance(data, list) or len(data) < 4:
        return f"No Wikipedia results found for '{q}'."

    titles = data[1] or []
    descriptions = data[2] or []
    urls = data[3] or []

    if not titles:
        return f"No Wikipedia results found for '{q}'."

    lines = [f"Wikipedia search results for '{q}' ({lang_code}):"]
    for idx, title in enumerate(titles):
        desc = descriptions[idx] if idx < len(descriptions) and descriptions[idx] else "No description"
        url = urls[idx] if idx < len(urls) else ""
        lines.append(f"- {title}: {desc} ({url})")
    return "\n".join(lines)


def read_wikipedia_article(
    title: str,
    lang: str = "en",
    max_chars: int = 4000,
) -> str:
    """Fetches a Wikipedia article summary and extract using the REST summary API with Action API fallback.

    Args:
        title: Exact or approximate Wikipedia article title.
        lang: Wikipedia language code (e.g., 'en', 'sv', 'de').
        max_chars: Maximum characters of article extract to include.
    """
    clean_title = (title or "").strip()
    if not clean_title:
        return "Error: Please provide a Wikipedia article title."

    lang_code = (lang or "en").strip().lower()
    encoded_title = urllib.parse.quote(clean_title.replace(" ", "_"), safe="")
    summary_url = f"https://{lang_code}.wikipedia.org/api/rest_v1/page/summary/{encoded_title}"

    try:
        payload = _http_get_json(summary_url)
        if payload.get("type") == "disambiguation":
            return (
                f"'{clean_title}' is a disambiguation page on {lang_code}.wikipedia.org. "
                f"Call search_wikipedia(query='{clean_title}') to pick a specific article."
            )

        page_title = payload.get("title", clean_title)
        extract = (payload.get("extract") or "").strip()
        page_url = (
            payload.get("content_urls", {})
            .get("desktop", {})
            .get("page", f"https://{lang_code}.wikipedia.org/wiki/{encoded_title}")
        )

        if extract:
            trimmed = extract[:max_chars]
            if len(extract) > max_chars:
                trimmed += "... [truncated]"
            return f"Title: {page_title}\nURL: {page_url}\nExtract:\n{trimmed}"
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            return f"Error reading Wikipedia article '{clean_title}' ({lang_code}): HTTP {exc.code}"
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        return f"Error reading Wikipedia article '{clean_title}' ({lang_code}): {exc}"

    # Fallback: Action API text extract (handles redirects / alternate casing)
    api_url = f"https://{lang_code}.wikipedia.org/w/api.php"
    try:
        data = _http_get_json(
            api_url,
            {
                "action": "query",
                "prop": "extracts|info",
                "inprop": "url",
                "explaintext": "1",
                "exintro": "1",
                "redirects": "1",
                "titles": clean_title,
                "format": "json",
            },
        )
        pages = data.get("query", {}).get("pages", {})
        for page in pages.values():
            if page.get("missing"):
                continue
            page_title = page.get("title", clean_title)
            extract = (page.get("extract") or "").strip()
            fullurl = page.get("fullurl", f"https://{lang_code}.wikipedia.org/wiki/{encoded_title}")
            if extract:
                trimmed = extract[:max_chars]
                if len(extract) > max_chars:
                    trimmed += "... [truncated]"
                return f"Title: {page_title}\nURL: {fullurl}\nExtract:\n{trimmed}"
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        return f"Error reading Wikipedia fallback for '{clean_title}': {exc}"

    return f"Article '{clean_title}' not found on {lang_code}.wikipedia.org."


def answer_from_wikipedia(
    question: str,
    topic: str | None = None,
    lang: str = "en",
    model: str = OLLAMA_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
) -> str:
    """Answers a factual question grounded strictly in retrieved Wikipedia content using Ollama.

    Args:
        question: Factual question to answer.
        topic: Optional Wikipedia article title; if omitted, searches using the question.
        lang: Wikipedia language code (e.g., 'en', 'sv', 'de').
        model: Ollama model name (defaults to OLLAMA_MODEL from .env).
        ollama_url: Ollama endpoint URL (defaults to OLLAMA_URL from .env).
    """
    q = (question or "").strip()
    if not q:
        return "Error: Please provide a non-empty question."

    target_title = (topic or "").strip()
    if not target_title:
        search_output = search_wikipedia(q, limit=1, lang=lang)
        first_line = next((ln for ln in search_output.splitlines() if ln.startswith("- ")), "")
        if first_line and ":" in first_line:
            target_title = first_line[2:].split(":", 1)[0].strip()
        else:
            target_title = q

    article_data = read_wikipedia_article(target_title, lang=lang, max_chars=4500)
    if article_data.startswith("Error:") or article_data.endswith("not found on " + lang + ".wikipedia.org."):
        return f"Could not ground answer in Wikipedia. {article_data}"

    messages = [
        {
            "role": "system",
            "content": (
                "You are a factual assistant. Answer the user's question using ONLY the provided "
                "Wikipedia extract. If the extract does not contain the answer, say so clearly. "
                "Include the Wikipedia article URL as a source at the end."
            ),
        },
        {
            "role": "user",
            "content": f"Question: {q}\n\nWikipedia Source:\n{article_data}",
        },
    ]

    try:
        host = _ollama_base_host(ollama_url)
        client = Client(host=host) if host else None
        response = (
            client.chat(model=model, messages=messages, options={"temperature": 0.2})
            if client
            else chat(model=model, messages=messages, options={"temperature": 0.2})
        )
        answer = (response.message.content or "").strip()
        return answer or "Error: Ollama returned an empty response."
    except Exception as exc:
        return f"Error generating grounded answer with Ollama ({model}): {exc}"
