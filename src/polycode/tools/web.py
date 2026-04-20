"""
Web tools — fetch URLs and search the web.

  fetch_url    — download a page and strip it to readable text (httpx)
  web_search   — DuckDuckGo instant-answer API (no API key required)

Both are auto-approved: they are read-only and make no changes locally.
"""

from __future__ import annotations

import re

import httpx

from polycode.tools.registry import tool

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (compatible; polycode/0.1; +https://github.com/polycode)"
    )
}
_TIMEOUT = 15
_MAX_CHARS = 8_000


def _strip_html(html: str) -> str:
    """Remove HTML tags and collapse whitespace."""
    text = re.sub(r"<style[^>]*>.*?</style>", "", html, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<script[^>]*>.*?</script>", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"&nbsp;", " ", text)
    text = re.sub(r"&lt;", "<", text)
    text = re.sub(r"&gt;", ">", text)
    text = re.sub(r"&amp;", "&", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


@tool(permission="auto")
async def fetch_url(url: str, max_chars: int = 8000) -> str:
    """Fetch the content of a URL and return it as clean readable text.

    HTML is stripped to plain text. Output is capped at max_chars characters.

    Args:
        url: The URL to fetch.
        max_chars: Maximum characters to return (default 8000).
    """
    try:
        async with httpx.AsyncClient(
            headers=_HEADERS, timeout=_TIMEOUT, follow_redirects=True
        ) as client:
            resp = await client.get(url)
            resp.raise_for_status()

        ct = resp.headers.get("content-type", "")
        if "html" in ct:
            text = _strip_html(resp.text)
        else:
            text = resp.text  # JSON, plain text, etc.

        cap = min(max_chars, _MAX_CHARS)
        if len(text) > cap:
            text = text[:cap] + f"\n… [truncated — {len(text) - cap} chars omitted]"

        return text or "(empty response)"

    except httpx.HTTPStatusError as exc:
        return f"[error] HTTP {exc.response.status_code}: {url}"
    except httpx.RequestError as exc:
        return f"[error] Request failed: {exc}"


@tool(permission="auto")
async def web_search(query: str, num_results: int = 5) -> str:
    """Search the web using DuckDuckGo and return a list of results.

    No API key required. Returns titles, URLs, and short snippets.

    Args:
        query: Search query string.
        num_results: Number of results to return (default 5, max 10).
    """
    num_results = min(num_results, 10)

    # DuckDuckGo HTML search (no JS, no key)
    search_url = "https://html.duckduckgo.com/html/"
    params = {"q": query, "kl": "us-en"}

    try:
        async with httpx.AsyncClient(
            headers=_HEADERS, timeout=_TIMEOUT, follow_redirects=True
        ) as client:
            resp = await client.post(search_url, data=params)
            resp.raise_for_status()

        # Extract results from raw HTML with regex (avoids BS4 dependency)
        results: list[str] = []

        # DuckDuckGo HTML result pattern
        result_blocks = re.findall(
            r'<a[^>]+class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>'
            r'.*?<a[^>]+class="result__snippet"[^>]*>(.*?)</a>',
            resp.text,
            re.DOTALL,
        )

        for url, title, snippet in result_blocks[:num_results]:
            title_clean = _strip_html(title).strip()
            snippet_clean = _strip_html(snippet).strip()
            # DDG wraps URLs in redirects — extract the real URL
            real_url = re.sub(r"//duckduckgo\.com/l/\?[^&]+&uddg=", "", url)
            real_url = real_url.strip()
            results.append(f"**{title_clean}**\n{real_url}\n{snippet_clean}")

        if not results:
            return f"No results found for: {query}"

        return f"Search results for: {query}\n\n" + "\n\n---\n\n".join(results)

    except httpx.RequestError as exc:
        return f"[error] Search failed: {exc}"
