"""Optional web search with Tavily, Brave and public JSON providers."""

from __future__ import annotations

import gzip
import json
import logging
import os
import re
import time
from typing import Any
import urllib.parse
import urllib.request

LOG = logging.getLogger("skydive.providers")

USER_AGENT = "Skydive-2.0/1.0 (+https://local.skydive)"

TECH_QUERY_RE = re.compile(
    r"\b(error|exception|traceback|fedora|linux|wayland|python|bash|dnf|git|systemd|"
    r"bluetooth|wifi|pipewire|nvidia|cuda|docker|npm|pip|segfault|permission denied|"
    r"fix|install|command|terminal|code|bug|crash|failed)\b",
    re.I,
)


def active_free_providers() -> list[str]:
    """Return names of enabled optional free-tier providers (never exposes keys)."""
    active = ["gemini-free"]
    if os.environ.get("GROQ_API_KEY", "").strip():
        active.append("groq")
    if os.environ.get("OPENROUTER_API_KEY", "").strip():
        active.append("openrouter-free")
    if os.environ.get("TAVILY_API_KEY", "").strip():
        active.append("tavily")
    if os.environ.get("BRAVE_API_KEY", "").strip():
        active.append("brave")
    if "tavily" not in active and "brave" not in active:
        active.append("public-web-apis")
    return active


def _http_json(
    url: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    body: dict[str, Any] | None = None,
    timeout: float = 8.0,
) -> dict[str, Any]:
    hdrs = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    if headers:
        hdrs.update(headers)
    data: bytes | None = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
        if resp.headers.get("Content-Encoding", "").lower() == "gzip":
            raw = gzip.decompress(raw)
        return json.loads(raw.decode("utf-8", errors="replace"))


def _strip_html(text: str) -> str:
    return " ".join(re.sub(r"<[^>]+>", " ", str(text or "")).split())


def _tavily_search(
    query: str, api_key: str, *, max_results: int = 4, timeout: float = 8.0
) -> dict[str, Any]:
    payload = {
        "api_key": api_key,
        "query": query,
        "search_depth": "basic",
        "include_answer": True,
        "max_results": max(1, min(6, max_results)),
    }
    data = _http_json(
        "https://api.tavily.com/search", method="POST", body=payload, timeout=timeout
    )
    results = []
    for item in (data.get("results") or [])[:max_results]:
        results.append(
            {
                "title": str(item.get("title") or "").strip()[:120],
                "url": str(item.get("url") or "").strip(),
                "snippet": _strip_html(item.get("content") or "")[:280],
            }
        )
    answer = str(data.get("answer") or "").strip()
    return {
        "ok": bool(answer or results),
        "provider": "tavily",
        "answer": answer[:900],
        "results": results,
    }


def _brave_search(
    query: str, api_key: str, *, max_results: int = 4, timeout: float = 8.0
) -> dict[str, Any]:
    qs = urllib.parse.urlencode({"q": query, "count": max(1, min(6, max_results))})
    data = _http_json(
        f"https://api.search.brave.com/res/v1/web/search?{qs}",
        headers={"X-Subscription-Token": api_key, "Accept-Encoding": "gzip"},
        timeout=timeout,
    )
    web = (data.get("web") or {}).get("results") or []
    results = []
    for item in web[:max_results]:
        results.append(
            {
                "title": str(item.get("title") or "").strip()[:120],
                "url": str(item.get("url") or "").strip(),
                "snippet": _strip_html(item.get("description") or "")[:280],
            }
        )
    return {"ok": bool(results), "provider": "brave", "answer": "", "results": results}


def _request_timeout(deadline: float, attempts: int = 1) -> float:
    """Reserve part of the remaining socket budget for each later fallback."""
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("Search deadline reached")
    return remaining / attempts


def _public_apis_search(
    query: str, *, max_results: int, deadline: float
) -> dict[str, Any]:
    """Search DuckDuckGo, Stack Exchange and Wikipedia under a single deadline."""
    technical = bool(TECH_QUERY_RE.search(query))
    results: list[dict[str, str]] = []
    answer_parts: list[str] = []

    # 1. DuckDuckGo Instant Answer public JSON API
    try:
        qs = urllib.parse.urlencode(
            {"q": query, "format": "json", "no_html": "1", "skip_disambig": "1"}
        )
        ddg = _http_json(
            f"https://api.duckduckgo.com/?{qs}",
            timeout=_request_timeout(deadline, 3 if technical else 2),
        )
        abstract = str(ddg.get("AbstractText") or "").strip()
        if abstract:
            answer_parts.append(abstract[:500])
            if ddg.get("AbstractURL"):
                results.append(
                    {
                        "title": str(ddg.get("Heading") or query)[:120],
                        "url": str(ddg.get("AbstractURL")),
                        "snippet": abstract[:260],
                    }
                )
        for rel in (ddg.get("RelatedTopics") or [])[:3]:
            if isinstance(rel, dict) and rel.get("Text") and rel.get("FirstURL"):
                results.append(
                    {
                        "title": str(rel["Text"]).split(" - ")[0][:100],
                        "url": str(rel["FirstURL"]),
                        "snippet": str(rel["Text"])[:240],
                    }
                )
    except Exception as exc:
        LOG.debug("DuckDuckGo IA lookup skipped (%s)", type(exc).__name__)

    # 2. StackExchange public API for coding/Linux/troubleshooting queries
    if technical and len(results) < max_results:
        try:
            qs = urllib.parse.urlencode(
                {
                    "order": "desc",
                    "sort": "relevance",
                    "q": query,
                    "site": "stackoverflow",
                    "pagesize": 3,
                }
            )
            se = _http_json(
                f"https://api.stackexchange.com/2.3/search/advanced?{qs}",
                headers={"Accept-Encoding": "gzip"},
                timeout=_request_timeout(deadline, 2),
            )
            for item in (se.get("items") or [])[:3]:
                title = _strip_html(item.get("title") or "")
                link = str(item.get("link") or "")
                score = item.get("score", 0)
                answered = "answered" if item.get("is_answered") else "open"
                if title and link:
                    results.append(
                        {
                            "title": f"StackOverflow ({score}, {answered}): {title}"[
                                :120
                            ],
                            "url": link,
                            "snippet": f"Tags: {', '.join(item.get('tags') or [])}",
                        }
                    )
        except Exception as exc:
            LOG.debug("StackExchange lookup skipped (%s)", type(exc).__name__)

    # 3. Wikipedia public search JSON API for general knowledge, games, concepts, media
    if len(results) < max_results:
        try:
            qs = urllib.parse.urlencode(
                {
                    "action": "query",
                    "list": "search",
                    "srsearch": query,
                    "format": "json",
                    "srlimit": 3,
                }
            )
            wiki = _http_json(
                f"https://en.wikipedia.org/w/api.php?{qs}",
                timeout=_request_timeout(deadline),
            )
            for item in ((wiki.get("query") or {}).get("search") or [])[:3]:
                title = str(item.get("title") or "").strip()
                snippet = _strip_html(item.get("snippet") or "")
                if title:
                    url = f"https://en.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}"
                    results.append(
                        {"title": title[:120], "url": url, "snippet": snippet[:260]}
                    )
        except Exception as exc:
            LOG.debug("Wikipedia lookup skipped (%s)", type(exc).__name__)

    results = results[:max_results]
    return {
        "ok": bool(answer_parts or results),
        "provider": "public_apis",
        "answer": " ".join(answer_parts)[:900],
        "results": results,
    }


def free_web_search(
    query: str, *, max_results: int = 4, timeout: float = 4.0
) -> dict[str, Any]:
    """Try configured search providers before keyless sources, sharing one time budget."""
    clean = " ".join(str(query or "").split())[:240]
    if not clean:
        return {
            "ok": False,
            "provider": "none",
            "answer": "",
            "results": [],
            "error": "Empty query",
        }

    deadline = time.monotonic() + timeout
    options = (("TAVILY_API_KEY", _tavily_search), ("BRAVE_API_KEY", _brave_search))
    providers = [
        (env, key, search)
        for env, search in options
        if (key := os.getenv(env, "").strip())
    ]
    for index, (env, key, search) in enumerate(providers):
        try:
            budget = _request_timeout(deadline, len(providers) - index + 1)
            res = search(clean, key, max_results=max_results, timeout=budget)
            if res.get("ok"):
                return res
        except Exception as exc:
            LOG.warning(
                "%s search failed (%s)", env.partition("_")[0], type(exc).__name__
            )

    return _public_apis_search(clean, max_results=max_results, deadline=deadline)


def format_search_summary(data: dict[str, Any]) -> tuple[str, list[str]]:
    """Format structured search results into a crisp text block plus deduplicated URL list."""
    parts: list[str] = []
    urls: list[str] = []
    if data.get("answer"):
        parts.append(str(data["answer"]).strip())
    for idx, item in enumerate(data.get("results") or [], 1):
        title = item.get("title") or "Result"
        snippet = item.get("snippet") or ""
        url = item.get("url") or ""
        if url and url not in urls:
            urls.append(url)
        line = f"{idx}. {title}: {snippet}".strip(": ")
        if url:
            line += f" ({url})"
        parts.append(line)
    return "\n".join(parts)[:1300], urls[:4]
