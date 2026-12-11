import os
from urllib.parse import parse_qsl, urlencode, urlparse

import httpx

CONTENT_MAX_CHARS = 6000
SUMMARY_MAX_CHARS = 1200

_TRACKING = {"yclid", "gclid", "fbclid", "msclkid"}


def _s(value) -> str:
    return (value or "").strip()


def domain(url: str) -> str:
    return (urlparse(url).hostname or "").removeprefix("www.")


def norm_url(url: str) -> str:
    p = urlparse(url)
    kept = [(k, v) for k, v in parse_qsl(p.query, keep_blank_values=True)
            if not k.lower().startswith("utm_") and k.lower() not in _TRACKING]
    base = p.netloc.removeprefix("www.") + p.path.rstrip("/")
    return (base + "?" + urlencode(kept) if kept else base).lower()


def parse(data: dict) -> list[dict]:
    out: list[dict] = []
    seen: set[str] = set()
    for rank, item in enumerate(data.get("results") or []):
        url = _s(item.get("url"))
        key = norm_url(url)
        if not url or key in seen:
            continue
        seen.add(key)
        out.append({
            "rank": rank,
            "title": _s(item.get("title")) or _s(item.get("site_name")) or domain(url),
            "site": _s(item.get("site_name")) or domain(url),
            "url": url,                                  
            "snippet": _s(item.get("snippet")),
            "summary": _s(item.get("summary"))[:SUMMARY_MAX_CHARS],
            "content": _s(item.get("content"))[:CONTENT_MAX_CHARS],
            "date": (item.get("date") or "")[:10],       
            "score": item.get("rerank_score"),           
            "authority": item.get("authority"),          
        })
    return out


async def search(query: str, count: int = 10, need_content: bool = True) -> list[dict]:
    async with httpx.AsyncClient(timeout=20) as client:
        r = await client.post(
            "https://api.deepseek.com/v1/tools/search",
            headers={"Authorization": f"Bearer {os.environ['DEEPSEEK_API_KEY']}"},
            json={"query": query, "count": count, "need_content": need_content},
        )
    r.raise_for_status()
    return parse(r.json())