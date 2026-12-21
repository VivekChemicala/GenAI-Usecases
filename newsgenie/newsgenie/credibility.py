"""Source credibility scoring, misinformation filtering, and deduplication."""

from __future__ import annotations

import re
from urllib.parse import urlparse

from newsgenie.models import Article, CredibilityTier, WebResult

# Domain credibility registry based on editorial standards and fact-checking records.
TIER_1_DOMAINS: dict[str, float] = {
    "reuters.com": 0.97,
    "apnews.com": 0.97,
    "bbc.com": 0.95,
    "bbc.co.uk": 0.95,
    "npr.org": 0.94,
    "ft.com": 0.95,
    "bloomberg.com": 0.94,
    "wsj.com": 0.94,
    "economist.com": 0.94,
    "cnbc.com": 0.91,
    "marketwatch.com": 0.90,
    "finance.yahoo.com": 0.90,
    "techcrunch.com": 0.91,
    "arstechnica.com": 0.93,
    "theverge.com": 0.90,
    "wired.com": 0.91,
    "technologyreview.com": 0.95,
    "espn.com": 0.93,
    "theathletic.com": 0.92,
    "nytimes.com": 0.93,
    "washingtonpost.com": 0.92,
    "theguardian.com": 0.91,
    "nature.com": 0.97,
    "science.org": 0.97,
    "ieee.org": 0.95,
}

TIER_2_DOMAINS: dict[str, float] = {
    "forbes.com": 0.82,
    "businessinsider.com": 0.80,
    "zdnet.com": 0.83,
    "engadget.com": 0.81,
    "cnet.com": 0.82,
    "cbssports.com": 0.85,
    "sports.yahoo.com": 0.84,
    "skysports.com": 0.85,
    "foxsports.com": 0.80,
    "investopedia.com": 0.86,
    "seekingalpha.com": 0.76,
    "wikipedia.org": 0.82,
    "britannica.com": 0.88,
    "nbcnews.com": 0.86,
    "abcnews.go.com": 0.86,
    "cbsnews.com": 0.86,
    "cnn.com": 0.83,
}

FLAGGED_DOMAINS: set[str] = {
    "theonion.com",
    "babylonbee.com",
    "worldnewsdailyreport.com",
    "nationalreport.net",
    "infowars.com",
    "naturalnews.com",
    "beforeitsnews.com",
}

CLICKBAIT_PATTERNS = [
    re.compile(r"\byou won'?t believe\b", re.IGNORECASE),
    re.compile(r"\bshocking secret\b", re.IGNORECASE),
    re.compile(r"\bdoctors hate\b", re.IGNORECASE),
    re.compile(r"\bmind[- ]blown\b", re.IGNORECASE),
    re.compile(r"\b100%\s+guaranteed\b", re.IGNORECASE),
    re.compile(r"!{3,}"),
]

STOPWORDS = {
    "the", "a", "an", "and", "or", "in", "on", "at", "to", "for", "of", "with",
    "by", "is", "are", "was", "were", "be", "as", "from", "that", "this", "it",
    "after", "over", "new", "says", "say", "about", "into", "up", "out",
}


def extract_domain(url: str) -> str:
    """Extract normalized root/host domain from URL."""
    if not url:
        return ""
    try:
        host = urlparse(url).netloc.lower().strip()
        if host.startswith("www."):
            host = host[4:]
        return host
    except Exception:
        return ""


def _lookup_domain_score(domain: str) -> tuple[float, list[str]]:
    """Return base credibility score and flags for a domain."""
    if not domain:
        return 0.45, ["missing_domain"]

    # Check exact or parent domain matches
    parts = domain.split(".")
    candidates = [domain]
    if len(parts) > 2:
        candidates.append(".".join(parts[-2:]))

    for cand in candidates:
        if cand in FLAGGED_DOMAINS:
            return 0.15, ["flagged_unreliable_or_satire_domain"]
        if cand in TIER_1_DOMAINS:
            return TIER_1_DOMAINS[cand], []
        if cand in TIER_2_DOMAINS:
            return TIER_2_DOMAINS[cand], []

    if domain.endswith(".gov") or domain.endswith(".edu"):
        return 0.92, []

    return 0.60, ["unverified_source"]


def _tier_from_score(score: float) -> CredibilityTier:
    if score >= 0.88:
        return "Tier 1 - Verified"
    if score >= 0.72:
        return "Tier 2 - Established"
    if score >= 0.50:
        return "Tier 3 - Unverified"
    return "Flagged - Low"


def score_article(article: Article) -> Article:
    """Evaluate credibility of a single news article using source + content signals."""
    domain = article.domain or extract_domain(article.url)
    score, flags = _lookup_domain_score(domain)

    title = (article.title or "").strip()
    # Check sensationalist / clickbait signals
    for pattern in CLICKBAIT_PATTERNS:
        if pattern.search(title):
            score -= 0.25
            flags.append("sensationalist_headline")
            break

    # Excessive ALL-CAPS words in headline
    words = [w for w in re.findall(r"[A-Za-z]{3,}", title)]
    if len(words) >= 4:
        caps_ratio = sum(1 for w in words if w.isupper()) / len(words)
        if caps_ratio >= 0.6:
            score -= 0.15
            flags.append("excessive_all_caps")

    if not article.source or article.source.lower() in {"unknown", "n/a"}:
        score -= 0.10
        flags.append("missing_publisher")

    clamped = round(max(0.0, min(1.0, score)), 2)
    return article.model_copy(
        update={
            "domain": domain,
            "credibility_score": clamped,
            "credibility_tier": _tier_from_score(clamped),
            "credibility_flags": flags,
        }
    )


def score_web_result(result: WebResult) -> WebResult:
    """Score credibility of an external web search result."""
    domain = result.domain or extract_domain(result.url)
    score, _ = _lookup_domain_score(domain)
    clamped = round(max(0.0, min(1.0, score)), 2)
    return result.model_copy(
        update={
            "domain": domain,
            "credibility_score": clamped,
            "credibility_tier": _tier_from_score(clamped),
        }
    )


def _title_tokens(title: str) -> set[str]:
    tokens = set(re.findall(r"[a-z0-9]{3,}", title.lower()))
    return tokens - STOPWORDS


def _jaccard_similarity(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def verify_and_filter_articles(
    articles: list[Article],
    min_credibility: float = 0.50,
    max_items: int = 8,
) -> tuple[list[Article], int]:
    """Score, filter misinformation/low-credibility items, deduplicate, and rank."""
    scored = [score_article(a) for a in articles]

    kept: list[Article] = []
    filtered_out = 0
    seen_urls: set[str] = set()
    seen_token_sets: list[set[str]] = []

    # Sort highest credibility first so deduplication retains the most trustworthy source
    scored.sort(key=lambda a: a.credibility_score, reverse=True)

    for art in scored:
        if art.credibility_score < min_credibility:
            filtered_out += 1
            continue

        norm_url = art.url.split("?")[0].rstrip("/").lower()
        if norm_url and norm_url in seen_urls:
            continue

        tokens = _title_tokens(art.title)
        if any(_jaccard_similarity(tokens, prev) >= 0.72 for prev in seen_token_sets):
            continue

        if norm_url:
            seen_urls.add(norm_url)
        if tokens:
            seen_token_sets.append(tokens)
        kept.append(art)

        if len(kept) >= max_items:
            break

    return kept, filtered_out
