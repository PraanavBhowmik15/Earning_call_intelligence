"""Seeking Alpha transcript scraper.

NOTE: Seeking Alpha actively blocks automated access. This scraper is designed
as a best-effort fallback with three layers:

    1) Try the public article URL if provided.
    2) If blocked (403/Cloudflare challenge), raise a clear error so upstream
       code can fall back to another source.
    3) A `from_html` helper accepts locally-saved HTML so users who have paid
       access can save the page and feed it in.

We do not try to defeat any anti-bot protections. For production use, sign an
API agreement with a data vendor (Seeking Alpha, FactSet, or a Whisper-based
pipeline against live audio streams).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import requests
from bs4 import BeautifulSoup


USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/605.1.15 "
    "(KHTML, like Gecko) Version/17.0 Safari/605.1.15"
)


@dataclass
class ScrapedTranscript:
    url: str
    title: str
    body: str


class SeekingAlphaScraper:
    """Best-effort scraper. Raises a clear error if blocked."""

    def __init__(self, timeout: int = 20, session: requests.Session | None = None) -> None:
        self.timeout = timeout
        self.session = session or requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT, "Accept-Language": "en-US,en;q=0.9"})

    def fetch(self, url: str) -> ScrapedTranscript:
        resp = self.session.get(url, timeout=self.timeout)
        if resp.status_code in (403, 429) or "Just a moment" in resp.text:
            raise RuntimeError(
                "Seeking Alpha blocked the scrape (anti-bot). "
                "Save the transcript HTML locally and call from_html(html_text) instead."
            )
        resp.raise_for_status()
        return self.from_html(resp.text, url=url)

    @staticmethod
    def from_html(html: str, url: str = "") -> ScrapedTranscript:
        soup = BeautifulSoup(html, "lxml")
        title = (soup.title.string or "").strip() if soup.title else ""
        # SA wraps main transcript in <div data-test-id="article-content"> or similar;
        # this selector is a best effort and may need updating.
        article = (
            soup.find("div", attrs={"data-test-id": "article-content"})
            or soup.find("article")
            or soup
        )
        paragraphs = [p.get_text(" ", strip=True) for p in article.find_all("p")]
        body = "\n\n".join(p for p in paragraphs if p)
        return ScrapedTranscript(url=url, title=title, body=body)

    # -- convert an SA-style scraped transcript into our standard format ----
    @staticmethod
    def to_standard_format(scraped: ScrapedTranscript, ticker: str, quarter: str) -> str:
        """Convert scraped text into the COMPANY/QUARTER header + [ROLE: Name] blocks
        we use in data/transcripts. Best-effort speaker detection.
        """
        lines = scraped.body.split("\n")
        rewritten: list[str] = [
            f"COMPANY: {ticker} (scraped transcript)",
            f"QUARTER: {quarter}",
            "",
            "================================================================================",
            "PREPARED REMARKS",
            "================================================================================",
            "",
        ]
        in_qa = False
        for raw in lines:
            line = raw.strip()
            if not line:
                rewritten.append("")
                continue
            if re.match(r"(?i)question[-\s]*and[-\s]*answer", line) or "Q&A" in line.upper():
                in_qa = True
                rewritten.append("")
                rewritten.append("================================================================================")
                rewritten.append("Q&A SESSION")
                rewritten.append("================================================================================")
                rewritten.append("")
                continue
            # Speaker pattern like "John Doe - CEO"
            m = re.match(r"^([A-Z][A-Za-z.\-\s]+?)\s*[-–]\s*(CEO|CFO|COO|CTO|Analyst|Operator|IR)\b", line)
            if m:
                name, role = m.group(1).strip(), m.group(2).upper()
                rewritten.append(f"[{role}: {name}]")
                continue
            rewritten.append(line)
        rewritten.append("")
        rewritten.append("=== END OF TRANSCRIPT ===")
        return "\n".join(rewritten)
