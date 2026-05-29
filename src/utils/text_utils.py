"""Shared text utilities: parsing, speaker segmentation, chunking."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Iterator


SPEAKER_PATTERN = re.compile(r"^\[([A-Z]+):\s*([^\]]+)\]")
HEADER_KV_PATTERN = re.compile(r"^([A-Z][A-Z ]+):\s*(.+)$")


@dataclass
class Turn:
    """A single speaker turn within the call."""
    speaker_role: str           # "CEO", "CFO", "ANALYST", "OPERATOR", ...
    speaker_name: str
    section: str                # "prepared" | "qa"
    text: str
    turn_index: int = 0
    paragraph_index: int = 0    # position within the speaker's turn

    @property
    def is_mgmt(self) -> bool:
        return self.speaker_role in {"CEO", "CFO", "COO", "CTO", "IR", "PRESIDENT"}

    @property
    def is_analyst(self) -> bool:
        return self.speaker_role == "ANALYST"


@dataclass
class Transcript:
    ticker: str
    quarter: str
    call_date: str = ""
    fiscal_period: str = ""
    turns: list[Turn] = field(default_factory=list)

    @property
    def mgmt_turns(self) -> list[Turn]:
        return [t for t in self.turns if t.is_mgmt]

    @property
    def qa_turns(self) -> list[Turn]:
        return [t for t in self.turns if t.section == "qa"]

    def qa_pairs(self) -> list[tuple[Turn, list[Turn]]]:
        """Return (analyst_question, [management_responses]) pairs."""
        pairs: list[tuple[Turn, list[Turn]]] = []
        current_q: Turn | None = None
        current_a: list[Turn] = []
        for t in self.qa_turns:
            if t.is_analyst:
                if current_q is not None:
                    pairs.append((current_q, current_a))
                current_q = t
                current_a = []
            elif t.is_mgmt and current_q is not None:
                current_a.append(t)
        if current_q is not None:
            pairs.append((current_q, current_a))
        return pairs


def parse_transcript(text: str, default_ticker: str = "", default_quarter: str = "") -> Transcript:
    """Parse our sample transcript format into a Transcript dataclass."""
    lines = text.splitlines()
    meta: dict[str, str] = {}
    body_start = 0
    for i, line in enumerate(lines):
        m = HEADER_KV_PATTERN.match(line.strip())
        if m and i < 20:
            meta[m.group(1).strip()] = m.group(2).strip()
        if line.startswith("====") and "PREPARED" in "".join(lines[max(0, i - 1):i + 2]).upper():
            body_start = i
            break
    ticker = _extract_ticker(meta.get("COMPANY", default_ticker))
    quarter = meta.get("QUARTER", default_quarter)

    turns: list[Turn] = []
    current_role = ""
    current_name = ""
    current_section = "prepared"
    buffer: list[str] = []
    turn_idx = 0

    def flush() -> None:
        nonlocal buffer, turn_idx
        if not buffer or not current_role:
            return
        text_block = " ".join(b.strip() for b in buffer if b.strip())
        if text_block:
            # Split into paragraphs (sentences for finer granularity)
            paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text_block) if p.strip()] or [text_block]
            for p_idx, p in enumerate(paragraphs):
                turns.append(
                    Turn(
                        speaker_role=current_role,
                        speaker_name=current_name,
                        section=current_section,
                        text=p,
                        turn_index=turn_idx,
                        paragraph_index=p_idx,
                    )
                )
            turn_idx += 1
        buffer = []

    for line in lines[body_start:]:
        stripped = line.strip()
        if not stripped:
            continue
        if "Q&A SESSION" in stripped.upper():
            flush()
            current_section = "qa"
            continue
        if "PREPARED REMARKS" in stripped.upper():
            flush()
            current_section = "prepared"
            continue
        if stripped.startswith("====") or stripped.startswith("==="):
            continue
        if stripped.startswith("END OF TRANSCRIPT"):
            flush()
            break
        m = SPEAKER_PATTERN.match(stripped)
        if m:
            flush()
            current_role = m.group(1).strip().upper()
            current_name = m.group(2).strip()
            continue
        buffer.append(stripped)
    flush()

    return Transcript(
        ticker=ticker or default_ticker,
        quarter=quarter or default_quarter,
        call_date=meta.get("CALL DATE", ""),
        fiscal_period=meta.get("FISCAL PERIOD", ""),
        turns=turns,
    )


def _extract_ticker(company_field: str) -> str:
    """Pull a ticker-looking token from a COMPANY: line."""
    if not company_field:
        return ""
    m = re.match(r"([A-Z]{1,6})\b", company_field)
    return m.group(1) if m else company_field.split()[0] if company_field else ""


def iter_sentences(text: str) -> Iterator[str]:
    """A simple sentence splitter that's good enough for transcripts."""
    pieces = re.split(r"(?<=[.!?])\s+(?=[A-Z])", text.strip())
    for p in pieces:
        p = p.strip()
        if p:
            yield p


def chunk_text(text: str, max_words: int = 120) -> list[str]:
    """Chunk a body of text into ~max_words chunks preserving sentence boundaries."""
    chunks: list[str] = []
    current: list[str] = []
    current_words = 0
    for sent in iter_sentences(text):
        words = len(sent.split())
        if current_words + words > max_words and current:
            chunks.append(" ".join(current))
            current = [sent]
            current_words = words
        else:
            current.append(sent)
            current_words += words
    if current:
        chunks.append(" ".join(current))
    return chunks


def load_transcript_file(path: str | "Path") -> Transcript:  # type: ignore[name-defined]
    from pathlib import Path
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    stem = p.stem  # e.g. NVDA_Q4_2024
    parts = stem.split("_", 1)
    default_ticker = parts[0] if parts else ""
    default_quarter = parts[1] if len(parts) > 1 else ""
    return parse_transcript(text, default_ticker=default_ticker, default_quarter=default_quarter)
