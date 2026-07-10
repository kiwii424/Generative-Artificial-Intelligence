"""Section-aware parsing and sentence-overlap chunking of research-paper text."""

import re
from typing import List, Tuple

from qa_agent.config import get_settings

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
TOKEN_RE = re.compile(r"[A-Za-z0-9]+")

_SECTION_CATEGORIES = {
    "abstract": "abstract",
    "introduction": "introduction",
    "related work": "related_work", "background": "related_work",
    "prior work": "related_work", "literature": "related_work",
    "method": "methodology", "methodology": "methodology",
    "approach": "methodology", "model": "methodology",
    "framework": "methodology", "system": "methodology",
    "proposed": "methodology", "architecture": "methodology",
    "experiment": "experiments", "experiments": "experiments",
    "experimental": "experiments", "setup": "experiments",
    "evaluation": "experiments", "implementation": "experiments",
    "result": "results", "results": "results",
    "analysis": "results", "discussion": "results",
    "finding": "results", "findings": "results",
    "performance": "results",
    "conclusion": "conclusion", "conclusions": "conclusion",
    "summary": "conclusion", "future work": "conclusion",
    "data": "data", "dataset": "data", "datasets": "data",
    "corpus": "data", "corpora": "data",
    "acknowledgment": "_skip", "acknowledgments": "_skip",
    "acknowledgement": "_skip", "references": "_skip",
    "appendix": "_skip", "supplementary": "_skip",
}


def _classify_section_name(header: str) -> str:
    h = re.sub(r"^\d+[\.\)]\s*", "", header).strip().lower()
    h = re.sub(r"\s+", " ", h)
    h = h.split(":::")[0].strip()
    if h in _SECTION_CATEGORIES:
        return _SECTION_CATEGORIES[h]
    for pattern, category in _SECTION_CATEGORIES.items():
        if pattern in h:
            return category
    return "content"


def parse_sections(full_text: str) -> List[Tuple[str, str, str]]:
    if full_text.count("\\n") > full_text.count("\n"):
        full_text = full_text.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\t", "\t")
    parts = re.split(r"\n\n+", full_text.strip())
    sections: List[Tuple[str, str, str]] = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        lines = part.split("\n", 1)
        header = lines[0].strip()
        body = lines[1].strip() if len(lines) > 1 else ""
        if len(header) < 80 and body and not header.endswith("."):
            category = _classify_section_name(header)
            sections.append((category, header, body))
        else:
            if sections:
                prev_cat, prev_hdr, prev_body = sections[-1]
                sections[-1] = (prev_cat, prev_hdr, prev_body + " " + part)
            else:
                sections.append(("abstract", "", part))
    return sections


def split_sentences(text: str) -> List[str]:
    text = re.sub(r"\s+", " ", text).strip()
    parts = SENT_SPLIT.split(text)
    return [p.strip() for p in parts if p.strip()]


def _chunk_body(body: str) -> List[str]:
    settings = get_settings()
    sents = split_sentences(body)
    chunks: List[str] = []
    i = 0
    while i < len(sents):
        buf: List[str] = []
        size = 0
        j = i
        while j < len(sents):
            s = sents[j]
            if size and size + len(s) + 1 > settings.child_max_chars:
                break
            buf.append(s)
            size += len(s) + 1
            j += 1
            if size >= settings.child_target_chars:
                break
        if not buf:
            break
        chunks.append(" ".join(buf))
        if j >= len(sents):
            break
        i = max(j - settings.sentence_overlap, i + 1)
    return chunks


def build_chunks(text: str) -> List[str]:
    sections = parse_sections(text)
    chunks: List[str] = []
    for cat, _hdr, body in sections:
        if cat == "_skip":
            continue
        chunks.extend(_chunk_body(body))
    if not chunks:
        chunks = _chunk_body(text)
    return chunks


def tokenize(text: str) -> List[str]:
    return [t.lower() for t in TOKEN_RE.findall(text)]
