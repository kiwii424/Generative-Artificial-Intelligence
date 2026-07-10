from qa_agent.core.chunking import (
    _classify_section_name,
    build_chunks,
    parse_sections,
    split_sentences,
    tokenize,
)

PAPER = """Abstract
We present a system for question answering over research papers. It retrieves evidence and generates grounded answers.

1. Introduction
Question answering over long documents is hard. Retrieval narrows the context. This paper describes a lightweight approach.

2. Methodology
We split papers into sections. Each section is chunked into overlapping sentence groups. BM25 scores each chunk against the question.

References
[1] Some citation that should be skipped entirely.
"""


def test_parse_sections_categories():
    sections = parse_sections(PAPER)
    cats = [c for c, _, _ in sections]
    assert "abstract" in cats
    assert "introduction" in cats
    assert "methodology" in cats
    assert "_skip" in cats  # references


def test_classify_section_name():
    assert _classify_section_name("3. Experimental Setup") == "experiments"
    assert _classify_section_name("Acknowledgments") == "_skip"
    assert _classify_section_name("Some Unusual Heading") == "content"


def test_split_sentences():
    sents = split_sentences("First sentence. Second one! Third? Done.")
    assert len(sents) == 4
    assert sents[0] == "First sentence."


def test_build_chunks_skips_references():
    chunks = build_chunks(PAPER)
    assert chunks, "should produce at least one chunk"
    joined = " ".join(chunks)
    assert "citation that should be skipped" not in joined


def test_build_chunks_handles_unstructured_text():
    text = "One plain paragraph without any headers. " * 5
    assert build_chunks(text)


def test_tokenize_lowercases_and_strips_punctuation():
    assert tokenize("BM25, Retrieval-Augmented!") == ["bm25", "retrieval", "augmented"]
