"""
summarizer/chunker.py — Sentence-aware transcript chunker.

Splits a long transcript into chunks that fit within the model's
token budget (800 tokens per chunk), respecting sentence boundaries.

This is a key research contribution: naive character/token splitting
breaks mid-sentence and hurts summary quality. We use sentence
boundaries from the Whisper segments when available, falling back
to NLTK sentence tokenization on raw text.
"""

import re
from dataclasses import dataclass
from asr.transcribe import TranscriptSegment

try:
    import nltk
    nltk.data.find("tokenizers/punkt")
except LookupError:
    import nltk
    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)
from nltk.tokenize import sent_tokenize


MAX_CHUNK_TOKENS = 800    # conservative — leaves room for prompt template
AVG_CHARS_PER_TOKEN = 4   # rough estimate for fast pre-filtering


@dataclass
class TranscriptChunk:
    text: str
    start: float    # start time in seconds (from Whisper segments)
    end: float      # end time in seconds
    chunk_index: int


def _estimate_tokens(text: str) -> int:
    return len(text) // AVG_CHARS_PER_TOKEN


def chunk_from_segments(
    segments: list[TranscriptSegment],
    max_tokens: int = MAX_CHUNK_TOKENS,
) -> list[TranscriptChunk]:
    """
    Chunk using Whisper segment boundaries.
    Each segment is a natural speech unit — we accumulate segments
    until we approach the token budget, then start a new chunk.
    Preferred method when Whisper segments are available.
    """
    chunks = []
    current_texts = []
    current_start = segments[0].start if segments else 0.0
    current_tokens = 0
    chunk_idx = 0

    for seg in segments:
        seg_tokens = _estimate_tokens(seg.text)

        if current_tokens + seg_tokens > max_tokens and current_texts:
            # Flush current chunk
            chunks.append(TranscriptChunk(
                text=" ".join(current_texts),
                start=current_start,
                end=seg.start,
                chunk_index=chunk_idx,
            ))
            chunk_idx += 1
            current_texts = [seg.text]
            current_start = seg.start
            current_tokens = seg_tokens
        else:
            current_texts.append(seg.text)
            current_tokens += seg_tokens

    # Flush last chunk
    if current_texts:
        chunks.append(TranscriptChunk(
            text=" ".join(current_texts),
            start=current_start,
            end=segments[-1].end if segments else 0.0,
            chunk_index=chunk_idx,
        ))

    return chunks


def chunk_from_text(
    text: str,
    max_tokens: int = MAX_CHUNK_TOKENS,
) -> list[TranscriptChunk]:
    """
    Chunk raw text using NLTK sentence tokenization.
    Fallback when Whisper segments are not available
    (e.g. user pastes raw transcript text).
    """
    sentences = sent_tokenize(text)
    chunks = []
    current_sents = []
    current_tokens = 0
    chunk_idx = 0

    for sent in sentences:
        sent_tokens = _estimate_tokens(sent)

        if current_tokens + sent_tokens > max_tokens and current_sents:
            chunks.append(TranscriptChunk(
                text=" ".join(current_sents),
                start=0.0,
                end=0.0,
                chunk_index=chunk_idx,
            ))
            chunk_idx += 1
            current_sents = [sent]
            current_tokens = sent_tokens
        else:
            current_sents.append(sent)
            current_tokens += sent_tokens

    if current_sents:
        chunks.append(TranscriptChunk(
            text=" ".join(current_sents),
            start=0.0,
            end=0.0,
            chunk_index=chunk_idx,
        ))

    return chunks


def chunk_transcript(
    segments: list[TranscriptSegment] | None = None,
    text: str | None = None,
    max_tokens: int = MAX_CHUNK_TOKENS,
) -> list[TranscriptChunk]:
    """
    Main entry point. Prefers segment-based chunking, falls back to text.
    """
    if segments:
        chunks = chunk_from_segments(segments, max_tokens)
    elif text:
        chunks = chunk_from_text(text, max_tokens)
    else:
        raise ValueError("Provide either segments or text.")

    print(f"[Chunker] {len(chunks)} chunks from transcript.")
    for i, c in enumerate(chunks):
        print(f"  Chunk {i}: ~{_estimate_tokens(c.text)} tokens | "
              f"{c.start:.1f}s – {c.end:.1f}s")
    return chunks
