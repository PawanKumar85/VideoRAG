"""Ingest a transcript, document, URL, or media file into a Library."""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path

from vidsearch.scraper import (
    DOCUMENT_SUFFIXES,
    parse_pdf_document,
    parse_text_document,
    scrape_website,
)
from vidsearch.store import AddResult, Library, make_video_id
from vidsearch.transcribe import (
    MEDIA_SUFFIXES,
    TRANSCRIPT_SUFFIXES,
    load_transcript,
    transcribe_media,
)
from vidsearch.youtube import extract_youtube_id, fetch_youtube_segments

ALL_SUPPORTED_SUFFIXES = TRANSCRIPT_SUFFIXES | MEDIA_SUFFIXES | DOCUMENT_SUFFIXES

IngestHandler = Callable[..., AddResult]


def _add_with_media(
    library: Library,
    src: Path,
    title: str,
    suffix: str,
    segments: list,
    source: str,
) -> AddResult:
    video_id = make_video_id(title)
    rel = f"media/{video_id}{suffix}"
    dest = library.data_dir / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dest)
    try:
        return library.add_transcript(title, segments, source=source, media_file=rel)
    except Exception:
        dest.unlink(missing_ok=True)
        raise


def _ingest_transcript(
    library: Library,
    p: Path,
    title: str | None,
    **_kwargs,
) -> AddResult:
    file_title, segments = load_transcript(p)
    return library.add_transcript(title or file_title or p.stem, segments, source=p.name)


def _ingest_document(
    library: Library,
    p: Path,
    title: str | None,
    **_kwargs,
) -> AddResult:
    parser = parse_pdf_document if p.suffix.lower() == ".pdf" else parse_text_document
    doc_title, segments = parser(p)
    final_title = title or doc_title or p.stem
    return _add_with_media(library, p, final_title, p.suffix.lower(), segments, p.name)


def _ingest_media(
    library: Library,
    p: Path,
    title: str | None,
    *,
    whisper_model: str | None = None,
    progress_callback: Callable[[float, float], None] | None = None,
) -> AddResult:
    model_to_use = whisper_model or library.config.whisper_model
    segments = transcribe_media(p, model_to_use, progress_callback=progress_callback)
    final_title = title or p.stem
    return _add_with_media(library, p, final_title, p.suffix.lower(), segments, p.name)


_SUFFIX_HANDLERS: dict[str, IngestHandler] = {
    **{s: _ingest_transcript for s in TRANSCRIPT_SUFFIXES},
    **{s: _ingest_document for s in DOCUMENT_SUFFIXES},
    **{s: _ingest_media for s in MEDIA_SUFFIXES},
}


def register_ingestor(suffix: str, handler: IngestHandler) -> None:
    """Register an ingestion handler for a file suffix (Open/Closed extension point)."""
    _SUFFIX_HANDLERS[suffix.lower()] = handler


def ingest_file(
    library: Library,
    path: str | Path,
    title: str | None = None,
    whisper_model: str | None = None,
    progress_callback: Callable[[float, float], None] | None = None,
) -> AddResult:
    """Add a transcript, document (.pdf/.txt/.md), or transcribe audio/video file."""
    p = Path(path)
    suffix = p.suffix.lower()
    handler = _SUFFIX_HANDLERS.get(suffix)
    if handler is None:
        raise ValueError(
            f"Unsupported file type '{suffix}'. Use one of "
            f"{sorted(_SUFFIX_HANDLERS)}."
        )
    return handler(
        library,
        p,
        title,
        whisper_model=whisper_model,
        progress_callback=progress_callback,
    )


def ingest_url(
    library: Library,
    url: str,
    title: str | None = None,
) -> AddResult:
    """Ingest a YouTube video transcript or scrape an online webpage."""
    yt_id = extract_youtube_id(url)
    if yt_id:
        yt_title, segments = fetch_youtube_segments(url, yt_id)
        return library.add_transcript(title or yt_title, segments, source=url)

    scraped_title, segments = scrape_website(url)
    final_title = title or scraped_title or url
    return library.add_transcript(final_title, segments, source=url)
