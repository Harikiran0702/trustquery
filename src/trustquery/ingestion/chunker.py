from __future__ import annotations

from typing import Any
import re
from pathlib import Path


def chunk_documents(
    documents: list[dict[str, Any]],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[dict[str, Any]]:
    """
    Split document text into overlapping character-based chunks
    while preserving document metadata.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")

    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative")

    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    chunks: list[dict[str, Any]] = []

    for document in documents:
        text = document.get("text", "")

        if not text.strip():
            continue

        metadata = {}

        nested_metadata = document.get("metadata", {})
        if isinstance(nested_metadata, dict):
            metadata.update(nested_metadata)

        for key, value in document.items():
            if key not in {"text", "metadata"}:
                metadata[key] = value

        start = 0
        chunk_index = 0

        while start < len(text):
            end = min(start + chunk_size, len(text))
            chunk_text = text[start:end]

            chunks.append(
                {
                    "text": chunk_text,
                    "metadata": {
                        **metadata,
                        "chunk_index": chunk_index,
                    },
                }
            )

            if end == len(text):
                break

            start = end - chunk_overlap
            chunk_index += 1

    return chunks


def section_documents(documents: list[dict[str, Any]], *, contextual: bool = False, subheadings: bool = False) -> list[dict[str, Any]]:
    """Split on numbered policy headings, retaining exact physical-page spans."""
    chunks = []
    previous_heading = {}
    for document in documents:
        text = document["text"]
        metadata = {**document.get("metadata", {}),
                    **{k: v for k, v in document.items() if k not in {"text", "metadata"}}}
        source = metadata["source"]
        # A numbered top-level heading begins a new policy section. A
        # continuation page remains independently citable.
        headings = list(re.finditer(r"(?m)^([1-9]\d*)\. ([^\n]+)$", text))
        spans = []
        if headings:
            prefix = text[:headings[0].start()]
            # Keep non-header preambles/continuations rather than silently
            # losing text before the first numbered heading.
            if prefix.strip() and not prefix.startswith("SYNTHETIC / DEMO |"):
                spans.append((prefix, previous_heading.get(source, "")))
            for i, heading in enumerate(headings):
                end = headings[i + 1].start() if i + 1 < len(headings) else len(text)
                spans.append((text[heading.start():end], heading[2]))
            previous_heading[source] = headings[-1][2]
        else:
            spans.append((text, previous_heading.get(source, "")))
        title = next((line.strip() for line in text.splitlines()[:8]
                      if line.startswith(" ") and line.strip()),
                     Path(source).stem.replace("_", " ").title())
        if subheadings:
            groups = []
            for body, heading in spans:
                # Identify standalone subheadings in the extracted layout.
                # Wrapped paragraph lines cannot start a new group.
                lines = body.splitlines(keepends=True)
                starts = [0]
                for i in range(1, len(lines) - 1):
                    line = lines[i].strip()
                    prev = lines[i - 1].strip()
                    following = lines[i+1].strip()
                    if (re.match(r"^[A-Z]", line) and len(line) <= 100
                            and not re.search(r"[.!?:;]$", line)
                            and re.match(r"^[A-Z]", following)
                            and (re.search(r"[.!?]$", prev) or re.match(r"^[1-9]\d*\. ", prev))):
                        starts.append(i)
                # The numbered heading itself is context rather than a
                # standalone searchable fragment.
                for i, start in enumerate(starts):
                    end = starts[i + 1] if i + 1 < len(starts) else len(lines)
                    if end == 1 and heading:
                        continue
                    section = lines[start].strip() if start else ""
                    groups.append(("".join(lines[start:end]), " | ".join(filter(None, (heading, section)))))
            spans = groups
        for index, (body, heading) in enumerate(spans):
            if not body.strip():
                continue
            chunk = {"text": body, "title": heading or title, "metadata": {**metadata, "chunk_index": index}}
            if contextual:
                chunk["search_text"] = "\n".join(filter(None, (title, heading, body)))
            chunks.append(chunk)
    return chunks
