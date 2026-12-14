"""
ingest.py — index local documents into the long-term vector store.

The agent's `vector_search` tool queries the same ChromaDB collection
(cfg.CHROMA_COLLECTION), so anything ingested here becomes retrievable
during analysis.

Usage:
    python ingest.py <file-or-folder> [--dry-run]
    python ingest.py --list
    python ingest.py --clear
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from utils.logger import get_logger

log = get_logger(__name__)

SUPPORTED_EXTENSIONS = {".txt", ".md", ".csv", ".pdf"}
INGEST_SESSION_ID = "ingest"


def discover_files(path: Path) -> list[Path]:
    """Return the supported files at `path` (a file, or a folder searched recursively)."""
    path = Path(path).expanduser()
    if not path.exists():
        return []
    if path.is_file():
        return [path] if path.suffix.lower() in SUPPORTED_EXTENSIONS else []
    return sorted(
        p for p in path.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def extract_text(path: Path) -> str:
    """Extract plain text from a supported file."""
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        import pdfplumber

        with pdfplumber.open(path) as pdf:
            return "\n\n".join(page.extract_text() or "" for page in pdf.pages)
    return path.read_text(encoding="utf-8", errors="replace")


def ingest(path: Path, dry_run: bool = False) -> tuple[int, int]:
    """Index every supported file under `path`. Returns (files, chunks)."""
    files = discover_files(path)
    if not files:
        log.warning(f"No supported files found at {path} ({', '.join(sorted(SUPPORTED_EXTENSIONS))})")
        return 0, 0

    memory = None
    if not dry_run:
        from memory.long_term import LongTermMemory

        memory = LongTermMemory()

    total_chunks = 0
    for f in files:
        try:
            text = extract_text(f)
        except Exception as exc:  # one bad file should not stop the batch
            log.error(f"Skipping {f}: {exc}")
            continue
        if not text.strip():
            log.warning(f"Skipping {f}: no extractable text")
            continue
        if dry_run:
            log.info(f"[dry-run] {f} ({len(text):,} chars)")
            continue
        n = memory.store(
            text,
            session_id=INGEST_SESSION_ID,
            role="document",
            metadata={"source": str(f.resolve())},
        )
        total_chunks += n
        log.info(f"Indexed {f} → {n} chunks")
    return len(files), total_chunks


def _list_sources() -> None:
    from memory.long_term import LongTermMemory

    memory = LongTermMemory()
    memory._init()
    data = memory._collection.get(where={"session_id": INGEST_SESSION_ID}, include=["metadatas"])
    sources: dict[str, int] = {}
    for meta in data.get("metadatas") or []:
        src = (meta or {}).get("source", "<unknown>")
        sources[src] = sources.get(src, 0) + 1
    if not sources:
        print("No ingested documents.")
        return
    for src, n in sorted(sources.items()):
        print(f"{n:5d} chunks  {src}")
    print(f"Total: {len(sources)} documents, {memory.count()} chunks in collection")


def _clear() -> None:
    from memory.long_term import LongTermMemory

    memory = LongTermMemory()
    memory._init()
    memory._collection.delete(where={"session_id": INGEST_SESSION_ID})
    print("Removed all ingested documents (conversation memory is kept).")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Index local documents for RAG.")
    parser.add_argument("path", nargs="?", type=Path, help="File or folder to index")
    parser.add_argument("--dry-run", action="store_true", help="Show what would be indexed")
    parser.add_argument("--list", action="store_true", help="List ingested documents")
    parser.add_argument("--clear", action="store_true", help="Remove all ingested documents")
    args = parser.parse_args(argv)

    if args.list:
        _list_sources()
        return 0
    if args.clear:
        _clear()
        return 0
    if args.path is None:
        parser.error("a path is required unless --list or --clear is given")

    files, chunks = ingest(args.path, dry_run=args.dry_run)
    print(f"{files} files processed, {chunks} chunks indexed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
