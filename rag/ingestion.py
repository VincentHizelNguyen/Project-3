from pathlib import Path
import hashlib
import re

def _meta(path, root, kind):
    rel = path.relative_to(root).as_posix()
    return {"source": rel, "name": path.stem, "file_type": kind,
            "category": path.parent.relative_to(root).as_posix() if path.parent != root else "general",
            "document_id": hashlib.sha1(rel.encode()).hexdigest()}

def load_documents(root: Path):
    if not root.exists():
        raise FileNotFoundError(f"Knowledge base not found: {root}")
    docs = []
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        ext = path.suffix.lower()
        try:
            if ext == ".md":
                text = path.read_text(encoding="utf-8", errors="ignore")
            elif ext == ".pdf":
                from pypdf import PdfReader
                text = "\n\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)
            elif ext == ".docx":
                from docx import Document
                doc = Document(str(path))
                lines = [p.text for p in doc.paragraphs if p.text.strip()]
                for table in doc.tables:
                    lines.extend(" | ".join(c.text.strip() for c in row.cells) for row in table.rows)
                text = "\n".join(lines)
            else:
                continue
            text = re.sub(r"\n{3,}", "\n\n", text).strip()
            if text:
                docs.append({**_meta(path, root, ext[1:]), "text": text})
        except Exception as exc:
            print(f"[ingestion] Skipped {path}: {exc}")
    if not docs:
        raise RuntimeError(f"No supported documents found under {root}")
    return docs
