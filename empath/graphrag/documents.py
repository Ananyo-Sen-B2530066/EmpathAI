"""Local allowlist ingestion. Original documents remain untouched."""
import csv
import io
import json
import re
from pathlib import Path


def clean(text):
    if not isinstance(text,str) or "\x00" in text or "\ufffd" in text:
        raise ValueError("Malformed or non-text document")
    return text.replace("\r\n","\n").replace("\r","\n").strip()


def extract(path):
    ext = path.suffix.lower()
    if ext in (".md",".txt"):
        return clean(path.read_text(encoding="utf-8-sig"))
    if ext == ".pdf":
        from pypdf import PdfReader
        return "\n\n".join(p.extract_text() or "" for p in PdfReader(path).pages)
    if ext == ".docx":
        from docx import Document
        from docx.table import Table
        parts=[]
        for block in Document(path).iter_inner_content():
            if isinstance(block,Table):
                parts.extend(" | ".join(c.text for c in row.cells) for row in block.rows)
            else:
                parts.append(("## " if block.style.name.startswith("Heading") else "")+block.text)
        return "\n\n".join(parts)
    if ext in (".html",".htm"):
        from bs4 import BeautifulSoup
        soup=BeautifulSoup(path.read_text(),"html.parser")
        for node in soup.select("script,style,nav"):
            node.decompose()
        for heading in soup.select("h1,h2,h3,h4,h5,h6"):
            heading.replace_with("\n## "+heading.get_text(" ",strip=True)+"\n")
        return soup.get_text("\n",strip=True)
    if ext in (".csv",".json"):
        raw=path.read_text(encoding="utf-8-sig")
        records=list(csv.DictReader(io.StringIO(raw))) if ext==".csv" else json.loads(raw)
        if not isinstance(records,list):
            records=[records]
        return "\n\n".join("\n".join(f"{k}: {v}" for k,v in r.items()) if isinstance(r,dict)
                           else str(r) for r in records)
    raise ValueError(f"Unsupported approved file: {path}")


def ingest_documents(directory="knowledge"):
    root=Path(directory)
    approved=root/"approved"
    catalog_path=approved/"catalog.json"
    catalog=json.loads(catalog_path.read_text()) if catalog_path.exists() else {}
    docs=[]
    for entry in catalog.get("documents",[]):
        meta={**catalog.get("defaults",{}),**entry}
        if meta.get("access_permissions")!="customer":
            continue
        path=(approved/meta["path"]).resolve()
        if not path.is_relative_to(approved.resolve()):
            raise ValueError("Approved file outside source directory")
        for key in ("document_id","licence","source","title","version","category","language"):
            if not meta.get(key):
                raise ValueError(f"Missing {key} for {path}")
        content=clean(extract(path))
        if not content:
            raise ValueError(f"No extractable text in {path}; review/OCR required.")
        docs.append(dict(**meta,location=meta["path"],content=content))
    # Preserve the existing FAQ schema and stable step IDs.
    for path in sorted(root.glob("*.json")):
        for article in json.loads(path.read_text()):
            docs.append(dict(document_id=article["id"],title=article["title"],category="FAQ",
                             version="1",language="en",effective_date=None,source="Local service desk",
                             access_permissions="customer",licence="Local demo FAQ",location=path.name,
                             content="\n\n".join(article["steps"]),article=article))
    if len({d["document_id"] for d in docs})!=len(docs):
        raise ValueError("Duplicate document ID")
    return docs


def process_documents(documents, target_words=140, overlap=0):
    """Headings are hard boundaries. Keep paragraphs/lists atomic; do not split exceptions."""
    chunks=[]
    for doc in documents:
        article=doc.get("article")
        if article:
            sections=[(doc["title"],clean(s)) for s in article["steps"]]
        else:
            sections=[]
            heading=doc["title"]
            for part in re.split(r"(?m)^(#{1,6} [^\n]+)$",doc["content"]):
                if part.startswith("#"):
                    heading=part.lstrip("# ").strip()
                    continue
                group=[]
                for para in re.split(r"\n\s*\n",part.strip()):
                    if not para.strip():
                        continue
                    dependent=re.match(r"(?:except|unless|however|provided|only if|otherwise|if\b|but\b|\d+[.)]|[-*] )",para,re.I)
                    if group and not dependent and len((" ".join(group)+" "+para).split())>target_words:
                        sections.append((heading,"\n\n".join(group)))
                        group=group[-1:] if overlap else []
                    group.append(para.strip())
                if group:
                    sections.append((heading,"\n\n".join(group)))
        seen=set()
        for i,(section,passage) in enumerate(sections):
            if not passage or (section,passage) in seen:
                continue
            seen.add((section,passage))
            ref=(f"{doc['location']}#{doc['document_id']}/{i+1}" if article else f"{doc['document_id']}#{i+1}")
            meta={k:v for k,v in doc.items() if k not in ("content","article")}
            chunks.append(dict(chunk_id=ref,ref=ref,document_id=doc["document_id"],section=section,index=i,
                               issue=doc["document_id"],title=doc["title"],passage=passage,metadata=meta,
                               queries=article["queries"] if article else []))
    return chunks
