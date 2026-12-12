"""Read PDF / DOCX / TXT into paragraph blocks, chunk them, sanity-check translations, build a DOCX."""
import io
import re
import unicodedata
import zipfile
from collections import Counter

MAX_CHUNK = 1500  # characters per LLM call


def text_blocks(t):
    out = []
    for p in re.split(r"\n\s*\n", t):
        p = " ".join(p.split())
        m = re.match(r"(#{1,3})\s+(.+)", p)
        if m:
            out.append({"kind": "heading", "level": len(m.group(1)), "text": m.group(2)})
        elif p:
            out.append({"kind": "p", "level": 0, "text": p})
    return out


def _pdf(data):
    import fitz  # PyMuPDF

    raw = []
    for page in fitz.open(stream=data, filetype="pdf"):
        for b in page.get_text("dict", sort=True)["blocks"]:
            if b.get("type") != 0:
                continue
            lines = [" ".join(s["text"] for s in l["spans"]).strip() for l in b["lines"]]
            text = " ".join(x for x in lines if x).strip()
            size = max((s["size"] for l in b["lines"] for s in l["spans"]), default=0)
            if text and not text.isdigit():  # drop bare page numbers
                raw.append((text, size))
    if not raw:
        return []
    sizes = sorted(s for t, s in raw for _ in range(min(len(t), 200)))
    body = sizes[len(sizes) // 2]  # character-weighted median = body text size
    return [
        {"kind": "heading", "level": 2, "text": t} if s >= body * 1.2 and len(t) < 150
        else {"kind": "p", "level": 0, "text": t}
        for t, s in raw
    ]


def _docx(data):
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        if sum(i.file_size for i in z.infolist()) > 60_000_000:
            raise ValueError("This DOCX is too large once unpacked.")
    import docx

    d, out = docx.Document(io.BytesIO(data)), []
    for p in d.paragraphs:
        t, st = p.text.strip(), (p.style.name or "")
        if not t:
            continue
        if st.startswith("Heading") or st == "Title":
            out.append({"kind": "heading", "level": int(st[-1]) if st[-1].isdigit() else 1, "text": t})
        elif "List" in st:
            out.append({"kind": "li", "level": 0, "text": t})
        else:
            out.append({"kind": "p", "level": 0, "text": t})
    return out, (["Tables in the document were skipped (only paragraphs are translated)."] if d.tables else [])


def extract_blocks(name, data):
    ext, notes = name.lower().rsplit(".", 1)[-1], []
    if ext == "pdf":
        blocks = _pdf(data)
    elif ext == "docx":
        blocks, notes = _docx(data)
    elif ext in ("txt", "md"):
        blocks = text_blocks(data.decode("utf-8", "ignore"))
    elif ext == "doc":
        raise ValueError("Old .doc files are not supported. Open it in Word, Save As .docx, and upload that.")
    else:
        raise ValueError("Please upload a PDF, DOCX or TXT file.")
    if not blocks:
        raise ValueError("No text found. Scanned PDFs need OCR first.")
    return blocks, notes


def split_long(blocks, limit=MAX_CHUNK):
    """Split over-long paragraphs at sentence ends; pieces after the first get cont=True."""
    out = []
    for b in blocks:
        if len(b["text"]) <= limit:
            out.append(b)
            continue
        cur, first = "", True
        for s in re.split(r"(?<=[.!?\u0964\u0965])\s+", b["text"]):
            if cur and len(cur) + len(s) > limit:
                out.append({**b, "text": cur, "cont": not first})
                cur, first = "", False
            cur = f"{cur} {s}".strip()
        if cur:
            out.append({**b, "text": cur, "cont": not first})
    return out


def make_chunks(blocks, limit=MAX_CHUNK):
    chunks, cur, n = [], [], 0
    for i, b in enumerate(blocks):
        if cur and n + len(b["text"]) > limit:
            chunks.append(cur)
            cur, n = [], 0
        cur.append(i)
        n += len(b["text"])
    return chunks + ([cur] if cur else [])


def assemble(blocks, translated):
    out = []
    for i, b in enumerate(blocks):
        t = translated.get(i) or b["text"]
        if b.get("cont") and out:
            out[-1]["text"] += " " + t
        else:
            out.append({"kind": b["kind"], "level": b["level"], "text": t})
    return out


def _nums(s):
    s = "".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in s)  # native digits -> 0-9
    return Counter(re.findall(r"\d+(?:\.\d+)?", re.sub(r"(?<=\d),(?=\d)", "", s)))


def problems(src, tgt):
    """Cheap checks that catch dropped text, changed numbers, or untranslated output."""
    if not tgt.strip():
        return "empty translation"
    if _nums(src) != _nums(tgt):
        return "numbers differ from the original"
    if len(src) > 80 and len(tgt) < 0.25 * len(src):
        return "looks shortened"
    if len(src) > 80 and tgt.strip() == src.strip():
        return "left untranslated"
    return ""


def build_docx(blocks):
    import docx

    d = docx.Document()
    for b in blocks:
        if b["kind"] == "heading":
            d.add_heading(b["text"], level=max(1, min(b["level"] or 1, 3)))
        elif b["kind"] == "li":
            d.add_paragraph(b["text"], style="List Bullet")
        else:
            d.add_paragraph(b["text"])
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()