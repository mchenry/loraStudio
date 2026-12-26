"""Turn a folder of documents into training passages. Reads PDF, Word (.docx), text and Markdown.

    python lora/documents.py scan --folder D:\\writing     list the files; choices go in documents.json
    python lora/documents.py build                        make train.jsonl and valid.jsonl from the chosen ones
"""
import argparse, collections, json, math, os, random, re, unicodedata, zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from common import P, ROOT, write_rows

TYPES = {".pdf", ".docx", ".txt", ".md", ".markdown"}
MAX_FILES, MAX_MB = 1000, 100
MIN_WORDS, MAX_WORDS = 90, 330              # of a passage
MIN_PASSAGES = 8
SKIP_DIRS = {"node_modules", "__pycache__", "venv", "site-packages"}

REFS = re.compile(r"^\s*(\d+\.?\s*)?(references|bibliography|references cited|works cited)\.?\s*$", re.I)
SKIP = re.compile(r"prior (nsf )?(research|support|work)|acknowledg", re.I)
SUPPORT = re.compile(r"^\W*(NSF|NARA|NIH)?.{0,40}(Co-)?PI:|this (research|work) (was|is|has been) (funded|supported)", re.I)
PRIVATE = re.compile(r"\S+@\S+\.\w+|\{[^}]*\}@|(?<!\d)\(?\d{3}\)?[-. ]\d{3}[-. ]\d{4}(?!\d)|(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")
MONEY = re.compile(r"[$€£]\s?\d")
STOP = set("""the a an and or but of to in on for with by from as at is are was were be been being it its this that
these those we our they their them he she his her i you your my me not no can could will would should may might must do
does did done has have had having which who whom what when where why how also such more most other some any each all both
than then there here so if into over under between through about within while during per via very only just many much
one two three new used using use e.g i.e etc well however towards upon like even still because every large different
number example see figure table section based et al work make made way get being without us those often""".split())
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


# ---- reading: each reader returns [(section heading, paragraph)] ----

def read_pdf(path):
    import pypdfium2
    pdf = pypdfium2.PdfDocument(str(path))
    try:
        pages = []
        for page in pdf:
            tp = page.get_textpage()
            pages.append(tp.get_text_bounded())
            tp.close()
            page.close()
    finally:
        pdf.close()
    # PDFium marks a hyphen at a line break with U+FFFE
    return printed_paragraphs(re.sub("[\ufffe\x02]\r?\n?", "-\n", "\n".join(pages)))


def read_docx(path):
    with zipfile.ZipFile(path) as z:
        if z.getinfo("word/document.xml").file_size > 200e6:
            raise ValueError("too large")
        body = ET.fromstring(z.read("word/document.xml"))
    heading, out = "", []
    for p in body.iter(W + "p"):
        text = "".join((n.text or "") if n.tag == W + "t" else " " for n in p.iter()
                       if n.tag in (W + "t", W + "tab", W + "br")).strip()
        style = p.find(f"{W}pPr/{W}pStyle")
        name = style.get(W + "val", "") if style is not None else ""
        if REFS.match(text):
            break
        if re.match(r"(heading|title)", name, re.I) or (len(text.split()) < 12 and is_heading(text)):
            heading = text or heading
        elif text:
            out.append((heading, text))
    return out


def read_plain(path):
    raw = path.read_bytes()
    for enc in ("utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig", "cp1252", "latin-1"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    text = text.replace("\r\n", "\n")
    if path.suffix.lower() != ".txt":
        text = re.sub(r"\A---\n.*?\n---\n", "", text, flags=re.S)                   # front matter
        text = re.sub(r"^(```|~~~).*?^\1\s*$", "", text, flags=re.S | re.M)          # code
        text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
        text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
        text = re.sub(r"(\*\*|__|`)(.+?)\1", r"\2", text)
        text = re.sub(r"^(#+ .*)$", r"\n\1\n", text, flags=re.M)
        text = re.sub(r"^\s*([-*+]|\d+\.) ", "\n", text, flags=re.M)
    heading, out = "", []
    for block in re.split(r"\n\s*\n", text):
        block = " ".join(block.split())
        if REFS.match(block.lstrip("# ")):
            break
        if block.startswith("#") or (len(block.split()) < 12 and is_heading(block)):
            heading = block.lstrip("# ")
        elif block:
            out.append((heading, block))
    return out


def read_document(path):
    kind = path.suffix.lower()
    return read_pdf(path) if kind == ".pdf" else read_docx(path) if kind == ".docx" else read_plain(path)


def is_heading(line):
    words = line.split()
    if not 1 <= len(words) <= 11 or len(line) > 80 or re.search(r"[.,;:]$", line):
        return False
    if re.match(r"(figure|fig\.|table)\b", line, re.I) or not re.match(r"(\d+(\.\d+)*\.?\s+)?[A-Z]", line):
        return False
    big = [w for w in words if len(w) > 3 and w[0].isalpha()]
    return bool(big) and sum(w[0].isupper() for w in big) / len(big) >= 0.6


def printed_paragraphs(text):
    """Undo the line breaks, page numbers and running heads of a printed page."""
    lines = [re.sub(r"\s+", " ", l).strip() for l in text.replace("\u00ad", "").splitlines()]
    plain = lambda l: re.sub(r"\d+", "#", l)                         # running heads differ by page number
    repeats = collections.Counter(plain(l) for l in lines if l)
    lengths = sorted(len(l) for l in lines if len(l) > 30)
    width = lengths[int(len(lengths) * 0.6)] if lengths else 80
    heading, buf, out = "", "", []

    def flush():
        nonlocal buf
        if buf:
            out.append((heading, buf.strip()))
        buf = ""

    for i, l in enumerate(lines):
        if REFS.match(l) and i > len(lines) * 0.4:
            break
        if not l or re.fullmatch(r"[\d\W_]+", l) or (repeats[plain(l)] > 2 and len(l) < 90):
            continue
        if re.match(r"\d*\s*https?://|page \d+( of \d+)?$", l, re.I):
            continue
        ended = not buf or re.search(r"[.!?:][\"”’)\]]*$", buf)
        if ended and (is_heading(l) or re.fullmatch(r"\d+(\.\d+)+\.?\s+\S+", l)):
            flush()
            heading = re.sub(r"^\d+(\.\d+)*\.?\s+", "", l)
            continue
        if l[0] in "•●○▪◦":
            flush()
            l = l[1:].strip()
        if re.search(r"[a-z]-$", buf) and l[:1].islower():
            buf = buf[:-1] + l
        else:
            buf += " " + l
        if re.search(r"[.!?][\"”’)\]]*$", l) and len(l) < width * 0.85:
            flush()
    flush()
    return out


# ---- cleaning and cutting ----

def tidy(p):
    for lig in "ﬀﬁﬂﬃﬄ":
        p = p.replace(lig, unicodedata.normalize("NFKC", lig))
    p = re.sub(r"\s*\[\s*\d+(\s*[,–-]\s*\d+)*\s*\]", "", p)          # citations
    p = re.sub(r"(\s\d{1,3})*\s*\[[\s,]*\]", "", p)                  # citations the PDF pulled apart
    p = re.sub(r"\s+([.,;:!?])", r"\1", p)
    p = re.sub(r"\.\s*”", ".”", p)
    return re.sub(r"\s+", " ", p).strip()


def readable(p):
    words = p.split()
    if len(words) < 12 or not re.match(r"[A-Z“‘'\"(]", p) or not re.search(r"[.!?][\"”’')\]]*$", p):
        return False
    if re.match(r"(figure|fig\.|table)\s*\d", p, re.I):
        return False
    plain = sum(bool(re.fullmatch(r"[(“\"‘']*[^\W\d_][^\W\d_’'/-]*[)”\"’'.,;:!?]*", w)) or
                bool(re.fullmatch(r"[(“\"‘']*[^\W\d_][^\W\d_]*([’'/-][^\W\d_]+)+[)”\"’'.,;:!?]*", w))
                for w in words) / len(words)
    single = sum(len(w) == 1 and w not in "aAI" for w in words) / len(words)
    stop = sum(w.lower().strip(".,;:") in STOP for w in words) / len(words)
    return plain > 0.85 and single < 0.03 and stop > 0.25


def split_long(p):
    if len(p.split()) <= MAX_WORDS:
        return [p]
    parts, cur = [], ""
    for s in re.split(r"(?<=[.!?])\s+(?=[A-Z“\"])", p):
        if cur and len((cur + " " + s).split()) > MAX_WORDS * 0.7:
            parts.append(cur)
            cur = s
        else:
            cur = (cur + " " + s).strip()
    return [x for x in parts + [cur] if len(x.split()) <= MAX_WORDS * 1.3]


def chunks(paras):
    """Group neighbouring paragraphs of one section into passages."""
    out, cur, head = [], [], None
    size = lambda ps: sum(len(p.split()) for p in ps)

    def flush():
        nonlocal cur
        if size(cur) >= MIN_WORDS:
            out.append((head, "\n\n".join(cur)))
        cur = []

    for h, p in paras:
        for part in split_long(p):
            if h != head and size(cur) >= MIN_WORDS or size(cur + [part]) > MAX_WORDS:
                flush()
            if not cur:
                head = h
            cur.append(part)
    flush()
    return out


def passages(paras, skip_money):
    good = []
    for h, x in paras:
        x = tidy(x)
        if readable(x) and not PRIVATE.search(x) and not (skip_money and MONEY.search(x)) \
                and not SKIP.search(h) and not SUPPORT.search(x):
            good.append((h, x))
    return chunks(good)


# ---- scan ----

def load():
    return json.loads(P.docs.read_text(encoding="utf-8")) if P.docs.exists() else {"folder": "", "skip_money": False, "files": []}


def save(d):
    P.docs.parent.mkdir(parents=True, exist_ok=True)
    tmp = P.docs.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, P.docs)


def folder_path(folder):
    f = Path(folder).expanduser()
    return f if f.is_absolute() else ROOT / f


def find_files(root):
    found, skipped = [], collections.Counter()
    for d, dirs, names in os.walk(root):
        dirs[:] = sorted(x for x in dirs if not x.startswith(".") and x not in SKIP_DIRS)
        for n in sorted(names):
            p = Path(d) / n
            if n.startswith((".", "~$")):
                continue
            if p.suffix.lower() not in TYPES:
                skipped[p.suffix.lower() or "(no type)"] += 1
                continue
            found.append(p)
            if len(found) > MAX_FILES:
                raise SystemExit(f"That folder has more than {MAX_FILES} documents. Choose a smaller folder: "
                                 "ideally only things written by the person you're training on.")
    return found, skipped


def scan(folder):
    old = load()
    root = folder_path(folder)
    if not root.is_dir():
        raise SystemExit(f"There's no folder at {root}")
    found, skipped = find_files(root)
    if not found:
        raise SystemExit(f"No PDF, Word (.docx), text or Markdown files in {root}")
    same = old["folder"] == folder
    known = {f["file"]: f for f in old["files"]} if same else {}
    files, seen = [], {}
    for i, p in enumerate(found, 1):
        name = p.relative_to(root).as_posix()
        print(f"{i}/{len(found)}  {name}", flush=True)
        words = usable = 0
        try:
            if p.stat().st_size > MAX_MB * 1e6:
                raise ValueError(f"over {MAX_MB} MB")
            paras = read_document(p)
            text = " ".join(x for _, x in paras)
            words = len(text.split())
            usable = sum(len(c.split()) for _, c in passages(paras, old["skip_money"]))
            private = len(PRIVATE.findall(text))
            key = re.sub(r"\W+", "", text.lower())
            if words < 40:
                note, use = "Almost no text: a scan, perhaps", False
            elif key in seen:
                note, use = f"Same text as {seen[key]}", False
            elif usable < MIN_WORDS:
                note, use = "Too short, garbled or not English prose", False
            else:
                use = True
                note = f"{private} emails or phone numbers: check it" if private else ""
                if usable < words * 0.25:
                    note = "; ".join(x for x in (note, "most of it isn't usable prose") if x)
            seen.setdefault(key, name)
        except Exception as e:                      # one bad file shouldn't stop the scan
            note, use = f"Can't be read: {str(e)[:80] or type(e).__name__}", False
        title = re.sub(r"[_\s]+", " ", p.stem).strip()
        row = {"use": use, "solo": True, "file": name, "title": title, "type": "document"}
        keep = known.get(name, {})
        row |= {k: keep[k] for k in row if k in keep}
        files.append(row | {"words": words, "usable": usable, "note": note})
    save({"folder": folder, "skip_money": old["skip_money"], "files": files})
    if skipped:
        print("Not read:", ", ".join(f"{n} {t}" for t, n in skipped.most_common(8)))
    print(f"{len(files)} documents, {sum(f['use'] for f in files)} chosen. Check the list before building.")


# ---- build ----

def terms(text):
    return [w for w in re.findall(r"[^\W\d_][^\W\d_-]{3,}", text.lower()) if w not in STOP]


def unseen(text, seen):
    """False if most of the passage is already in another one, as in two drafts of a document."""
    w = re.findall(r"\w+", text.lower())
    grams = {hash(tuple(w[i:i + 8])) for i in range(len(w) - 7)}
    fresh = not grams or len(grams & seen) / len(grams) < 0.4
    if fresh:
        seen |= grams
    return fresh


def build():
    rng = random.Random(7)
    d = load()
    chosen = [f for f in d["files"] if f["use"]]
    if not chosen:
        raise SystemExit("No documents are chosen. Scan a folder and tick some first.")
    root, docs, seen, copies = folder_path(d["folder"]), [], set(), 0
    for f in sorted(chosen, key=lambda f: not f["solo"]):          # of two versions, keep the solo one
        try:
            cs = passages(read_document(root / f["file"]), d["skip_money"])
        except Exception as e:
            raise SystemExit(f"Can't read {f['file']}: {e}\nScan the folder again, or untick that file.")
        kept = [c for c in cs if unseen(c[1], seen)]
        copies += len(cs) - len(kept)
        docs.append((f, kept))
        print(f"{'solo  ' if f['solo'] else 'shared'} {len(kept):4} passages  {f['file']}", flush=True)
    total = sum(len(cs) for _, cs in docs)
    if total < MIN_PASSAGES:
        raise SystemExit(f"Only {total} usable passages; at least {MIN_PASSAGES} are needed, and 50 or more is better.")
    df = collections.Counter(w for _, cs in docs for _, c in cs for w in set(terms(c)))

    # Hold out about every 7th solo passage and every 15th shared one, across documents.
    held, n = set(), collections.Counter()
    for di, (f, cs) in enumerate(docs):
        for i in range(len(cs)):
            step = 7 if f["solo"] else 15
            if n[f["solo"]] % step == step // 2:
                held.add((di, i))
            n[f["solo"]] += 1
    train, valid = [], []
    for di, (f, cs) in enumerate(docs):
        who = "solo" if f["solo"] else "shared"
        kind = re.sub(r"^(an?|the) ", "", f["type"].strip()) or "document"
        kind = ("an " if kind[0].lower() in "aeiou" else "a ") + kind
        for i, (h, c) in enumerate(cs):
            tf = collections.Counter(terms(c))
            keys = sorted(tf, key=lambda w: -tf[w] * math.log((total + 1) / df[w]))[:6]
            where = f'{kind} titled "{f["title"]}"' + (f', in the section "{h}"' if h else "")
            asks = [("draft", f"Write a passage for {where}. Touch on: {', '.join(keys)}.")]
            if f["solo"] and (di, i) not in held:                  # solo passages are seen up to 3 times
                asks.append(("style", f"In your own voice, write a few paragraphs about {', '.join(keys[:3])}."))
                if i and (di, i - 1) not in held:                  # held-out text never appears, even as context
                    asks.append(("style", f"Continue this passage from {kind}:\n\n{cs[i - 1][1]}"))
            for k, a in asks:
                (valid if (di, i) in held else train).append(
                    {"source": f["title"], "authorship": who, "kind": k, "user": a, "answer": c})
    rng.shuffle(train)
    write_rows(P.data / "train.jsonl", train)
    write_rows(P.data / "valid.jsonl", valid)
    if copies:
        print(f"Left out {copies} passages that repeat another document.")
    words = collections.Counter()
    for f, cs in docs:
        words["solo" if f["solo"] else "shared"] += sum(len(c.split()) for _, c in cs)
    print(f"{total} passages: {words['solo']} words by the author alone, {words['shared']} co-authored. "
          f"{len(valid)} held out for testing.\nNext: write questions, on the Questions tab.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["scan", "build"])
    ap.add_argument("--folder")
    a = ap.parse_args()
    if a.step == "scan":
        scan(a.folder or load()["folder"] or ap.error("give --folder"))
    else:
        build()
