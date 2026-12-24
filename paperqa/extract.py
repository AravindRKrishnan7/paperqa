"""File -> list of pages of text. Poppler for PDFs, Tesseract for images and scanned pages."""
import csv
import io
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from . import PipelineError

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".heic", ".heif"}
TEXT_EXT = {".txt", ".md"}
SUPPORTED = IMAGE_EXT | TEXT_EXT | {".pdf", ".docx"}
MIN_CHARS = 40       # a PDF page with fewer letters than this is treated as a scan
LOW_CONFIDENCE = 70  # mean Tesseract word confidence below this gets a warning


@dataclass
class Page:
    number: int
    text: str
    method: str                      # "text" or "ocr"
    confidence: float | None = None  # 0-100, OCR only


def _run(cmd, timeout=180):
    if not shutil.which(cmd[0]):
        raise PipelineError(f"'{cmd[0]}' is not installed. On a Mac: brew install tesseract poppler")
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise PipelineError(f"{cmd[0]} took longer than {timeout}s and was stopped")
    if r.returncode:
        err = r.stderr.decode("utf-8", "replace").strip().splitlines()
        raise PipelineError(f"{cmd[0]} failed: {err[-1] if err else 'unknown error'}")
    return r.stdout.decode("utf-8", "replace")


def installed_languages():
    return set(_run(["tesseract", "--list-langs"]).split("\n")[1:]) - {""}


def check_language(lang):
    missing = [x for x in lang.split("+") if x not in installed_languages()]
    if missing:
        raise PipelineError(f"Tesseract language data missing: {', '.join(missing)}. "
                            "On a Mac: brew install tesseract-lang")


# ---------- image clean-up ----------

def _load(path):
    if path.suffix.lower() in {".heic", ".heif"}:
        try:
            import pillow_heif
            pillow_heif.register_heif_opener()
        except ImportError:
            raise PipelineError("iPhone HEIC photos need: pip install pillow-heif")
    try:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im)
            if im.mode in ("RGBA", "LA", "P"):   # transparent areas must become white, not black
                im = im.convert("RGBA")
                im = Image.alpha_composite(Image.new("RGBA", im.size, "white"), im)
            return np.array(im.convert("L"))
    except (OSError, Image.DecompressionBombError) as e:
        raise PipelineError(f"cannot read image {path.name}: {e}")


def _flatten_page(gray):
    """If a sheet of paper is visible against a darker background, crop and square it up."""
    h, w = gray.shape
    s = 800 / max(h, w)
    small = cv2.GaussianBlur(cv2.resize(gray, None, fx=s, fy=s), (7, 7), 0)
    _, mask = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return gray
    c = max(contours, key=cv2.contourArea)
    quad = cv2.approxPolyDP(c, 0.03 * cv2.arcLength(c, True), True)
    share = cv2.contourArea(c) / mask.size
    if len(quad) != 4 or not cv2.isContourConvex(quad) or not 0.3 < share < 0.97:
        return gray
    p = quad.reshape(4, 2).astype(np.float32) / s
    total, diff = p.sum(1), p[:, 0] - p[:, 1]
    tl, br, tr, bl = p[total.argmin()], p[total.argmax()], p[diff.argmax()], p[diff.argmin()]
    W = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
    H = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
    if min(W, H) < 200:
        return gray
    m = cv2.getPerspectiveTransform(np.float32([tl, tr, br, bl]), np.float32([[0, 0], [W, 0], [W, H], [0, H]]))
    return cv2.warpPerspective(gray, m, (W, H), borderValue=255)


def _resize(gray):
    """Tesseract works best near 300 dpi: about 2500 px along the long side of a page."""
    s = 2500 / max(gray.shape)
    if 0.8 < s < 1.25 or max(gray.shape) < 300:
        return gray
    s = min(s, 3)
    return cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)


def _remove_shadows(gray):
    small = cv2.resize(gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    bg = cv2.medianBlur(cv2.dilate(small, np.ones((7, 7), np.uint8)), 31)
    bg = cv2.resize(bg, gray.shape[::-1])
    return cv2.divide(gray, bg, scale=255)


def _deskew(gray):
    s = 700 / max(gray.shape)
    ink = 255 - cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    h, w = ink.shape

    def score(a):
        m = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1)
        rows = cv2.warpAffine(ink, m, (w, h)).sum(1, dtype=np.float64)
        return float((np.diff(rows) ** 2).sum())

    angle = float(max(np.arange(-10, 10.1, 0.5), key=score))
    if abs(angle) < 0.5:
        return gray
    h, w = gray.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    return cv2.warpAffine(gray, m, (w, h), flags=cv2.INTER_CUBIC, borderValue=255)


def _gibberish(line):
    """Rows of stars, stains and page edges are read as short, low-confidence 'words'.
    Faint but real text has longer words, so it is kept (and lowers the page confidence)."""
    letters = [sum(c.isalpha() for c in w[4]) for w in line]
    conf = sum(w[5] for w in line) / len(line)
    return conf < 65 and sum(letters) >= 4 and max(letters) < 4 or conf < 25


def _tesseract(gray, lang, psm):
    with tempfile.TemporaryDirectory() as d:
        f = str(Path(d) / "page.png")
        cv2.imwrite(f, gray)
        tsv = _run(["tesseract", f, "stdout", "-l", lang, "--dpi", "300", "--psm", str(psm), "tsv"])
    lines, confs = {}, []
    for r in csv.DictReader(io.StringIO(tsv), delimiter="\t", quoting=csv.QUOTE_NONE):
        word = (r["text"] or "").strip()
        if r["level"] != "5" or not word:
            continue
        conf = float(r["conf"])
        confs.append(conf)
        key = tuple(int(r[k]) for k in ("block_num", "par_num", "line_num"))
        x, y, w, h = (int(r[k]) for k in ("left", "top", "width", "height"))
        lines.setdefault(key, []).append((x, y, w, h, word, conf))
    lines = {k: ws for k, ws in lines.items() if not _gibberish(ws)}
    # Join fragments on the same printed row (question number | text | marks column),
    # keeping wide gaps as three spaces.
    rows = []
    for words in sorted(lines.values(), key=lambda ws: float(np.median([w[1] + w[3] / 2 for w in ws]))):
        mid = float(np.median([w[1] + w[3] / 2 for w in words]))
        height = float(np.median([w[3] for w in words]))
        left, right = min(w[0] for w in words), max(w[0] + w[2] for w in words)
        last = rows[-1] if rows else None
        if last and abs(mid - last["mid"]) < 0.5 * max(height, last["h"]) and \
                (left >= last["right"] or right <= last["left"]):
            last["words"] += words
            last["left"], last["right"] = min(left, last["left"]), max(right, last["right"])
        else:
            rows.append({"mid": mid, "h": height, "left": left, "right": right, "words": list(words)})
    out = []
    for row in rows:
        words, line = sorted(row["words"]), ""
        for i, (x, y, w, h, t, _) in enumerate(words):
            if i:
                gap = x - (words[i - 1][0] + words[i - 1][2])
                line += "   " if gap > 2.5 * row["h"] else " "
            line += t
        out.append(line)
    good = sum(c >= 60 for c in confs)
    return "\n".join(out), (sum(confs) / len(confs) if confs else 0.0), good


def _upright(gray):
    """Undo 90/180/270 degree rotation when Tesseract is sure about it."""
    with tempfile.TemporaryDirectory() as d:
        f = str(Path(d) / "page.png")
        cv2.imwrite(f, gray)
        try:
            osd = _run(["tesseract", f, "stdout", "--dpi", "300", "--psm", "0"])
        except PipelineError:       # too little text to judge
            return gray
    rot = re.search(r"Rotate: (\d+)", osd)
    sure = re.search(r"Orientation confidence: ([\d.]+)", osd)
    if not rot or not sure or float(sure[1]) < 2:
        return gray
    turn = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
    return cv2.rotate(gray, turn[int(rot[1])]) if int(rot[1]) in turn else gray


def ocr(gray, lang):
    """Try cleaned-up and lightly processed versions; keep whichever reads the most words well."""
    clean = _upright(_remove_shadows(_resize(_flatten_page(gray))))
    best = _tesseract(_deskew(clean), lang, 4)
    if best[1] < 88:
        plain = _deskew(_upright(_resize(gray)))
        for img, psm in ((_deskew(clean), 6), (plain, 4)):
            best = max(best, _tesseract(img, lang, psm), key=lambda r: (r[2] * r[1]))
    return best[0], round(best[1], 1)


# ---------- file types ----------

def _pdf(path, lang, force_ocr):
    info = _run(["pdfinfo", str(path)])
    count = int(re.search(r"^Pages:\s+(\d+)", info, re.M)[1])
    pages = []
    for n in range(1, count + 1):
        rng = ["-f", str(n), "-l", str(n)]
        text = "" if force_ocr else _run(["pdftotext", "-layout", "-enc", "UTF-8", *rng, str(path), "-"])
        letters = sum(c.isalnum() for c in text)
        broken = text.count("\ufffd") + text.count("(cid:")
        if letters >= MIN_CHARS and broken < 0.02 * letters:
            pages.append(Page(n, text.replace("\f", ""), "text"))
            continue
        with tempfile.TemporaryDirectory() as d:
            _run(["pdftoppm", "-r", "300", "-gray", "-png", "-singlefile", *rng, str(path), f"{d}/p"])
            gray = cv2.imread(f"{d}/p.png", cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise PipelineError(f"could not render page {n} of {path.name}")
        scanned, conf = ocr(gray, lang)
        # A genuinely short text page (e.g. "PART B") should not lose out to a worse OCR result.
        if letters and not broken and sum(c.isalnum() for c in scanned) <= letters:
            pages.append(Page(n, text.replace("\f", ""), "text"))
        else:
            pages.append(Page(n, scanned, "ocr", conf))
    return pages


def _docx(path):
    import docx
    try:
        d = docx.Document(str(path))
    except Exception as e:
        raise PipelineError(f"cannot read {path.name}: {e}")
    out = []
    for block in d.iter_inner_content():
        if hasattr(block, "rows"):
            out += [" | ".join(dict.fromkeys(c.text.strip() for c in r.cells)) for r in block.rows]
        else:
            out.append(block.text)
    return [Page(1, "\n".join(out), "text")]


def extract(path, lang="eng", force_ocr=False):
    path = Path(path)
    if not path.is_file():
        raise PipelineError(f"file not found: {path}")
    ext = path.suffix.lower()
    if ext == ".pdf":
        return _pdf(path, lang, force_ocr)
    if ext in IMAGE_EXT:
        text, conf = ocr(_load(path), lang)
        return [Page(1, text, "ocr", conf)]
    if ext in TEXT_EXT:
        return [Page(1, path.read_text("utf-8", "replace"), "text")]
    if ext == ".docx":
        return _docx(path)
    raise PipelineError(f"unsupported file type: {path.name}")
