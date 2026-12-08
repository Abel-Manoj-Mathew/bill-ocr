"""Free, offline reader: local OCR plus table geometry. Fills the same Page as the AI reader.

No supplier templates. It finds the description and batch columns from their headings, splits joined
cells by character position, and also handles bills that print "Batch : ..." under the item name.
"""
from __future__ import annotations

import base64
import json
import logging
import re
from functools import lru_cache
from typing import Optional

import numpy as np

from bill_ocr import Page, Row, gstin_ok, norm

# Two reads that differ in image size and in recognition model, so they rarely share a mistake.
# The last one is the more accurate and is the one reported.
READS = ((3000, "en5"), (2400, "v6"))
MIN_BATCH_SCORE = 0.85
MIN_NAME_SCORE = 0.85

DESC_HEAD = re.compile(
    r"(item|product|goods|drug|medicine)\s*(description|name|&|particulars)|desc\w*\s*of\s*goods|^particulars$|^description$|^product$",
    re.I)
BATCH_HEAD = re.compile(r"^(batch|b\.?\s?no|lot)\s*(no|id|number)?\.?\s*$", re.I)
BATCH_LINE = re.compile(r"^\W*batch\s*(?:no)?\s*[.:;]+\s*(\S.*)$", re.I)
EXPIRY_LINE = re.compile(r"^\W*exp\w*\s*(date)?\s*[.:;]", re.I)
TABLE_END = re.compile(
    r"tot(al)?\.?\s*items|^sub\s*total|amount\s*chargeable|bill\s*discount|non\s*supplied|^remarks|^tax\s*%|"
    r"^gst\s*%|class\s*sub|declaration|rap\w*\s*news|^ews\b|^total$|^less\s*:|^(output\s*)?[cs]gst\b.*$|^round\s*off|^discount$|no\s*items|"
    r"amount\s*in\s*words|^continued|prep\s*by|pending\s*bills|available\s*(with|now)|arks\s*:",
    re.I)
INV_LABEL = re.compile(r"(tax\s*)?inv(oice)?\.?\s*(no|number|#)\.?|^bill\s*no\.?", re.I)
NOT_INV = re.compile(r"pending|order|irn|ack|e-?way|delivery|date|fssai|d\.?l\.?\s*no|uin", re.I)
HSN = r"(300[1-6]|2106|33\d\d|38\d\d|9018|9019|902[12]|9619)\d{4}"
GSTIN = re.compile(r"\d{2}[A-Z]{5}\d{4}[A-Z][0-9A-Z]Z[0-9A-Z]")


# ---------------------------------------------------------------- OCR

@lru_cache(maxsize=None)
def engine(side: int, model: str = "v6"):
    logging.disable(logging.WARNING)
    from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR

    rec = {
        "v6": {},
        "v6m": {"Rec.model_type": ModelType.MEDIUM},
        "en5": {"Rec.lang_type": LangRec.EN, "Rec.ocr_version": OCRVersion.PPOCRV5,
                "Rec.model_type": ModelType.MOBILE},
    }[model]
    return RapidOCR(params={
        **rec,
        "Global.max_side_len": side, "Global.use_cls": False, "Global.text_score": 0.3,
        "Det.limit_side_len": side, "Det.limit_type": "max"})


def bgr(im):
    return np.array(im)[:, :, ::-1]


def turn(im, rot: int):
    return im.rotate(-rot, expand=True) if rot else im


def find_rotation(im) -> int:
    """Clockwise degrees that make the text upright."""
    sm = im.copy()
    sm.thumbnail((1400, 1400))

    def look(rot):
        r = engine(1400)(bgr(turn(sm, rot)))
        boxes = r.boxes if r.boxes is not None else []
        score = sum(len(t) * s for t, s in zip(r.txts or [], r.scores or []) if s > 0.6)
        wide = sum(np.ptp(b[:, 0]) > np.ptp(b[:, 1]) for b in boxes if max(np.ptp(b[:, 0]), np.ptp(b[:, 1])) > 30)
        return score, wide >= len(boxes) / 2

    s0, horizontal = look(0)
    if horizontal:
        return 0 if s0 >= look(180)[0] else 180
    return 90 if look(90)[0] >= look(270)[0] else 270


class Line:
    """One OCR text line with a position for every character."""

    def __init__(self, box, text, score, chars):
        self.box, self.text, self.score = box, text.strip(), score
        self.chars = chars  # [char, x0, x1, space_before]
        self.x0, self.x1 = float(box[:, 0].min()), float(box[:, 0].max())
        self.cx, self.cy = float(box[:, 0].mean()), float(box[:, 1].mean())
        self.h = float(np.linalg.norm(box[3] - box[0]))
        self.w = float(np.linalg.norm(box[1] - box[0]))
        self.y = self.cy  # replaced by the levelled position

    def y_at(self, x):
        dx = self.box[1][0] - self.box[0][0]
        return self.cy + (x - self.cx) * ((self.box[1][1] - self.box[0][1]) / dx if dx > 1 else 0)

    def part(self, left, right):
        """Text, start and end of the characters between two column edges."""
        picked = []
        for i, c in enumerate(self.chars):
            mid = (c[1] + c[2]) / 2
            y = self.y_at(mid)
            if left.x(y) <= mid < right.x(y):
                picked.append(c)
                last = i
        # True when a column edge runs through the middle of a word.
        self.sliced = bool(picked) and (
            (picked[0] is not self.chars[0] and not picked[0][3])
            or (last + 1 < len(self.chars) and not self.chars[last + 1][3]))
        text = "".join((" " if c[3] and i else "") + c[0] for i, c in enumerate(picked)).strip()
        return text, (picked[0][1], picked[-1][2]) if picked else None


class Edge:
    """A column edge that may lean: x = x0 + lean * (y - y0)."""

    def __init__(self, x0, lean, y0):
        self.x0, self.lean, self.y0 = x0, lean, y0

    def x(self, y):
        return self.x0 + self.lean * (y - self.y0)


def make_chars(text, words, box):
    flat = [(w[0], float(np.min(np.array(w[2])[:, 0])), float(np.max(np.array(w[2])[:, 0]))) for w in (words or ())]
    flat = [f for f in flat if f[0].strip()]
    plain = re.sub(r"\s", "", text)
    out = []
    if flat and "".join(f[0] for f in flat) == plain:
        i = 0
        space = False
        for c in text.strip():
            if c.isspace():
                space = True
                continue
            out.append([c, flat[i][1], flat[i][2], space])
            space = False
            i += 1
    else:  # spread evenly when the engine gave no usable positions
        x0, x1 = float(box[:, 0].min()), float(box[:, 0].max())
        step = (x1 - x0) / max(len(text), 1)
        space = False
        for i, c in enumerate(text):
            if c.isspace():
                space = True
                continue
            out.append([c, x0 + i * step, x0 + (i + 1) * step, space])
            space = False
    m = re.match(r"(\d{8})(?=\S{3,})", plain)
    if m and re.match(HSN, plain):
        out[8][3] = True
    # A wide gap is a space even if the recogniser dropped it.
    widths = [c[2] - c[1] for c in out]
    if widths:
        mid = float(np.median(widths))
        for a, b in zip(out, out[1:]):
            if b[1] - a[2] > 0.9 * mid:
                b[3] = True
    return out


def read_lines(im, side: int, model: str = "v6") -> list:
    r = engine(side, model)(bgr(im), return_word_box=True, return_single_char_box=True)
    if r.boxes is None:
        return []
    words = r.word_results or [()] * len(r.txts)
    lines = []
    for box, text, score, w in zip(r.boxes, r.txts, r.scores, words):
        if not text.strip():
            continue
        box = np.array(box, dtype=float)
        if np.linalg.norm(box[1] - box[0]) < 0.35 * np.linalg.norm(box[3] - box[0]):
            continue  # a vertical scrap from a neighbouring page
        lines.append(Line(box, text, float(score), make_chars(text, w, box)))
    level(lines)
    return lines


def level(lines):
    """Remove page tilt and perspective so that one printed row shares one y."""
    use = [l for l in lines if l.w > 4 * l.h]
    if len(use) < 5:
        return
    slope = np.array([((l.box[1] - l.box[0])[1] / max((l.box[1] - l.box[0])[0], 1)
                       + (l.box[2] - l.box[3])[1] / max((l.box[2] - l.box[3])[0], 1)) / 2 for l in use])
    weight = np.array([l.w for l in use])
    a = np.array([[1, l.cy, l.cx] for l in use])
    keep = np.abs(slope - np.median(slope)) < 0.08
    for _ in range(3):
        w = np.sqrt(weight[keep])[:, None]
        coef, *_ = np.linalg.lstsq(a[keep] * w, slope[keep] * w[:, 0], rcond=None)
        err = np.abs(a @ coef - slope)
        keep = err < max(0.012, 2 * np.median(err[keep]))
    k0, ky, kx = coef
    for l in lines:
        l.y = l.cy - (k0 * l.cx + ky * l.cy * l.cx + kx * l.cx ** 2 / 2)


# ---------------------------------------------------------------- columns

def heading(lines, pattern):
    return [l for l in lines if pattern.search(l.text)]


def fit_edge(body, y0, lo, hi, h, near=None):
    """Left edge of a column: the leaning line where the most words begin, between lo and hi at the heading."""
    pts = np.array([(c[1], l.y_at(c[1])) for l in body for i, c in enumerate(l.chars) if i == 0 or c[3]])
    if not len(pts) or hi <= lo:
        return None
    found = []
    for lean in np.arange(-0.25, 0.2501, 0.01):
        xs = np.sort(pts[:, 0] - lean * (pts[:, 1] - y0))
        xs = xs[(xs >= lo) & (xs <= hi)]
        if not len(xs):
            continue
        last = np.searchsorted(xs, xs + 0.45 * h, side="right")
        votes = last - np.arange(len(xs))
        for i in np.flatnonzero(votes >= 0.6 * votes.max()):
            found.append((int(votes[i]), float(xs[i]), float(lean), float(xs[last[i] - 1] - xs[i])))
    if not found:
        return None
    top = max(f[0] for f in found)
    if top <= 3:  # too few rows to show a real lean
        found = [f for f in found if abs(f[2]) <= 0.13]
        if not found:
            return None
        top = max(f[0] for f in found)
    good = [f for f in found if f[0] >= max(0.6 * top, 1)]
    # Leftmost well-supported start; among near-equal starts the tightest, straightest fit.
    strong = [f[1] for f in good if f[0] >= 0.75 * top or top <= 2]
    left = min(strong) if near is None else min(strong, key=lambda x: abs(x - near))
    same = [f for f in good if abs(f[1] - left) < 0.9 * h]
    v, x, lean, _ = max(same, key=lambda f: (f[0], -f[3] - 20 * abs(f[2])))
    return Edge(x - 0.3 * h, lean, y0), v


class Table:
    def __init__(self, lines):
        self.ok = False
        heads = heading(lines, DESC_HEAD)
        if not heads:
            return
        batches = heading(lines, BATCH_HEAD)
        pick = None
        for d in heads:
            for b in batches:
                gap = abs(b.y - d.y)
                if gap < 3 * d.h and abs(b.cx - d.cx) > d.h and (pick is None or gap < pick[2]):
                    pick = (d, b, gap)
        self.desc_head = pick[0] if pick else heads[0]
        self.batch_head = pick[1] if pick else None
        d = self.desc_head
        if re.fullmatch(r"(description|name)", d.text.strip(), re.I):  # "Item" read as a separate word
            for l in lines:
                if l is not d and abs(l.y - d.y) < 0.4 * d.h and -0.4 * d.h < d.x0 - l.x1 < 0.6 * d.h:
                    d.x0 = l.x0
                    d.w = d.x1 - d.x0
                    l.joined = True
                    break
        self.band = [l for l in lines if abs(l.y - d.y) < 1.45 * d.h]
        self.top = max(d.y, self.batch_head.y if self.batch_head else d.y) + 0.55 * d.h
        below = sorted((l for l in lines if l.y > self.top), key=lambda l: l.y)
        end = [l.y for l in below if TABLE_END.search(l.text) and l.y > d.y + 1.5 * d.h]
        self.bottom = (min(end) - 0.4 * d.h) if end else (below[-1].y + 1 if below else d.y)
        self.body = [l for l in below if l.y < self.bottom]
        if not self.body:
            return
        self.desc = self.bounds(d)
        self.batch = self.bounds(self.batch_head, True) if self.batch_head else None
        self.ok = True

    def neighbours(self, head):
        others = [l for l in self.band if l is not head and not getattr(l, "joined", False)]
        left = [l for l in others if l.x1 <= head.x0 + 0.3 * head.h]
        right = [l for l in others if l.x0 >= head.x1 - 0.3 * head.h]
        return max(left, key=lambda l: l.x1, default=None), min(right, key=lambda l: l.x0, default=None)

    def bounds(self, head, under_heading=False):
        h = head.h
        prev, nxt = self.neighbours(head)
        y0 = head.cy
        lo = prev.x1 - 0.3 * h if prev else head.x0 - 8 * h
        fit = fit_edge(self.body, y0, lo, head.x0 + 0.6 * head.w, h, None if prev and not under_heading else head.x0)
        left = fit[0] if fit else Edge(head.x0 - 0.5 * h, 0.0, y0)
        if nxt is None:
            right = Edge(head.x1 + 12 * h, left.lean, y0)
        else:
            fit = fit_edge(self.body, y0, max(head.x1, nxt.x0 - 1.5 * h), nxt.x1, h)
            right = fit[0] if fit and fit[1] >= 2 else Edge(nxt.x0 - 0.4 * h, left.lean, y0)
        return left, right

    def cells(self, bounds):
        """Cells of one column, pieces on the same row joined left to right."""
        parts = []
        for l in self.body:
            text, span = l.part(*bounds)
            if text:
                parts.append({"text": text, "y": l.y, "h": l.h, "score": l.score, "x": span, "cut": l.sliced})
        parts.sort(key=lambda p: p["y"])
        out = []
        for p in parts:
            if out and abs(p["y"] - out[-1]["y"]) < 0.45 * min(p["h"], out[-1]["h"]):
                q = out[-1]
                first, second = (q, p) if q["x"][0] <= p["x"][0] else (p, q)
                q.update(text=f'{first["text"]} {second["text"]}', score=min(q["score"], p["score"]), cut=q["cut"] or p["cut"],
                         x=(first["x"][0], max(q["x"][1], p["x"][1])))
            else:
                out.append(dict(p))
        return out


# ---------------------------------------------------------------- rows

def clean_batch(t: str) -> str:
    t = re.sub(r"^[\W_√vV]+(?=[A-Z0-9]{4,})", "", t) if re.match(r"^[\W_√]", t) else t
    return t.strip(" |'`,_")


def is_batch(t: str) -> bool:
    return len(norm(t)) >= 3 and bool(re.search(r"\d", t)) and not re.fullmatch(r"[\d.,%\s]{1,4}", t)


def clean_name(t: str) -> str:
    return re.sub(r"\s+", " ", t).strip(" |_`~").lstrip("/.:;,")


def column_rows(tb: Table) -> list:
    anchors = [c for c in tb.cells(tb.batch) if is_batch(clean_batch(c["text"]))]
    names = [c for c in tb.cells(tb.desc) if re.search(r"[A-Za-z]", c["text"])]
    if not anchors:
        return []
    h = float(np.median([a["h"] for a in anchors]))
    for i in range(1, len(anchors)):  # a big gap means the table has ended
        if anchors[i]["y"] - anchors[i - 1]["y"] > 5 * h:
            anchors = anchors[:i]
            break
    ys = np.array([a["y"] for a in anchors])
    # A curled page leaves a constant offset between the two columns: find it.
    best = (-1, 0.0)
    for off in np.arange(-0.9, 0.91, 0.1) * h:
        hit = sum(1.0 - 0.1 * min(abs(n["y"] + off - ys).min() / h, 9) for n in names
                  if abs(n["y"] + off - ys).min() < 0.45 * h)
        if hit - 0.02 * abs(off) / h > best[0]:
            best = (hit - 0.02 * abs(off) / h, off)
    off = best[1]
    used, rows = set(), []
    for a in anchors:
        free = [(abs(n["y"] + off - a["y"]), i) for i, n in enumerate(names) if i not in used]
        free = [f for f in free if f[0] < 0.7 * h]
        if free:
            i = min(free)[1]
            used.add(i)
            rows.append([a, [names[i]]])
        else:
            rows.append([a, []])
    for i, n in enumerate(names):  # wrapped names belong to the row above
        if i in used:
            continue
        above = [r for r in rows if r[1] and r[1][0]["y"] < n["y"]]
        if above:
            r = max(above, key=lambda r: r[1][0]["y"])
            if n["y"] - r[1][-1]["y"] < 1.9 * h:
                r[1].append(n)
    out = []
    for a, ns in rows:
        raw = a["text"]
        batch = clean_batch(raw)
        name = clean_name(" ".join(n["text"] for n in ns))
        out.append(Row(
            description=name,
            description_uncertain=not name or any(n["cut"] for n in ns) or min(n["score"] for n in ns) < MIN_NAME_SCORE,
            batch_id=batch or None,
            batch_uncertain=a["cut"] or a["score"] < MIN_BATCH_SCORE or bool(re.search(r"[^A-Z0-9a-z\-/ .:]", batch)),
            batch_cut_off=batch[-1:] in ":.;"))
    return out


def stacked_rows(tb: Table, lines) -> list:
    """Bills that print the batch on its own line under the item name."""
    prev, _ = tb.neighbours(tb.desc_head)
    d = tb.desc_head
    left = Edge((prev.x0 if prev else d.x0 - 8 * d.h) - 2 * d.h, tb.desc[1].lean, d.cy)  # takes in the serial number
    cells = tb.cells((left, tb.desc[1]))
    hsn_y = [l.y for l in tb.body if any(re.fullmatch(r"\d{6}|\d{8}", w) for w in l.text.split())]
    out, start = [], 0
    for i, c in enumerate(cells):
        m = BATCH_LINE.match(c["text"])
        if not m:
            continue
        before = cells[start:i]
        # The name starts level with the HSN code; lines above that belong to the previous item.
        level_with = [k for k, n in enumerate(before) if hsn_y and min(abs(n["y"] - y) for y in hsn_y) < 0.75 * n["h"]]
        first = level_with[-1] if level_with else len(before) - 1
        ns = [n for n in before[max(first, 0):] if not EXPIRY_LINE.match(n["text"])]
        name = clean_name(" ".join(n["text"] for n in ns))
        name = re.sub(rf"^{len(out) + 1}[.)]?\s+(?=\S)", "", name)  # the serial number
        batch = clean_batch(m.group(1))
        out.append(Row(
            description=name,
            description_uncertain=not name or any(n["cut"] for n in ns) or min(n["score"] for n in ns) < MIN_NAME_SCORE,
            batch_id=batch or None, batch_uncertain=c["score"] < MIN_BATCH_SCORE,
            batch_cut_off=batch[-1:] in ":.;"))
        start = i + 1
    return out


# ---------------------------------------------------------------- header fields

def valid_invoice(v: str) -> Optional[str]:
    v = v.strip(" :.-*|_'")
    v = re.split(r"\s{1,}(?=[A-Za-z]{3,})", v)[0].strip(" :.-*")
    if len(re.findall(r"\d", v)) < 3 or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9/\- ]{2,24}", v):
        return None
    if re.fullmatch(r"\d{1,2}[-/]\w{2,3}[-/]\d{2,4}", v):
        return None
    if len(re.findall(r"[A-Za-z]+", v)) > 2:  # digits broken up by letters: a half-hidden number
        return None
    return v.replace(" ", "")


def find_invoice(lines, limit_y) -> Optional[str]:
    top = [l for l in lines if l.y < limit_y and l.score > 0.8]
    for lab in top:
        m = INV_LABEL.search(lab.text)
        if not m or NOT_INV.search(lab.text[:m.start()]) or re.match(r"\s*(date|dt)", lab.text[m.end():], re.I):
            continue
        rest = valid_invoice(lab.text[m.end():])
        if rest:
            return rest
        x_end = lab.x0 + (lab.x1 - lab.x0) * m.end() / len(lab.text)
        right = sorted((l for l in top if l is not lab and l.x0 > x_end - lab.h and abs(l.y - lab.y) < 0.7 * lab.h),
                       key=lambda l: l.x0)
        for l in right[:2]:
            if re.search(r"dated?$", l.text, re.I):
                break
            v = valid_invoice(l.text)
            if v:
                return v
        under = sorted((l for l in top if 0.5 * lab.h < l.y - lab.y < 2.2 * lab.h
                        and l.x0 < lab.x1 and l.x1 > lab.x0), key=lambda l: (l.y, l.x0))
        for l in under[:1]:
            v = valid_invoice(l.text)
            if v:
                return v
    return None


def find_count(lines) -> Optional[int]:
    """The bill's own count of items, such as "Tot Items: 25"."""
    for l in lines:
        m = re.search(r"(?:tot(?:al)?\.?\s*items?|no\s*items?)\s*[:.]?\s*(\d{1,3})?$", l.text, re.I)
        if not m:
            continue
        if m.group(1):
            return int(m.group(1))
        right = [r for r in lines if r is not l and abs(r.y - l.y) < 0.6 * l.h and 0 < r.x0 - l.x1 + l.h < 6 * l.h]
        right = min(right, key=lambda r: r.x0, default=None)
        if right and re.fullmatch(r"[: ]*\d{1,3}", right.text):
            return int(re.sub(r"\D", "", right.text))
    return None


def read_qr(im) -> dict:
    """GST e-invoice QR: supplier GSTIN, invoice number and item count, exactly as filed."""
    try:
        import zxingcpp
    except ImportError:
        return {}
    grey = im.convert("L")
    for scale in (1.0, 0.6):
        small = grey.resize((int(grey.width * scale), int(grey.height * scale)))
        for code in zxingcpp.read_barcodes(np.array(small)):
            parts = code.text.split(".")
            if len(parts) != 3:
                continue
            try:
                body = json.loads(base64.urlsafe_b64decode(parts[1] + "=" * (-len(parts[1]) % 4)))
                data = json.loads(body["data"]) if isinstance(body.get("data"), str) else body
            except (ValueError, KeyError, AttributeError):
                continue
            if data.get("DocNo"):
                return {"invoice": str(data["DocNo"]), "gstin": data.get("SellerGstin"),
                        "count": data.get("ItemCnt")}
    return {}


def build_page(lines, rot: int, qr: dict, hospital_gstin: Optional[str] = None) -> Page:
    tb = Table(lines)
    rows = []
    if tb.ok:
        if tb.batch:
            rows = column_rows(tb)
        if not rows:
            rows = stacked_rows(tb, lines)
    limit = tb.desc_head.y if hasattr(tb, "desc_head") else float("inf")
    gst = []
    for l in lines:
        for g in GSTIN.findall(norm(l.text)):
            if gstin_ok(g) and g not in gst and g != norm(hospital_gstin):
                gst.append(g)
    bar = next((m.group(1) for l in lines for m in [re.fullmatch(r"\*\s*([A-Z0-9/\-]{5,})\s*\*?", l.text.strip())] if m), None)
    return Page(
        rotation_to_upright=rot, supplier_name=None,
        supplier_gstin=qr.get("gstin") or (gst[0] if hospital_gstin and len(gst) == 1 else None),
        invoice_no=qr.get("invoice") or find_invoice(lines, limit),
        invoice_no_barcode_text=bar, order_no=None, page_no=None,
        declared_item_count=qr.get("count") or find_count(lines),
        items=rows)


def read_image_twice(im, hospital_gstin: Optional[str] = None):
    rot = find_rotation(im)
    up = turn(im, rot)
    qr = read_qr(im)
    return tuple(build_page(read_lines(up, side, model), rot, qr, hospital_gstin) for side, model in READS)


def pdf_lines(page) -> list:
    """Lines from a PDF's own text: exact, so no OCR is needed."""
    lines = []
    for block in page.get_text("rawdict")["blocks"]:
        for ln in block.get("lines", ()):
            if abs(ln["dir"][1]) > 0.01:
                continue
            chars = [c for sp in ln["spans"] for c in sp["chars"]]
            text = "".join(c["c"] for c in chars)
            if not text.strip():
                continue
            x0, y0, x1, y1 = ln["bbox"]
            out, space = [], False
            for c in chars:
                if c["c"].isspace():
                    space = True
                    continue
                out.append([c["c"], c["bbox"][0], c["bbox"][2], space])
                space = False
            lines.append(Line(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float), text, 1.0, out))
    return lines


def read_pdf_twice(path, hospital_gstin: Optional[str] = None):
    import fitz
    from PIL import Image

    out = []
    with fitz.open(path) as doc:
        for n, page in enumerate(doc, 1):
            lines = pdf_lines(page)
            if len(lines) >= 10:
                one = build_page(lines, 0, {}, hospital_gstin)
                pair = (one, one)
            else:  # a scan inside a PDF
                pix = page.get_pixmap(dpi=250)
                pair = read_image_twice(Image.frombytes("RGB", (pix.width, pix.height), pix.samples), hospital_gstin)
            out.append((f"{path.name}#{n}", *pair))
    return out
