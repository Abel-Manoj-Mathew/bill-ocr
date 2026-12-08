"""Extract Invoice_no, Description and Batch_ID from photos or PDFs of pharmacy purchase bills.

    python bill_ocr.py extract <file-or-folder> --out out
    python bill_ocr.py score out/details.json samples/expected.json

Each page is read twice. Rows where both reads agree and every check passes go to
items.json; everything else goes to review.csv with the reason, for a person to check.
"""
from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import re
import sys
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from typing import List, Literal, Optional

from pydantic import BaseModel, Field

MODEL = "claude-opus-5-5"
MAX_EDGE = 2576  # largest image edge the model uses at full resolution
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"}

PROMPT = """This is one page of a supplier's purchase bill (tax invoice) to a hospital pharmacy.
It may be rotated, curled, partly out of frame, stamped or ticked with a pen. Layouts differ by supplier.

Return every goods row actually billed on this page, in printed order, including non-medicines.

description: the item name exactly as printed, including strength, pack text and symbols such as "+".
  Join a name that wraps onto a second line. Do not expand, translate or correct brand names.
  Leave out serial number, manufacturer, rack, HSN, pack column, batch, expiry and price.
batch_id: from the Batch column, or from the "Batch :" line under the item name.
  Copy every character exactly. Never guess, and never complete it from your knowledge.
  It is not the HSN, expiry, rack or order number.
  Pen ticks often cross the first character: ignore the ink, and set batch_uncertain if any character
  stays in doubt. Set batch_cut_off if the column or photo edge hides part of it. Null if not visible.
invoice_no: the supplier's invoice number, with its slashes and dashes. Not the order number, IRN, Ack
  number, e-way bill, licence number or a number under "Pending Bills". Null if out of frame.
invoice_no_barcode_text: the same number printed large between asterisks, if present.
order_no: the hospital's order / PO number, if printed.
declared_item_count: the printed "Tot Items" / "No Items" count, if present.

Do not return: "NON SUPPLIED ITEMS", adverts such as "AVAILABLE WITH US", "Pending Bills", tax or total
lines, or anything on a different bill visible behind this one. Two rows with the same name but
different batches are two rows. Use null rather than a guess."""


class Row(BaseModel):
    description: str
    description_uncertain: bool
    batch_id: Optional[str]
    batch_uncertain: bool
    batch_cut_off: bool


class Page(BaseModel):
    rotation_to_upright: Literal[0, 90, 180, 270] = Field(
        description="Clockwise degrees to turn the image so the printed text is upright"
    )
    supplier_name: Optional[str]
    supplier_gstin: Optional[str]
    invoice_no: Optional[str]
    invoice_no_barcode_text: Optional[str]
    order_no: Optional[str]
    page_no: Optional[int]
    declared_item_count: Optional[int]
    items: List[Row]


# ---------------------------------------------------------------- input

def load_image(path: Path):
    from PIL import Image, ImageOps

    if path.suffix.lower() in {".heic", ".heif"}:
        import pillow_heif

        pillow_heif.register_heif_opener()
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
    return im


def image_block(im, rotate: int = 0) -> dict:
    if rotate:
        im = im.rotate(-rotate, expand=True)  # PIL turns anticlockwise
    im = im.copy()
    im.thumbnail((MAX_EDGE, MAX_EDGE))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=90)
    data = base64.standard_b64encode(buf.getvalue()).decode()
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}}


def pdf_blocks(path: Path) -> list:
    """One document block per PDF page, so every page gets its own read."""
    import fitz

    blocks = []
    with fitz.open(path) as doc:
        for n in range(len(doc)):
            with fitz.open() as one:
                one.insert_pdf(doc, from_page=n, to_page=n)
                data = base64.standard_b64encode(one.tobytes()).decode()
            blocks.append({"type": "document", "source": {
                "type": "base64", "media_type": "application/pdf", "data": data}})
    return blocks


# ---------------------------------------------------------------- model

def read_page(client, block: dict, model: str) -> Page:
    r = client.beta.messages.parse(
        model=model,
        max_tokens=16000,
        output_config={"effort": "high"},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        messages=[{"role": "user", "content": [block, {"type": "text", "text": PROMPT}]}],
        output_format=Page,
    )
    if r.stop_reason != "end_turn" or r.parsed_output is None:
        raise RuntimeError(f"model stopped with {r.stop_reason}")
    return r.parsed_output


def read_twice(client, path: Path, model: str) -> list:
    """Yield (label, first, second) for every page in the file."""
    out = []
    if path.suffix.lower() == ".pdf":
        for n, block in enumerate(pdf_blocks(path), 1):
            out.append((f"{path.name}#{n}", read_page(client, block, model), read_page(client, block, model)))
    else:
        im = load_image(path)
        first = read_page(client, image_block(im), model)
        # The second read sees the page upright, so the two reads do not share the same view.
        second = read_page(client, image_block(im, first.rotation_to_upright), model)
        out.append((path.name, first, second))
    return out


# ---------------------------------------------------------------- checks

def norm(s: Optional[str]) -> str:
    return re.sub(r"\s+", "", s or "").upper()


def gstin_ok(g: Optional[str]) -> bool:
    g = norm(g)
    if not re.fullmatch(r"\d{2}[A-Z]{5}\d{4}[A-Z][0-9A-Z]Z[0-9A-Z]", g):
        return False
    chars = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    total = 0
    for i, c in enumerate(g[:14]):
        p = chars.index(c) * (1 + i % 2)
        total += p // 36 + p % 36
    return chars[(36 - total % 36) % 36] == g[14]


def batch_problems(b: Optional[str]) -> list:
    b = (b or "").strip()
    if not b:
        return ["batch missing"]
    out = []
    if len(norm(b)) < 3:
        out.append("batch too short")
    if b[-1] in ":.;|":
        out.append("batch looks cut off")
    if re.fullmatch(r"(0?[1-9]|1[0-2])[-/](\d{2}|20\d{2})", b):
        out.append("batch looks like an expiry date")
    if re.fullmatch(r"\d+\.\d{2}", b):
        out.append("batch looks like a price")
    if re.fullmatch(r"(300[2-6]|2106|3822|3304|901[89]|9021|9619)\d{4}", b):
        out.append("batch looks like an HSN code")
    return out


def pair_rows(first: list, second: list) -> list:
    """Pair each row of `second` with its row in `first` (or None)."""
    if len(first) == len(second):
        return list(zip(second, first))
    unused, pairs = list(first), []
    for row in second:
        def score(o):
            return (SequenceMatcher(None, norm(o.description), norm(row.description)).ratio()
                    + 0.2 * (norm(o.batch_id) == norm(row.batch_id)))
        best = max(unused, key=score, default=None)
        if best is not None and score(best) >= 0.75:
            unused.remove(best)
        else:
            best = None
        pairs.append((row, best))
    return pairs


def check_page(label: str, first: Page, second: Page) -> dict:
    """Combine two reads into one page record, keeping every doubt as a flag."""
    page_flags, rows = [], []
    inv = (second.invoice_no or "").strip() or None
    if not inv:
        page_flags.append("invoice number not visible")
    elif norm(first.invoice_no) != norm(inv):
        page_flags.append(f"invoice number reads differ: {first.invoice_no!r} / {inv!r}")
    bar = norm(second.invoice_no_barcode_text).strip("*")
    if inv and bar and bar != norm(inv):
        page_flags.append(f"invoice number {inv!r} does not match printed barcode text {bar!r}")
    if len(first.items) != len(second.items):
        page_flags.append(f"row count differs between reads: {len(first.items)} / {len(second.items)}")
    if not second.items:
        page_flags.append("no item rows found")

    for row, other in pair_rows(first.items, second.items):
        flags = batch_problems(row.batch_id)
        if row.batch_cut_off and "batch looks cut off" not in flags:
            flags.append("batch looks cut off")
        if row.batch_uncertain:
            flags.append("batch hard to read")
        if row.description_uncertain:
            flags.append("description hard to read")
        if not row.description.strip():
            flags.append("description missing")
        if other is None:
            flags.append("row seen in one read only")
        else:
            if norm(other.batch_id) != norm(row.batch_id):
                flags.append(f"batch reads differ: {other.batch_id!r} / {row.batch_id!r}")
            if norm(other.description) != norm(row.description):
                flags.append(f"description reads differ: {other.description!r} / {row.description!r}")
        rows.append({"Description": re.sub(r"\s+", " ", row.description).strip(),
                     "Batch_ID": (row.batch_id or "").strip() or None, "flags": flags})

    gstin = norm(second.supplier_gstin)
    return {"file": label, "Invoice_no": inv, "supplier": second.supplier_name,
            "gstin": gstin if gstin_ok(gstin) else None, "order_no": second.order_no,
            "declared": second.declared_item_count, "flags": page_flags, "rows": rows}


def group_invoices(pages: list) -> list:
    """Join pages of one invoice and drop rows that came from a repeat photo.

    Suppliers on the same billing software share number ranges, so the supplier's GSTIN is part of the key.
    """
    groups: dict = {}
    gstins: dict = {}
    for p in pages:
        if p["Invoice_no"] and p["gstin"]:
            gstins.setdefault(norm(p["Invoice_no"]), set()).add(p["gstin"])
    for p in pages:
        if not p["Invoice_no"]:
            key = ("file", p["file"])
        else:
            inv = norm(p["Invoice_no"])
            known = gstins.get(inv, set())
            gst = p["gstin"] or (next(iter(known)) if len(known) == 1 else "")
            key = (gst, inv)
        groups.setdefault(key, []).append(p)

    out = []
    for ps in groups.values():
        kept, have = [], Counter()
        for p in ps:
            here = Counter()
            for r in p["rows"]:
                k = (norm(r["Description"]), norm(r["Batch_ID"]))
                here[k] += 1
                if here[k] > have[k]:
                    have[k] = here[k]
                    kept.append({**r, "flags": list(r["flags"]), "file": p["file"]})
                elif r["flags"]:
                    continue
                else:  # a clean read of the same row in another photo clears the doubtful one
                    for old in kept:
                        if (norm(old["Description"]), norm(old["Batch_ID"])) == k and old["flags"]:
                            old["flags"] = []
                            break
        flags = sorted({f for p in ps for f in p["flags"]})
        declared = {p["declared"] for p in ps if p["declared"]}
        if len(declared) > 1:
            flags.append(f"printed item counts disagree: {sorted(declared)}")
        elif declared and len(kept) != next(iter(declared)):
            flags.append(f"bill says {next(iter(declared))} items, {len(kept)} read")
        out.append({"Invoice_no": ps[0]["Invoice_no"], "supplier": ps[0]["supplier"],
                    "gstin": next((p["gstin"] for p in ps if p["gstin"]), None),
                    "order_no": next((p["order_no"] for p in ps if p["order_no"]), None),
                    "files": [p["file"] for p in ps], "flags": flags, "rows": kept})
    return out


def split_ready(invoices: list):
    """Ready rows have no doubts on the row or on its invoice."""
    ready, review = [], []
    for inv in invoices:
        for r in inv["rows"]:
            item = {"Invoice_no": inv["Invoice_no"], "Description": r["Description"], "Batch_ID": r["Batch_ID"]}
            reasons = inv["flags"] + r["flags"]
            if reasons:
                review.append({**item, "supplier": inv["supplier"], "file": r["file"], "reason": "; ".join(reasons)})
            else:
                ready.append(item)
        if not inv["rows"]:
            review.append({"Invoice_no": inv["Invoice_no"], "Description": None, "Batch_ID": None,
                           "supplier": inv["supplier"], "file": ", ".join(inv["files"]),
                           "reason": "; ".join(inv["flags"])})
    return ready, review


# ---------------------------------------------------------------- scoring

def score(details: dict, expected: dict) -> dict:
    """Field accuracy per photo, and how many wrong rows got past the checks."""
    pages = {Path(p["file"].split("#")[0]).stem.upper(): p for p in details["pages"]}
    n = Counter()
    misses = []
    for name, exp in expected.items():
        p = pages.get(Path(name).stem.upper())
        if p is None:
            continue
        n["bills"] += 1
        n["invoice_ok"] += norm(p["Invoice_no"]) == norm(exp["Invoice_no"])
        got = list(p["rows"])
        n["rows_expected"] += len(exp["items"])
        n["rows_read"] += len(got)
        for e in exp["items"]:
            def s(r):
                return (SequenceMatcher(None, norm(r["Description"]), norm(e["Description"])).ratio()
                        + (norm(r["Batch_ID"]) == norm(e["Batch_ID"])))
            best = max(got, key=s, default=None)
            if best is None or s(best) < 0.6:
                misses.append(f"{name}: missing {e['Description']}")
                continue
            got.remove(best)
            d = norm(best["Description"]) == norm(e["Description"])
            b = norm(best["Batch_ID"]) == norm(e["Batch_ID"])
            n["description_ok"] += d
            n["batch_ok"] += b
            if not (d and b):
                misses.append(f"{name}: wanted {e['Description']} / {e['Batch_ID']}, "
                              f"got {best['Description']} / {best['Batch_ID']}")
                if not best["flags"] and not p["flags"]:
                    n["wrong_but_unflagged"] += 1
        for r in got:
            misses.append(f"{name}: extra row {r['Description']}")
            if not r["flags"] and not p["flags"]:
                n["wrong_but_unflagged"] += 1
    n["wrong_but_unflagged"] += 0
    return {"counts": dict(n), "misses": misses}


# ---------------------------------------------------------------- command line

def read_offline(path: Path, hospital_gstin: Optional[str]) -> list:
    import offline

    if path.suffix.lower() == ".pdf":
        return offline.read_pdf_twice(path, hospital_gstin)
    return [(path.name, *offline.read_image_twice(load_image(path), hospital_gstin))]


def extract(src: Path, out: Path, engine: str, model: str = MODEL, hospital_gstin: Optional[str] = None) -> int:
    if engine == "claude":
        import anthropic

    files = sorted(p for p in ([src] if src.is_file() else src.rglob("*"))
                   if p.suffix.lower() in IMAGE_TYPES | {".pdf"})
    if not files:
        print(f"No bills found in {src}")
        return 1
    if engine == "claude":
        client = anthropic.Anthropic()
        stop_errors = (anthropic.AuthenticationError, anthropic.PermissionDeniedError)
    else:
        stop_errors = ()
    pages, failed = [], []
    for f in files:
        try:
            for label, a, b in (read_twice(client, f, model) if engine == "claude" else read_offline(f, hospital_gstin)):
                pages.append(check_page(label, a, b))
            print(f"{f.name}: ok", flush=True)
        except stop_errors as e:
            print(f"API key problem: {e.message}")
            return 2
        except ModuleNotFoundError as e:
            print(f"{e}. Run: pip install -r requirements.txt")
            return 2
        except Exception as e:  # one unreadable bill must not lose the others
            if engine == "claude" and isinstance(e, TypeError) and "authentication" in str(e):
                print("No API key found. Set ANTHROPIC_API_KEY and run again.")
                return 2
            failed.append({"file": f.name, "error": f"{type(e).__name__}: {e}"})
            print(f"{f.name}: FAILED {e}", flush=True)
    invoices = group_invoices(pages)
    ready, review = split_ready(invoices)
    for x in failed:
        review.append({"Invoice_no": None, "Description": None, "Batch_ID": None, "supplier": None,
                       "file": x["file"], "reason": f"could not read file: {x['error']}"})
    out.mkdir(parents=True, exist_ok=True)
    (out / "items.json").write_text(json.dumps(ready, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "details.json").write_text(
        json.dumps({"pages": pages, "invoices": invoices, "failed": failed}, indent=2, ensure_ascii=False),
        encoding="utf-8")
    with open(out / "review.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, ["Invoice_no", "Description", "Batch_ID", "supplier", "file", "reason"])
        w.writeheader()
        w.writerows(review)
    print(f"{len(ready)} rows ready, {len(review)} for review, {len(failed)} files failed -> {out}")
    return 3 if failed else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("source", type=Path)
    e.add_argument("--out", type=Path, default=Path("out"))
    e.add_argument("--engine", choices=["offline", "claude"], default="offline",
                   help="offline is free and local; claude needs ANTHROPIC_API_KEY and is paid")
    e.add_argument("--hospital-gstin", help="the hospital's own GSTIN, so the other one on the bill is the supplier's")
    e.add_argument("--model", default=MODEL, help="model for --engine claude")
    s = sub.add_parser("score")
    s.add_argument("details", type=Path)
    s.add_argument("expected", type=Path)
    a = ap.parse_args()
    if a.cmd == "extract":
        return extract(a.source, a.out, a.engine, a.model, a.hospital_gstin)
    res = score(json.loads(a.details.read_text("utf-8")), json.loads(a.expected.read_text("utf-8")))
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
