import base64
import io
import json
from pathlib import Path

import fitz
import pillow_heif
import pytest
from PIL import Image

import bill_ocr as bo


def row(d, b, **k):
    return bo.Row(description=d, batch_id=b, description_uncertain=k.get("du", False),
                  batch_uncertain=k.get("bu", False), batch_cut_off=k.get("cut", False))


def page(rows, inv="INV1", gst=None, n=None, bar=None, rot=0):
    return bo.Page(rotation_to_upright=rot, supplier_name="S", supplier_gstin=gst, invoice_no=inv,
                   invoice_no_barcode_text=bar, order_no=None, page_no=None, declared_item_count=n, items=rows)


def run(*pages):
    return bo.split_ready(bo.group_invoices([bo.check_page(f"p{i}.jpg", a, b) for i, (a, b) in enumerate(pages)]))


def same(p):
    return (p, p)


def test_output_shape_is_exactly_the_three_fields():
    ready, review = run(same(page([row("CARMICIDE + 100ML", "26AV0020")], inv="2600073004052")))
    assert ready == [{"Invoice_no": "2600073004052", "Description": "CARMICIDE + 100ML", "Batch_ID": "26AV0020"}]
    assert review == []


@pytest.mark.parametrize("g", ["32AAJFV7410N1ZW", "32AAIFA5284A1ZX", "32AAVFT0120H1ZE", "32AAHFB4372R1Z3",
                               "32AAATC2919G2Z5", "32AAFFB5138D1Z0", "32AAEFJ1467A1ZZ"])
def test_gstin_printed_on_sample_bills(g):
    assert bo.gstin_ok(g)
    assert not bo.gstin_ok(g[:-1] + ("A" if g[-1] != "A" else "B"))


@pytest.mark.parametrize("b,bad", [("26AV0020", False), ("DF 2630", False), ("26011345", False), ("04012142", False),
                                   ("SPHT-027", False), (None, True), ("ECA0226001A:", True), ("06-28", True),
                                   ("202.41", True), ("30049099", True), ("K", True)])
def test_batch_rules(b, bad):
    assert bool(bo.batch_problems(b)) is bad


def test_batch_disagreement_goes_to_review():
    ready, review = run((page([row("ALEX", "T3260020")]), page([row("ALEX", "73260020")])))
    assert not ready and "batch reads differ" in review[0]["reason"]


def test_strength_disagreement_goes_to_review():
    ready, review = run((page([row("RAMCOR 25MG", "B123")]), page([row("RAMCOR 2.5MG", "B123")])))
    assert not ready and "description reads differ" in review[0]["reason"]


@pytest.mark.parametrize("k", ["bu", "du", "cut"])
def test_uncertain_row_goes_to_review(k):
    ready, review = run(same(page([row("A", "B123", **{k: True})])))
    assert not ready and len(review) == 1


def test_missing_invoice_number_blocks_every_row():
    ready, review = run(same(page([row("A", "B123"), row("C", "D456")], inv=None)))
    assert not ready and len(review) == 2


def test_barcode_text_mismatch_blocks():
    ready, _ = run(same(page([row("A", "B123")], inv="26000730047029", bar="*26000730047028*")))
    assert not ready


def test_row_missed_by_one_read_blocks():
    ready, review = run((page([row("A", "B123")]), page([row("A", "B123"), row("NEW", "Z999")])))
    assert not ready and any("one read only" in r["reason"] for r in review)


def test_pages_join_and_repeat_photo_is_dropped():
    p1, p2 = page([row("A", "B123"), row("A", "B124")]), page([row("C", "D456")], n=3)
    ready, review = run(same(p1), same(p2), same(p1), same(p2))
    assert len(ready) == 3 and not review


def test_missing_page_is_caught_by_item_count():
    ready, review = run(same(page([row("C", "D456")], n=3)))
    assert not ready and "bill says 3 items, 1 read" in review[0]["reason"]


def test_same_number_from_two_suppliers_stays_apart():
    a, b = page([row("A", "B123")], gst="32AAJFV7410N1ZW"), page([row("A", "B123")], gst="32AAIFA5284A1ZX")
    assert len(run(same(a), same(b))[0]) == 2


def test_two_identical_rows_on_one_page_are_kept():
    assert len(run(same(page([row("A", "B123"), row("A", "B123")], n=2)))[0]) == 2


def test_all_sample_answers_through_the_pipeline():
    f = Path(__file__).parent / "samples" / "expected.json"
    if not f.exists():
        pytest.skip("samples not present")
    exp = json.loads(f.read_text("utf-8"))
    pages = []
    for name, e in exp.items():
        p = page([row(i["Description"], i["Batch_ID"]) for i in e["items"]], inv=e["Invoice_no"],
                 n=25 if name == "IMG_6615.HEIC" else None)
        pages.append(bo.check_page(name, p, p))
    ready, review = bo.split_ready(bo.group_invoices(pages))
    assert sum(r["Invoice_no"] == "26000730047027" for r in ready) == 25
    assert {r["file"] for r in review} == {"IMG_6608.HEIC", "IMG_6616.HEIC", "IMG_6625.HEIC"}
    s = bo.score({"pages": pages}, exp)
    assert not s["misses"] and s["counts"]["batch_ok"] == s["counts"]["rows_expected"]
    pages[3]["rows"][0]["Batch_ID"] = "X"
    assert bo.score({"pages": pages}, exp)["counts"]["wrong_but_unflagged"] == 1


class FakeClient:
    """Stands in for the API and records what would be sent."""

    def __init__(self, result, stop="end_turn"):
        self.calls, self.result, self.stop = [], result, stop
        self.beta = self
        self.messages = self

    def parse(self, **k):
        self.calls.append(k)
        return type("R", (), {"stop_reason": self.stop, "parsed_output": self.result})()


def test_heic_is_converted_shrunk_and_turned_upright_for_second_read(tmp_path):
    pillow_heif.register_heif_opener()
    f = tmp_path / "a.heic"
    im = Image.new("RGB", (4032, 3024), "white")
    im.paste("red", (0, 0, 400, 400))  # top-left marker
    im.save(f, "HEIF")
    c = FakeClient(page([row("A", "B123")], rot=90))
    bo.read_twice(c, f, "m")
    imgs = [Image.open(io.BytesIO(base64.b64decode(k["messages"][0]["content"][0]["source"]["data"])))
            for k in c.calls]
    assert [i.format for i in imgs] == ["JPEG", "JPEG"]
    assert imgs[0].size == (2576, 1932) and imgs[1].size == (1932, 2576)
    r, g, b = imgs[1].getpixel((1900, 30))  # clockwise turn moves top-left to top-right
    assert r > 200 and g < 80


def test_pdf_sends_one_page_at_a_time(tmp_path):
    f = tmp_path / "a.pdf"
    with fitz.open() as d:
        d.new_page()
        d.new_page()
        d.save(f)
    c = FakeClient(page([row("A", "B123")]))
    assert [x[0] for x in bo.read_twice(c, f, "m")] == ["a.pdf#1", "a.pdf#2"] and len(c.calls) == 4


def test_refusal_or_truncation_is_an_error():
    with pytest.raises(RuntimeError):
        bo.read_page(FakeClient(None, "max_tokens"), {}, "m")


def test_request_is_valid_for_the_installed_sdk():
    """Send through the real SDK to a fake server, so a wrong parameter or schema fails here."""
    import anthropic
    import httpx2

    seen = {}
    answer = page([row("CARMICIDE + 100ML", "26AV0020")], inv="2600073004052").model_dump_json()

    def server(req):
        seen.update(json.loads(req.content), beta=req.headers["anthropic-beta"])
        return httpx2.Response(200, json={
            "id": "msg_1", "type": "message", "role": "assistant", "model": bo.MODEL, "stop_reason": "end_turn",
            "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1},
            "content": [{"type": "text", "text": answer}]})

    c = anthropic.Anthropic(api_key="test", http_client=httpx2.Client(transport=httpx2.MockTransport(server)))
    got = bo.read_page(c, bo.image_block(Image.new("RGB", (50, 50))), bo.MODEL)
    assert got.items[0].batch_id == "26AV0020"
    assert seen["fallbacks"] == "default" and "server-side-fallback-2026-07-01" in seen["beta"]
    assert seen["output_config"]["effort"] == "high" and seen["output_config"]["format"]["type"] == "json_schema"
    assert seen["messages"][0]["content"][0]["source"]["media_type"] == "image/jpeg"


# ---------------------------------------------------------------- offline engine

def bill_pdf(path, rows, stacked=False):
    """A digital bill with joined-up cells, an advert and a not-supplied line, like the sample suppliers print."""
    with fitz.open() as d:
        p = d.new_page(width=842, height=595)

        def put(x, y, t):
            p.insert_text((x, y), t, fontsize=9)

        put(30, 40, "SOME AGENCIES")
        put(30, 55, "GSTIN: 32AAJFV7410N1ZW")
        put(300, 40, "Tax Inv.No.")
        put(370, 40, ": 2600073004052")
        put(300, 55, "Order No : 99887766")
        put(500, 55, "GSTIN:32AAATC2919G2Z5")
        if stacked:
            for x, t in ((30, "SI"), (60, "Description of Goods"), (300, "HSN/SAC"), (400, "Quantity")):
                put(x, 100, t)
            y = 120
            for i, (n, b) in enumerate(rows, 1):
                put(30, y, str(i)), put(60, y, n), put(300, y, "30049099"), put(400, y, "10 strip")
                put(75, y + 12, f"Batch : {b}"), put(75, y + 24, "Expiry : 31-Mar-28"), put(75, y + 36, "Intas")
                y += 52
        else:
            for x, t in ((30, "Mfac"), (70, "Rack"), (110, "Item Description"), (290, "Pack"), (330, "HSN/SAC"),
                         (385, "Qty"), (420, "Batch"), (500, "Exp"), (560, "M.R.P")):
                put(x, 100, t)
            y = 120
            for n, b in rows:
                for x, t in ((30, "CIP"), (70, "A123"), (110, n), (290, "10S"), (330, "30049099"), (385, "20"),
                             (420, b), (500, "05-28"), (560, "107.76")):
                    put(x, y, t)
                y += 16
            put(110, y, "NON SUPPLIED ITEMS:  POTRATE MB6 TAB")
        put(30, 400, f"Tot Items: {len(rows)}")
        put(30, 415, "CELLCEPT-500 MG, MIRCERA AVAILABLE WITH US")
        d.save(path)


ROWS = [("CARMICIDE + 100ML", "26AV0020"), ("RAMCOR CAPS 2.5MG", "CRX0326002"), ("DEBRIN CRM (25X15G)-15gm", "DF 2630"),
        ("SG BLESS - 10", "185TSG005"), ("SG BLESS - 10", "185TSG002")]


@pytest.mark.parametrize("stacked", [False, True])
def test_offline_digital_pdf(tmp_path, stacked):
    f = tmp_path / "a.pdf"
    bill_pdf(f, ROWS, stacked)
    assert bo.extract(f, tmp_path / "out", "offline", hospital_gstin="32AAATC2919G2Z5") == 0
    got = json.loads((tmp_path / "out" / "items.json").read_text("utf-8"))
    assert got == [{"Invoice_no": "2600073004052", "Description": n, "Batch_ID": b} for n, b in ROWS]
    d = json.loads((tmp_path / "out" / "details.json").read_text("utf-8"))["pages"][0]
    assert d["gstin"] == "32AAJFV7410N1ZW" and d["declared"] == 5


@pytest.mark.parametrize("v,ok", [("2600073004052", True), ("SA26-27/10224", True), ("OH/26-27/04582", True),
                                  ("2600U73UU47U21", False), ("17-09-2026", False), ("16-Sep-26", False), ("N", False)])
def test_invoice_number_shapes(v, ok):
    import offline
    assert bool(offline.valid_invoice(v)) is ok


SAMPLES = Path(__file__).parent / "bills"


@pytest.mark.slow
@pytest.mark.skipif(not (SAMPLES / "IMG_6620.HEIC").exists(), reason="sample photos not present")
def test_offline_photos_never_pass_a_wrong_row(tmp_path):
    """The 10 sample photos end to end. Takes about 4 minutes."""
    assert bo.extract(SAMPLES, tmp_path, "offline", hospital_gstin="32AAATC2919G2Z5") == 0
    exp = json.loads((Path(__file__).parent / "samples" / "expected.json").read_text("utf-8"))
    c = bo.score(json.loads((tmp_path / "details.json").read_text("utf-8")), exp)["counts"]
    assert c["wrong_but_unflagged"] == 0
    assert c["batch_ok"] >= 76 and c["description_ok"] >= 76
