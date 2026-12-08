# Bill OCR

Reads purchase bills (HEIC, JPG, PNG, WebP, PDF) and returns, for each item:

```json
{"Invoice_no": "2600073004052", "Description": "CARMICIDE + 100ML", "Batch_ID": "26AV0020"}
```

The default engine is free and runs on this computer. There are no per-supplier templates: it finds the
description and batch columns from their headings, or the "Batch :" line under an item name.

## Run

```powershell
.venv\Scripts\python bill_ocr.py extract bills --out out --hospital-gstin <hospital GSTIN>
```

Takes about 18 seconds per photo on a laptop CPU. The OCR models download once, on the first run.

| Output | Contents |
|---|---|
| `out/items.json` | Rows that passed every check, in the shape above |
| `out/review.csv` | Rows a person must check, with the reason |
| `out/details.json` | Everything, plus GSTIN and source photo |

`--engine claude` uses the paid Claude API instead (needs `ANTHROPIC_API_KEY`). It has not been run on real bills.

## What sends a row to review

Each page is read twice, at two sizes with two different recognition models. A row is held back if:

- the two reads differ on the invoice number, description or batch, or on the number of rows
- the invoice number is out of frame, or does not match the GST QR code or the number printed between asterisks
- the batch is missing, unclear, cut off, or looks like an expiry date, HSN code or price
- a column edge runs through the middle of a word
- the rows do not add up to the bill's printed item count, where one is visible

## Accuracy so far

On the 10 sample photos (80 rows): 78 descriptions, 78 batches and 9 of 10 invoice results right. 42 rows were
released, all correct; 38 went to review, most because the invoice number was out of frame. The two batches counted as wrong
are cut off on the bill itself.

**These are the photos the engine was developed on, so expect lower figures on new bills.** To measure:

```powershell
.venv\Scripts\python bill_ocr.py score out\details.json samples\expected.json
```

`wrong_but_unflagged` is the number that matters: wrong rows the automation would have used.

## Test

```powershell
.venv\Scripts\python -m pytest -q
```

Add `-m "not slow"` to skip the sample photos.
