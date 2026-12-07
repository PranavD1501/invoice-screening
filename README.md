# Multimodal Invoice Fraud-Risk Screening

This BE project screens single-page English-language invoices for field tampering and internal inconsistencies. It produces evidence for human review. The preliminary demo implements visual, text, layout, and logic checks with static fusion. The final system will compare trained branches and adaptive fusion against fixed baselines.

## Run the small trained-model demo

This mode uses a frozen ImageNet ResNet-18 with a trained classifier over amount-row crops, frozen MiniLM embeddings plus a field-validation feature with a trained text classifier, an eight-unit MLP for layout, and decimal arithmetic for logic. A logistic regression learns static fusion on a different synthetic template from the branch models. The results are review scores for the controlled demo.

```powershell
python -m pip install -r requirements.txt
python scripts/train_demo_models.py
python -m invoice_screening.web --port 8001 --model-dir artifacts/demo-models
```

Open http://127.0.0.1:8001 and upload a one-page invoice PDF. First-time training may download ResNet-18 and MiniLM weights. The trainer uses 64 synthetic examples for the branches, 16 for fusion, and 16 on a separate held-out template for a smoke evaluation. Load model files you trained locally.

The default extraction uses the PDF text layer. To try the same trained heads on a scanned PDF, enable PaddleOCR. The first run downloads the OCR models, and OCR adds CPU processing time per page.

```powershell
python -m pip install -e ".[ocr]"
python -m invoice_screening.web --port 8001 --ocr --model-dir artifacts/demo-models
```

To train and evaluate directly on OCR-derived features, use a separate model directory:

```powershell
python scripts/train_demo_models.py --ocr --output artifacts/demo-models-ocr
python -m invoice_screening.web --port 8001 --ocr --model-dir artifacts/demo-models-ocr
```

## Run the rule-based baseline

To open the local interface:

```powershell
python -m pip install -e ".[web]"
python scripts/generate_demo_invoices.py
invoice-screening-web
```

Open http://127.0.0.1:8000 and upload `data/generated/demo/combined.pdf`. The interface shows the invoice preview, evidence highlights, four branch scores, and fused score. Uploads are processed in memory.

For the CLI, run from the repo root in PowerShell:

```powershell
python -m pip install -e ".[pdf]"
python scripts/generate_demo_invoices.py
invoice-screening screen data/generated/demo/clean.pdf
invoice-screening screen data/generated/demo/combined.pdf
```

The JSON output includes each branch's score, its evidence, and a fused score. Evidence boxes are in PDF points on the unrotated page, with the origin at the top left.

| Branch | Preliminary check |
|---|---|
| Visual | Render the amount rows and flag a row whose median background brightness differs from its peers. |
| Text | Check that required fields are present and that amount and date values follow the expected formats. |
| Layout | Check for duplicate fields and compare the left edges of the amount rows. |
| Logic | Compare the printed total with subtotal plus tax. |

Fusion averages the available branch scores with equal weights. A branch with insufficient evidence returns `null`, which is omitted from the average. The fused score is a heuristic review indicator.

This version uses the PDF text layer. It expects one page and labeled fields such as `Subtotal: INR 1000.00`, `Tax: INR 150.00`, `Grand Total: INR 1150.00`, `Invoice Number: DEMO-001`, and `Invoice Date: 2026-12-06`. Scanned PDFs and image uploads require OCR integration. Legitimate styling can trigger the visual and layout rules. The generated PDFs exercise individual branches and are intended for smoke checks.

## Run the arithmetic baseline

From the repo root in PowerShell:

```powershell
$env:PYTHONPATH = "src"
python -m invoice_screening.cli check-total --subtotal 1000.00 --tax 150.00 --total 1250.00
```

The example returns `mismatch` with an expected total of `1150.00` and a discrepancy of `100.00`. Leave an unreadable field out to receive an `inconclusive` result. Amounts are compared to within one paisa. The CLI runs on the Python standard library.

## Repository layout

| Path | Purpose |
|---|---|
| `src/invoice_screening/baseline/arithmetic.py` | Decimal arithmetic check for subtotal, tax, and total |
| `src/invoice_screening/baseline/screening.py` | PDF extraction, four evidence scores, and static fusion |
| `src/invoice_screening/cli.py` | Command-line entry point |
| `scripts/generate_demo_invoices.py` | Generate clean, single-branch, and combined fixtures |
| `pyproject.toml` | Python package and console script configuration |
| `data/generated/` | Reserved for locally generated synthetic invoices and manifests |
| `artifacts/` | Reserved for local checkpoints and evaluation outputs |

## Implementation order

1. Generate synthetic invoices and a manifest with source invoice IDs, template IDs, separate visual-edit and arithmetic-mismatch labels, and affected field boxes. Group variants by source and hold out entire templates.
2. Add PaddleOCR for scans and images, and carry confidence and bounding boxes through field extraction.
3. Train a small visual classifier on frozen ResNet-18 features and compare each branch and the equal-weight baseline with learned static fusion across all four signals.
4. Connect an upload screen and show scores alongside the relevant invoice evidence.
5. Add text and layout features, train four-branch static and adaptive fusion models, and evaluate detection and field localization on the held-out templates.
