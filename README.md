# Bill Intelligence System

Production-ready, **fully offline** AI system for reading bills, invoices, receipts, and purchase documents. Extracts structured data with confidence scores and validation — no external API calls.

## Features

- **100% local processing** — OCR, NLP, and extraction run on your machine
- **Multi-format support** — PDF, PNG, JPG, TIFF, BMP, WebP
- **Structured extraction** — vendor, dates, amounts, tax IDs, line items, parties
- **Confidence scores** — per-field and overall document confidence
- **Validation checks** — arithmetic, required fields, date/tax ID format
- **Fine-tuning** — train custom spaCy NER models on your annotated bills
- **Professional Streamlit UI** — upload, batch process, export JSON/CSV

## Quick Start

### 1. Prerequisites

Install **Tesseract OCR** (required for scanned documents):

- **Windows:** Download from [UB-Mannheim/tesseract](https://github.com/UB-Mannheim/tesseract/wiki) and add to PATH, or set path in `config/settings.yaml`
- **macOS:** `brew install tesseract`
- **Linux:** `sudo apt install tesseract-ocr`

### 2. Install Python dependencies

```bash
cd "bill-intelligence-system"
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate

pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### 3. Run the app

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

## Project Structure

```
bill-intelligence-system/
├── app.py                 # Streamlit application
├── requirements.txt
├── config/
│   └── settings.yaml      # OCR, validation, training config
├── src/
│   ├── ocr/               # PyMuPDF + Tesseract OCR
│   ├── extraction/        # Field extraction, line items, validators
│   ├── models/            # Schemas, confidence scoring
│   └── training/          # spaCy NER fine-tuning
├── data/
│   ├── samples/           # Demo invoice text
│   └── training/          # NER annotations
└── models/                # Saved custom models
```

## Usage

1. **Extract** — Upload a bill or use the built-in sample invoice
2. **Batch Process** — Upload multiple documents at once
3. **Training** — Fine-tune NER on `data/training/annotations.json`
4. **Settings** — View configuration and offline architecture

## Training Custom Models

Annotate bills in JSON format:

```json
[
  {
    "text": "ACME Corp Invoice # INV-001 Date: 01/01/2024 Total: $100",
    "entities": [
      [0, 9, "VENDOR"],
      [20, 28, "INVOICE_NO"],
      [36, 46, "INVOICE_DATE"],
      [54, 58, "TOTAL"]
    ]
  }
]
```

Entity labels: `VENDOR`, `INVOICE_NO`, `INVOICE_DATE`, `DUE_DATE`, `TOTAL`, `TAX`, `SUBTOTAL`, `BILL_TO`, `TAX_ID`, `CURRENCY`.

Train via the **Training** tab in the app or programmatically:

```python
from pathlib import Path
from src.training.trainer import NERTrainer

trainer = NERTrainer()
trainer.train(Path("data/training/annotations.json"), output_name="my_bill_model")
```

## Configuration

Edit `config/settings.yaml` to adjust:

- Tesseract path and languages
- Confidence thresholds
- Validation rules (required fields, amount tolerance)
- Training hyperparameters

## Extracted Fields

| Category | Fields |
|----------|--------|
| Vendor | Name, address, phone, email, tax ID |
| Invoice | Number, PO, date, due date, payment terms |
| Parties | Bill to, ship to |
| Amounts | Subtotal, tax, discount, shipping, total, currency |
| Line items | Description, qty, unit price, amount |
| Other | Payment method, notes, document type |

## License

MIT
