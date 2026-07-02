"""
Bill Intelligence System — offline Streamlit application.
Run: streamlit run app.py
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import DATA_DIR, MODELS_DIR, get_setting, load_settings
from src.extraction.pipeline import ExtractionPipeline
from src.models.confidence import confidence_color, confidence_label
from src.models.schemas import BillDocument, FieldValue
from src.training.trainer import LABELS, NERTrainer

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title=get_setting("ui.page_title", "Bill Intelligence System"),
    page_icon="🧾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown(
    """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .main-header {
        background: linear-gradient(135deg, #1e3a5f 0%, #0f172a 100%);
        padding: 1.5rem 2rem;s
        border-radius: 12px;
        margin-bottom: 1.5rem;
        color: white;
    }
    .main-header h1 { margin: 0; font-size: 1.8rem; font-weight: 700; }
    .main-header p { margin: 0.4rem 0 0; opacity: 0.85; font-size: 0.95rem; }
    .metric-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        text-align: center;
    }
    .conf-high { color: #16a34a; font-weight: 600; }
    .conf-medium { color: #ca8a04; font-weight: 600; }
    .conf-low { color: #ea580c; font-weight: 600; }
    .conf-very-low { color: #dc2626; font-weight: 600; }
    .validation-pass {
        background: #f0fdf4;
        border-left: 4px solid #22c55e;
        color: #166534;
        padding: 0.6rem 1rem;
        margin: 0.3rem 0;
        border-radius: 4px;
    }

    .validation-fail {
        background: #fef2f2;
        border-left: 4px solid #ef4444;
        color: #991b1b;
        padding: 0.6rem 1rem;
        margin: 0.3rem 0;
        border-radius: 4px;
    }

    .validation-warn {
        background: #fffbeb;
        border-left: 4px solid #f59e0b;
        color: #92400e;
        padding: 0.6rem 1rem;
        margin: 0.3rem 0;
        border-radius: 4px;
    }
    .offline-badge {
        display: inline-block;
        background: #059669;
        color: white;
        padding: 0.2rem 0.7rem;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-left: 0.5rem;
    }
    div[data-testid="stSidebar"] { background: #f1f5f9; }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def get_pipeline(model_path: str | None = None) -> ExtractionPipeline:
    return ExtractionPipeline(custom_model_path=model_path)


def conf_class(score: float) -> str:
    if score >= 0.85:
        return "conf-high"
    if score >= 0.65:
        return "conf-medium"
    if score >= 0.45:
        return "conf-low"
    return "conf-very-low"


def render_field_row(label: str, field: FieldValue) -> None:
    val = field.value or "—"
    score = field.confidence
    cls = conf_class(score)
    st.markdown(
        f"**{label}:** {val} &nbsp; "
        f'<span class="{cls}">({confidence_label(score)} · {score:.0%})</span>',
        unsafe_allow_html=True,
    )


def document_to_dataframe(doc: BillDocument) -> pd.DataFrame:
    rows = []
    field_map = {
        "Vendor": doc.vendor_name,
        "Vendor Address": doc.vendor_address,
        "Vendor Phone": doc.vendor_phone,
        "Vendor Email": doc.vendor_email,
        "Tax ID": doc.vendor_tax_id,
        "Invoice #": doc.invoice_number,
        "PO Number": doc.purchase_order,
        "Invoice Date": doc.invoice_date,
        "Due Date": doc.due_date,
        "Payment Terms": doc.payment_terms,
        "Bill To": doc.bill_to,
        "Ship To": doc.ship_to,
        "Currency": doc.currency,
        "Subtotal": doc.subtotal,
        "Tax": doc.tax_amount,
        "Discount": doc.discount,
        "Shipping": doc.shipping,
        "Total": doc.total_amount,
        "Payment Method": doc.payment_method,
    }
    for name, fv in field_map.items():
        rows.append(
            {
                "Field": name,
                "Value": fv.value or "",
                "Confidence": f"{fv.confidence:.0%}",
                "Source": fv.source,
            }
        )
    return pd.DataFrame(rows)


def render_validation_panel(doc: BillDocument) -> None:
    st.subheader("Validation Checks")
    for v in doc.validations:
        if v.passed:
            css = "validation-pass"
            icon = "✅"
        elif v.severity == "warning":
            css = "validation-warn"
            icon = "⚠️"
        else:
            css = "validation-fail"
            icon = "❌"
        st.markdown(
            f'<div class="{css}">{icon} <strong>{v.check}</strong>: {v.message}</div>',
            unsafe_allow_html=True,
        )


def render_extracted_document(doc: BillDocument) -> None:
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Overall Confidence", f"{doc.overall_confidence:.0%}")
    with col2:
        st.metric("OCR Confidence", f"{doc.ocr_confidence:.0%}")
    with col3:
        st.metric("Document Type", doc.document_type.replace("_", " ").title())
    with col4:
        passed = sum(1 for v in doc.validations if v.passed)
        st.metric("Validations Passed", f"{passed}/{len(doc.validations)}")

    tab_fields, tab_items, tab_raw, tab_export = st.tabs(
        ["Extracted Fields", "Line Items", "Raw OCR Text", "Export"]
    )

    with tab_fields:
        left, right = st.columns(2)
        with left:
            st.markdown("#### Vendor & Invoice")
            render_field_row("Vendor", doc.vendor_name)
            render_field_row("Address", doc.vendor_address)
            render_field_row("Phone", doc.vendor_phone)
            render_field_row("Email", doc.vendor_email)
            render_field_row("Tax ID", doc.vendor_tax_id)
            render_field_row("Invoice #", doc.invoice_number)
            render_field_row("PO Number", doc.purchase_order)
            render_field_row("Invoice Date", doc.invoice_date)
            render_field_row("Due Date", doc.due_date)
        with right:
            st.markdown("#### Amounts & Parties")
            render_field_row("Bill To", doc.bill_to)
            render_field_row("Ship To", doc.ship_to)
            render_field_row("Currency", doc.currency)
            render_field_row("Subtotal", doc.subtotal)
            render_field_row("Tax", doc.tax_amount)
            render_field_row("Discount", doc.discount)
            render_field_row("Shipping", doc.shipping)
            render_field_row("Total", doc.total_amount)
            render_field_row("Payment Terms", doc.payment_terms)
            render_field_row("Payment Method", doc.payment_method)

        st.markdown("---")
        render_validation_panel(doc)

    with tab_items:
        if doc.line_items:
            items_df = pd.DataFrame([li.model_dump() for li in doc.line_items])
            st.dataframe(items_df, use_container_width=True, hide_index=True)
        else:
            st.info("No line items detected. Try a clearer scan or add training data.")

    with tab_raw:
        st.text_area("OCR Output", doc.raw_text, height=400)

    with tab_export:
        export_data = doc.to_export_dict()
        json_str = json.dumps(export_data, indent=2)
        st.download_button(
            "Download JSON",
            json_str,
            file_name=f"bill_extract_{datetime.now():%Y%m%d_%H%M%S}.json",
            mime="application/json",
        )
        csv_buf = document_to_dataframe(doc).to_csv(index=False)
        st.download_button(
            "Download CSV (Fields)",
            csv_buf,
            file_name=f"bill_fields_{datetime.now():%Y%m%d_%H%M%S}.csv",
            mime="text/csv",
        )
        st.json(export_data)


def page_extract(pipeline: ExtractionPipeline) -> None:
    st.markdown("### Upload Document")
    max_mb = int(get_setting("ui.max_upload_mb", 25))
    formats = get_setting("ui.supported_formats", ["pdf", "png", "jpg", "jpeg"])
    type_list = [f".{f}" for f in formats]

    uploaded = st.file_uploader(
        f"Upload a bill, invoice, or receipt (max {max_mb} MB)",
        type=[f.lstrip(".") for f in type_list],
        help="All processing runs locally on your machine. No data leaves your device.",
    )

    use_sample = st.checkbox("Use built-in sample invoice (for demo without upload)")

    if use_sample:
        sample_path = DATA_DIR / "samples" / "sample_invoice.txt"
        if sample_path.exists():
            text = sample_path.read_text(encoding="utf-8")
            with st.spinner("Processing sample invoice..."):
                doc = pipeline.process_text(text, filename="sample_invoice.txt")
            st.session_state["last_doc"] = doc
            render_extracted_document(doc)
        return

    if uploaded:
        file_bytes = uploaded.read()
        size_mb = len(file_bytes) / (1024 * 1024)
        if size_mb > max_mb:
            st.error(f"File too large ({size_mb:.1f} MB). Maximum is {max_mb} MB.")
            return

        col_prev, col_result = st.columns([1, 1.2])
        with col_prev:
            st.markdown("#### Document Preview")
            ext = Path(uploaded.name).suffix.lower()
            if ext in {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tiff"}:
                st.image(file_bytes, use_container_width=True)
            elif ext == ".pdf":
                st.info("PDF uploaded — text/OCR extraction will run on all pages.")
                st.caption(f"File: **{uploaded.name}** ({size_mb:.2f} MB)")
            else:
                st.caption(f"File: **{uploaded.name}**")

        with col_result:
            with st.spinner("Extracting bill intelligence locally..."):
                try:
                    doc = pipeline.process_bytes(file_bytes, uploaded.name)
                    st.session_state["last_doc"] = doc
                except Exception as exc:
                    st.error(f"Processing failed: {exc}")
                    st.info(
                        "Ensure Tesseract OCR is installed for scanned documents. "
                        "See README for setup instructions."
                    )
                    return

        render_extracted_document(doc)


def page_batch(pipeline: ExtractionPipeline) -> None:
    st.markdown("### Batch Processing")
    files = st.file_uploader(
        "Upload multiple documents",
        type=["pdf", "png", "jpg", "jpeg", "tiff", "bmp", "webp"],
        accept_multiple_files=True,
    )
    if not files:
        st.info("Upload multiple bills to process them in one batch.")
        return

    if st.button("Process All", type="primary"):
        results = []
        progress = st.progress(0)
        for i, f in enumerate(files):
            try:
                doc = pipeline.process_bytes(f.read(), f.name)
                export = doc.to_export_dict()
                results.append(
                    {
                        "Filename": f.name,
                        "Vendor": doc.vendor_name.value,
                        "Invoice #": doc.invoice_number.value,
                        "Date": doc.invoice_date.value,
                        "Total": doc.total_amount.value,
                        "Confidence": f"{doc.overall_confidence:.0%}",
                        "Type": doc.document_type,
                    }
                )
            except Exception as exc:
                results.append(
                    {
                        "Filename": f.name,
                        "Vendor": f"ERROR: {exc}",
                        "Invoice #": "",
                        "Date": "",
                        "Total": "",
                        "Confidence": "0%",
                        "Type": "error",
                    }
                )
            progress.progress((i + 1) / len(files))

        st.success(f"Processed {len(files)} document(s).")
        st.dataframe(pd.DataFrame(results), use_container_width=True, hide_index=True)

        batch_json = json.dumps(
            [st.session_state.get("last_doc", {})], default=str, indent=2
        )
        st.download_button(
            "Download Batch Summary (JSON)",
            batch_json,
            file_name=f"batch_{datetime.now():%Y%m%d_%H%M%S}.json",
            mime="application/json",
        )


def page_training() -> None:
    st.markdown("### Model Training & Fine-Tuning")
    st.caption(
        "Train a local spaCy NER model on your annotated bills. "
        "No cloud APIs — all training runs on your machine."
    )

    trainer = NERTrainer()
    annot_path = DATA_DIR / "training" / "annotations.json"

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Supported Entity Labels")
        st.code(", ".join(LABELS), language=None)

    with col2:
        st.markdown("#### Annotation Format")
        st.code(
            '[{"text": "...", "entities": [[start, end, "LABEL"], ...]}]',
            language="json",
        )

    if annot_path.exists():
        data = json.loads(annot_path.read_text(encoding="utf-8"))
        st.markdown(f"**Training samples loaded:** {len(data)}")
        with st.expander("View annotations"):
            st.json(data)

    model_name = st.text_input("Output model name", value="bill_ner_v1")
    base_model = st.selectbox("Base spaCy model", ["en_core_web_sm", "en_core_web_md"])
    n_iter = st.slider("Training iterations", 10, 100, 30)

    if st.button("Start Training", type="primary"):
        trainer.n_iter = n_iter
        with st.spinner("Training local NER model..."):
            try:
                out = trainer.train(annot_path, output_name=model_name, base_model=base_model)
                st.success(f"Model saved to: `{out}`")
                st.info("Select the new model in the sidebar to use it for extraction.")
            except Exception as exc:
                st.error(str(exc))
                st.markdown(
                    """
**Setup required:**
```bash
python -m spacy download en_core_web_sm
```
"""
                )

    st.markdown("---")
    st.markdown("#### Saved Models")
    models = trainer.list_models()
    if models:
        st.dataframe(pd.DataFrame(models), use_container_width=True, hide_index=True)
    else:
        st.info("No custom models yet. Train one above or place a spaCy model in `models/`.")

    if st.button("Export annotation template"):
        template_path = DATA_DIR / "training" / "template.json"
        trainer.export_template(template_path)
        st.success(f"Template written to {template_path}")


def page_settings() -> None:
    st.markdown("### System Settings")
    settings = load_settings()
    st.json(settings)

    st.markdown("---")
    st.markdown("#### Paths")
    st.code(f"Project root: {ROOT}\nModels: {MODELS_DIR}\nData: {DATA_DIR}")

    st.markdown("---")
    st.markdown("#### Offline Guarantee")
    st.markdown(
        """
| Component | Technology | Network |
|-----------|-----------|---------|
| PDF parsing | PyMuPDF | Local |
| OCR | Tesseract | Local |
| NER (optional) | spaCy | Local |
| Field extraction | Regex + heuristics | Local |
| UI | Streamlit | Local |

**Zero external API calls** during extraction or training.
"""
    )


def main() -> None:
    st.markdown(
        """
<div class="main-header">
    <h1>🧾 Bill Intelligence System </h1>
    <p>AI-powered extraction of invoices, bills, receipts & purchase documents</p>
</div>
""",
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.image(
            "https://img.icons8.com/fluency/96/invoice.png",
            width=64,
        )
        st.markdown("### Navigation")
        page = st.radio(
            "Go to",
            ["Extract", "Batch Process", "Training", "Settings"],
            label_visibility="collapsed",
        )

        st.markdown("---")
        st.markdown("### Model")
        trainer = NERTrainer()
        models = trainer.list_models()
        model_options = ["Default (regex + spaCy sm)"] + [m["name"] for m in models]
        selected = st.selectbox("Active model", model_options)
        model_path = None
        if selected != "Default (regex + spaCy sm)":
            model_path = str(MODELS_DIR / selected)

        st.markdown("---")
        st.caption("v1.0.0 · All processing on-device")

    pipeline = get_pipeline(model_path)

    if page == "Extract":
        page_extract(pipeline)
    elif page == "Batch Process":
        page_batch(pipeline)
    elif page == "Training":
        page_training()
    else:
        page_settings()


if __name__ == "__main__":
    main()
