from __future__ import annotations

from pathlib import Path
from typing import Optional

from src.extraction.field_extractor import FieldExtractor
from src.extraction.line_items import LineItemParser
from src.extraction.validators import BillValidator
from src.models.confidence import compute_overall_confidence
from src.models.schemas import BillDocument, FieldValue
from src.ocr.engine import OCREngine, OCRResult

try:
    import spacy
except ImportError:
    spacy = None


class ExtractionPipeline:
    def __init__(self, custom_model_path: Optional[str] = None) -> None:
        self.ocr = OCREngine()
        self.field_extractor = FieldExtractor()
        self.line_item_parser = LineItemParser()
        self.validator = BillValidator()
        self.nlp = self._load_spacy(custom_model_path)

    def _load_spacy(self, custom_model_path: Optional[str]):
        if spacy is None:
            return None
        if custom_model_path and Path(custom_model_path).exists():
            try:
                return spacy.load(custom_model_path)
            except Exception:
                pass
        try:
            return spacy.load("en_core_web_sm")
        except OSError:
            return None

    def process_bytes(self, file_bytes: bytes, filename: str) -> BillDocument:
        ocr_result = self.ocr.process_file(file_bytes, filename)
        return self.process_text(ocr_result.full_text, ocr_result, filename)

    def process_text(
        self,
        text: str,
        ocr_result: Optional[OCRResult] = None,
        filename: str = "",
    ) -> BillDocument:
        fields = self.field_extractor.extract(text)
        if self.nlp:
            fields = self._enhance_with_ner(text, fields)

        line_items = self.line_item_parser.parse(text)

        doc = BillDocument(
            document_type=fields.pop("document_type", FieldValue(value="bill")).value or "bill",
            vendor_name=fields.get("vendor_name", FieldValue()),
            vendor_address=fields.get("vendor_address", FieldValue()),
            vendor_phone=fields.get("vendor_phone", FieldValue()),
            vendor_email=fields.get("vendor_email", FieldValue()),
            vendor_tax_id=fields.get("vendor_tax_id", FieldValue()),
            invoice_number=fields.get("invoice_number", FieldValue()),
            purchase_order=fields.get("purchase_order", FieldValue()),
            invoice_date=fields.get("invoice_date", FieldValue()),
            due_date=fields.get("due_date", FieldValue()),
            payment_terms=fields.get("payment_terms", FieldValue()),
            bill_to=fields.get("bill_to", FieldValue()),
            ship_to=fields.get("ship_to", FieldValue()),
            currency=fields.get("currency", FieldValue()),
            subtotal=fields.get("subtotal", FieldValue()),
            tax_amount=fields.get("tax_amount", FieldValue()),
            discount=fields.get("discount", FieldValue()),
            shipping=fields.get("shipping", FieldValue()),
            total_amount=fields.get("total_amount", FieldValue()),
            payment_method=fields.get("payment_method", FieldValue()),
            notes=fields.get("notes", FieldValue()),
            line_items=line_items,
            raw_text=text,
            ocr_confidence=ocr_result.average_confidence if ocr_result else 0.9,
            metadata={
                "filename": filename,
                "page_count": len(ocr_result.pages) if ocr_result else 1,
                "ocr_warnings": ocr_result.warnings if ocr_result else [],
                "ner_enabled": self.nlp is not None,
            },
        )

        doc.validations = self.validator.validate(doc)
        doc.overall_confidence = compute_overall_confidence(doc)
        return doc

    def _enhance_with_ner(
        self, text: str, fields: dict[str, FieldValue]
    ) -> dict[str, FieldValue]:
        if not self.nlp:
            return fields

        doc = self.nlp(text[:10000])
        orgs = [ent.text for ent in doc.ents if ent.label_ == "ORG"]
        dates = [ent.text for ent in doc.ents if ent.label_ == "DATE"]
        money = [ent.text for ent in doc.ents if ent.label_ == "MONEY"]
        gpe = [ent.text for ent in doc.ents if ent.label_ in {"GPE", "LOC"}]

        if orgs and (not fields["vendor_name"].value or fields["vendor_name"].confidence < 0.7):
            fields["vendor_name"] = FieldValue(
                value=orgs[0],
                confidence=max(fields["vendor_name"].confidence, 0.78),
                source="spacy_ner",
            )

        if dates and not fields["invoice_date"].value:
            fields["invoice_date"] = FieldValue(
                value=dates[0], confidence=0.7, source="spacy_ner"
            )

        if money and not fields["total_amount"].value:
            fields["total_amount"] = FieldValue(
                value=money[-1], confidence=0.68, source="spacy_ner"
            )

        if gpe and not fields["vendor_address"].value:
            fields["vendor_address"] = FieldValue(
                value=gpe[0], confidence=0.5, source="spacy_ner"
            )

        return fields
