from __future__ import annotations

from datetime import date
from typing import Any, Optional

from pydantic import BaseModel, Field


class FieldValue(BaseModel):
    value: Optional[str] = None
    confidence: float = 0.0
    source: str = "heuristic"
    raw_match: Optional[str] = None


class LineItem(BaseModel):
    description: str = ""
    quantity: Optional[float] = None
    unit_price: Optional[float] = None
    amount: Optional[float] = None
    tax_rate: Optional[float] = None
    confidence: float = 0.0


class ValidationResult(BaseModel):
    check: str
    passed: bool
    message: str
    severity: str = "info"  # info | warning | error


class BillDocument(BaseModel):
    document_type: str = "invoice"
    vendor_name: FieldValue = Field(default_factory=FieldValue)
    vendor_address: FieldValue = Field(default_factory=FieldValue)
    vendor_phone: FieldValue = Field(default_factory=FieldValue)
    vendor_email: FieldValue = Field(default_factory=FieldValue)
    vendor_tax_id: FieldValue = Field(default_factory=FieldValue)

    invoice_number: FieldValue = Field(default_factory=FieldValue)
    purchase_order: FieldValue = Field(default_factory=FieldValue)
    invoice_date: FieldValue = Field(default_factory=FieldValue)
    due_date: FieldValue = Field(default_factory=FieldValue)
    payment_terms: FieldValue = Field(default_factory=FieldValue)

    bill_to: FieldValue = Field(default_factory=FieldValue)
    ship_to: FieldValue = Field(default_factory=FieldValue)

    currency: FieldValue = Field(default_factory=FieldValue)
    subtotal: FieldValue = Field(default_factory=FieldValue)
    tax_amount: FieldValue = Field(default_factory=FieldValue)
    discount: FieldValue = Field(default_factory=FieldValue)
    shipping: FieldValue = Field(default_factory=FieldValue)
    total_amount: FieldValue = Field(default_factory=FieldValue)

    line_items: list[LineItem] = Field(default_factory=list)
    payment_method: FieldValue = Field(default_factory=FieldValue)
    notes: FieldValue = Field(default_factory=FieldValue)

    overall_confidence: float = 0.0
    ocr_confidence: float = 0.0
    validations: list[ValidationResult] = Field(default_factory=list)
    raw_text: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)

    def to_export_dict(self) -> dict[str, Any]:
        def fv(field: FieldValue) -> dict[str, Any]:
            return {"value": field.value, "confidence": round(field.confidence, 3)}

        return {
            "document_type": self.document_type,
            "vendor": {
                "name": fv(self.vendor_name),
                "address": fv(self.vendor_address),
                "phone": fv(self.vendor_phone),
                "email": fv(self.vendor_email),
                "tax_id": fv(self.vendor_tax_id),
            },
            "invoice": {
                "number": fv(self.invoice_number),
                "purchase_order": fv(self.purchase_order),
                "date": fv(self.invoice_date),
                "due_date": fv(self.due_date),
                "payment_terms": fv(self.payment_terms),
            },
            "parties": {
                "bill_to": fv(self.bill_to),
                "ship_to": fv(self.ship_to),
            },
            "amounts": {
                "currency": fv(self.currency),
                "subtotal": fv(self.subtotal),
                "tax": fv(self.tax_amount),
                "discount": fv(self.discount),
                "shipping": fv(self.shipping),
                "total": fv(self.total_amount),
            },
            "line_items": [item.model_dump() for item in self.line_items],
            "payment_method": fv(self.payment_method),
            "notes": fv(self.notes),
            "overall_confidence": round(self.overall_confidence, 3),
            "ocr_confidence": round(self.ocr_confidence, 3),
            "validations": [v.model_dump() for v in self.validations],
        }
