from __future__ import annotations

import re
from typing import Optional

from src.models.schemas import FieldValue


def _clean_amount(raw: str) -> str:
    cleaned = re.sub(r"[^\d.,\-]", "", raw)
    if cleaned.count(",") == 1 and cleaned.count(".") == 0:
        cleaned = cleaned.replace(",", ".")
    elif cleaned.count(",") > 0 and cleaned.count(".") > 0:
        if cleaned.rfind(",") > cleaned.rfind("."):
            cleaned = cleaned.replace(".", "").replace(",", ".")
        else:
            cleaned = cleaned.replace(",", "")
    return cleaned


def parse_amount(raw: str) -> Optional[float]:
    try:
        return float(_clean_amount(raw))
    except ValueError:
        return None


class FieldExtractor:
    INVOICE_PATTERNS = [
        r"(?:invoice\s*number|invoice\s*no\.?)\s*[:\-#]?\s*([A-Z0-9\-/]+)",
        r"(?:invoice|bill|receipt|tax invoice)\s*(?:#|no\.?|number)\s*[:\-]?\s*([A-Z0-9\-/]+)",
        r"(?:inv|bill)\s*[#:]?\s*([A-Z0-9\-/]{4,})",
    ]
    PO_PATTERNS = [
        r"(?:purchase order|p\.?o\.?)\s*(?:#|no\.?)?\s*[:\-]?\s*([A-Z0-9\-/]+)",
    ]
    DATE_PATTERNS = [
        r"(?:invoice date|date|issued|bill date)\s*[:\-]?\s*(\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{2,4})",
        r"(?:invoice date|date|issued)\s*[:\-]?\s*(\d{1,2}\s+[A-Za-z]{3,9}\s+\d{2,4})",
        r"(?:invoice date|date|issued)\s*[:\-]?\s*([A-Za-z]{3,9}\s+\d{1,2},?\s+\d{2,4})",
        r"\b(\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{2,4})\b",
    ]
    DUE_DATE_PATTERNS = [
        r"(?:due date|payment due|due)\s*[:\-]?\s*(\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{2,4})",
        r"(?:due date|payment due)\s*[:\-]?\s*(\d{1,2}\s+[A-Za-z]{3,9}\s+\d{2,4})",
    ]
    AMOUNT_PATTERNS = {
        "subtotal": [
            r"(?:sub\s*total|subtotal|net amount)\s*[:\-]?\s*[\$€£₹]?\s*([\d,]+\.?\d*)",
        ],
        "tax_amount": [
            r"(?:tax\s*\([^)]*\)|tax\s*amount|total\s*tax|vat|gst\s*(?:\([^)]*\))?|cgst|sgst|igst)\s*[:\-]?\s*[\$€£₹]?\s*([\d,]+\.?\d*)",
        ],
        "discount": [
            r"(?:discount|rebate)\s*[:\-]?\s*[\$€£₹]?\s*([\d,]+\.?\d*)",
        ],
        "shipping": [
            r"(?:shipping|freight|delivery)\s*[:\-]?\s*[\$€£₹]?\s*([\d,]+\.?\d*)",
        ],
        "total_amount": [
            r"(?:grand\s*total|total\s*due|amount\s*due|balance\s*due)\s*[:\-]?\s*[\$€£₹]?\s*([\d,]+\.?\d*)",
            r"(?<!sub)(?<!sub )total\s*[:\-]?\s*[\$€£₹]?\s*([\d,]+\.?\d*)",
        ],
    }
    EMAIL_PATTERN = r"[\w.\-+]+@[\w.\-]+\.[A-Za-z]{2,}"
    PHONE_PATTERN = r"(?:\+?\d{1,3}[\s\-]?)?(?:\(?\d{2,4}\)?[\s\-]?)?\d{3,4}[\s\-]?\d{3,4}"
    TAX_ID_PATTERNS = [
        r"(?:gstin|gst|vat|tin|tax\s*id)\s*[:\-#]?\s*([A-Z0-9\-]{8,25})",
        r"\b([0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z])\b",
    ]
    CURRENCY_PATTERN = r"(USD|EUR|GBP|INR|JPY|CAD|AUD|\$|€|£|₹)"
    PAYMENT_TERMS = r"(?:payment terms|terms)\s*[:\-]?\s*(.{5,80})"
    BILL_TO = r"(?:bill\s*to|billed\s*to|customer)\s*[:\-]?\s*(.+?)(?:\n\s*(?:ship|total|invoice)|\Z)"
    SHIP_TO = r"(?:ship\s*to|shipping\s*address)\s*[:\-]?\s*(.+?)(?:\n\s*(?:bill|total|invoice)|\Z)"

    def extract(self, text: str) -> dict[str, FieldValue]:
        normalized = self._normalize(text)
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]

        fields: dict[str, FieldValue] = {}
        fields["vendor_name"] = self._extract_vendor(lines, normalized)
        fields["invoice_number"] = self._first_match(
            self.INVOICE_PATTERNS, normalized, base_conf=0.82
        )
        fields["purchase_order"] = self._first_match(
            self.PO_PATTERNS, normalized, base_conf=0.78
        )
        fields["invoice_date"] = self._first_match(
            self.DATE_PATTERNS, normalized, base_conf=0.75
        )
        fields["due_date"] = self._first_match(
            self.DUE_DATE_PATTERNS, normalized, base_conf=0.72
        )

        for key, patterns in self.AMOUNT_PATTERNS.items():
            fields[key] = self._first_match(patterns, normalized, base_conf=0.8)

        fields["vendor_email"] = self._regex_field(
            self.EMAIL_PATTERN, normalized, 0.9
        )
        fields["vendor_phone"] = self._regex_field(
            self.PHONE_PATTERN, normalized, 0.7
        )
        fields["vendor_tax_id"] = self._first_match(
            self.TAX_ID_PATTERNS, normalized, base_conf=0.85
        )
        fields["currency"] = self._regex_field(
            self.CURRENCY_PATTERN, normalized, 0.65
        )
        fields["payment_terms"] = self._first_match(
            [self.PAYMENT_TERMS], normalized, base_conf=0.7
        )
        fields["bill_to"] = self._block_match(self.BILL_TO, text, 0.68)
        fields["ship_to"] = self._block_match(self.SHIP_TO, text, 0.65)
        fields["vendor_address"] = self._extract_address(lines)
        fields["payment_method"] = self._extract_payment_method(normalized)
        fields["notes"] = self._extract_notes(lines)
        fields["document_type"] = FieldValue(
            value=self._detect_document_type(normalized),
            confidence=0.7,
            source="heuristic",
        )

        return fields

    def _normalize(self, text: str) -> str:
        text = text.replace("\r", "\n")
        text = re.sub(r"[ \t]+", " ", text)
        return text

    def _first_match(
        self, patterns: list[str], text: str, base_conf: float
    ) -> FieldValue:
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
            if match:
                value = match.group(1).strip()
                conf = min(0.98, base_conf + min(0.1, len(value) / 50))
                return FieldValue(
                    value=value,
                    confidence=conf,
                    source="regex",
                    raw_match=match.group(0),
                )
        return FieldValue()

    def _regex_field(self, pattern: str, text: str, conf: float) -> FieldValue:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return FieldValue(
                value=match.group(0).strip(),
                confidence=conf,
                source="regex",
                raw_match=match.group(0),
            )
        return FieldValue()

    def _block_match(self, pattern: str, text: str, conf: float) -> FieldValue:
        match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
        if match:
            block = re.sub(r"\s+", " ", match.group(1)).strip()
            if len(block) > 200:
                block = block[:200] + "..."
            return FieldValue(value=block, confidence=conf, source="regex")
        return FieldValue()

    def _extract_vendor(self, lines: list[str], text: str) -> FieldValue:
        skip_words = {
            "invoice",
            "receipt",
            "bill",
            "tax",
            "date",
            "total",
            "amount",
            "phone",
            "email",
        }
        for line in lines[:8]:
            lower = line.lower()
            if any(w in lower for w in skip_words):
                continue
            if len(line) >= 3 and re.search(r"[A-Za-z]", line):
                return FieldValue(value=line, confidence=0.62, source="position")
        match = re.search(
            r"(?:from|seller|vendor|supplier)\s*[:\-]?\s*(.+)",
            text,
            re.IGNORECASE,
        )
        if match:
            return FieldValue(
                value=match.group(1).split("\n")[0].strip(),
                confidence=0.75,
                source="regex",
            )
        return FieldValue()

    def _extract_address(self, lines: list[str]) -> FieldValue:
        address_lines = []
        for line in lines[1:6]:
            if re.search(r"\d", line) and re.search(r"[A-Za-z]", line):
                address_lines.append(line)
        if address_lines:
            return FieldValue(
                value=", ".join(address_lines[:3]),
                confidence=0.55,
                source="heuristic",
            )
        return FieldValue()

    def _extract_payment_method(self, text: str) -> FieldValue:
        methods = ["credit card", "debit card", "cash", "upi", "bank transfer", "cheque", "check", "paypal"]
        for method in methods:
            if method in text.lower():
                return FieldValue(value=method.title(), confidence=0.8, source="keyword")
        return FieldValue()

    def _extract_notes(self, lines: list[str]) -> FieldValue:
        for i, line in enumerate(lines):
            if re.search(r"notes?|remarks?|thank you", line, re.IGNORECASE):
                snippet = " ".join(lines[i : i + 3])
                return FieldValue(value=snippet[:250], confidence=0.5, source="heuristic")
        return FieldValue()

    def _detect_document_type(self, text: str) -> str:
        lower = text.lower()
        if "receipt" in lower:
            return "receipt"
        if "purchase order" in lower:
            return "purchase_order"
        if "credit note" in lower:
            return "credit_note"
        if "invoice" in lower or "tax invoice" in lower:
            return "invoice"
        return "bill"
