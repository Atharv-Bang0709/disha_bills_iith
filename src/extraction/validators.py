from __future__ import annotations

import re
from datetime import datetime
from typing import Optional

from src.config import get_setting
from src.extraction.field_extractor import parse_amount
from src.models.schemas import BillDocument, ValidationResult


class BillValidator:
    def __init__(self) -> None:
        self.amount_tolerance = float(get_setting("validation.amount_tolerance", 0.02))
        self.require_vendor = bool(get_setting("validation.require_vendor", True))
        self.require_total = bool(get_setting("validation.require_total", True))
        self.require_date = bool(get_setting("validation.require_date", False))

    def validate(self, doc: BillDocument) -> list[ValidationResult]:
        results: list[ValidationResult] = []

        results.append(self._required_field("Vendor name", doc.vendor_name.value, self.require_vendor))
        results.append(self._required_field("Total amount", doc.total_amount.value, self.require_total))
        results.append(self._required_field("Invoice date", doc.invoice_date.value, self.require_date))
        results.extend(self._validate_amounts(doc))
        results.extend(self._validate_dates(doc))
        results.extend(self._validate_tax_id(doc))
        results.extend(self._validate_line_items(doc))
        results.append(self._validate_confidence(doc))

        return results

    def _required_field(
        self, label: str, value: Optional[str], required: bool
    ) -> ValidationResult:
        if required and (not value or not str(value).strip()):
            return ValidationResult(
                check=f"required_{label.lower().replace(' ', '_')}",
                passed=False,
                message=f"{label} is required but was not extracted.",
                severity="error",
            )
        return ValidationResult(
            check=f"required_{label.lower().replace(' ', '_')}",
            passed=True,
            message=f"{label} present." if value else f"{label} optional and missing.",
            severity="info",
        )

    def _validate_amounts(self, doc: BillDocument) -> list[ValidationResult]:
        results: list[ValidationResult] = []
        subtotal = parse_amount(doc.subtotal.value or "")
        tax = parse_amount(doc.tax_amount.value or "")
        discount = parse_amount(doc.discount.value or "") or 0.0
        shipping = parse_amount(doc.shipping.value or "") or 0.0
        total = parse_amount(doc.total_amount.value or "")

        if subtotal is not None and tax is not None and total is not None:
            expected = subtotal + tax - discount + shipping
            diff = abs(expected - total)
            passed = diff <= max(self.amount_tolerance, total * 0.01)
            results.append(
                ValidationResult(
                    check="amount_arithmetic",
                    passed=passed,
                    message=(
                        f"Subtotal + tax - discount + shipping ≈ total "
                        f"(expected {expected:.2f}, got {total:.2f})."
                    ),
                    severity="warning" if not passed else "info",
                )
            )

        if total is not None and total < 0:
            results.append(
                ValidationResult(
                    check="negative_total",
                    passed=False,
                    message="Total amount is negative.",
                    severity="error",
                )
            )

        return results

    def _validate_dates(self, doc: BillDocument) -> list[ValidationResult]:
        results: list[ValidationResult] = []
        for label, field in [("Invoice date", doc.invoice_date), ("Due date", doc.due_date)]:
            if not field.value:
                continue
            parsed = self._parse_date(field.value)
            if parsed is None:
                results.append(
                    ValidationResult(
                        check=f"{label.lower().replace(' ', '_')}_format",
                        passed=False,
                        message=f"{label} '{field.value}' could not be parsed.",
                        severity="warning",
                    )
                )
            else:
                future_limit = datetime.now().replace(year=datetime.now().year + 2)
                if parsed > future_limit:
                    results.append(
                        ValidationResult(
                            check=f"{label.lower().replace(' ', '_')}_range",
                            passed=False,
                            message=f"{label} appears too far in the future.",
                            severity="warning",
                        )
                    )
        return results

    def _validate_tax_id(self, doc: BillDocument) -> list[ValidationResult]:
        if not doc.vendor_tax_id.value:
            return []
        tax_id = doc.vendor_tax_id.value.upper().strip()
        gstin_ok = bool(re.match(r"^[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]$", tax_id))
        generic_ok = bool(re.match(r"^[A-Z0-9]{8,20}$", tax_id))
        passed = gstin_ok or generic_ok
        return [
            ValidationResult(
                check="tax_id_format",
                passed=passed,
                message="Tax ID format looks valid." if passed else "Tax ID format may be invalid.",
                severity="info" if passed else "warning",
            )
        ]

    def _validate_line_items(self, doc: BillDocument) -> list[ValidationResult]:
        if not doc.line_items:
            return [
                ValidationResult(
                    check="line_items_present",
                    passed=True,
                    message="No line items extracted (optional).",
                    severity="info",
                )
            ]

        invalid = [
            li
            for li in doc.line_items
            if li.quantity and li.unit_price and li.amount
            and abs(li.quantity * li.unit_price - li.amount) > self.amount_tolerance * 10
        ]
        if invalid:
            return [
                ValidationResult(
                    check="line_item_math",
                    passed=False,
                    message=f"{len(invalid)} line item(s) have qty × price ≠ amount.",
                    severity="warning",
                )
            ]
        return [
            ValidationResult(
                check="line_item_math",
                passed=True,
                message=f"{len(doc.line_items)} line item(s) validated.",
                severity="info",
            )
        ]

    def _validate_confidence(self, doc: BillDocument) -> ValidationResult:
        threshold = float(get_setting("extraction.min_confidence_threshold", 0.45))
        passed = doc.overall_confidence >= threshold
        return ValidationResult(
            check="overall_confidence",
            passed=passed,
            message=(
                f"Overall confidence {doc.overall_confidence:.0%} "
                f"{'meets' if passed else 'below'} threshold ({threshold:.0%})."
            ),
            severity="info" if passed else "warning",
        )

    def _parse_date(self, value: str) -> Optional[datetime]:
        formats = get_setting("extraction.date_formats", []) or []
        for fmt in formats:
            try:
                return datetime.strptime(value.strip(), fmt)
            except ValueError:
                continue
        for fmt in ("%d/%m/%Y", "%m/%d/%Y", "%Y-%m-%d", "%d-%m-%Y"):
            try:
                return datetime.strptime(value.strip(), fmt)
            except ValueError:
                continue
        return None
