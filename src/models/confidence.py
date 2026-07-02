from __future__ import annotations

from src.models.schemas import BillDocument, FieldValue


def _field_score(field: FieldValue) -> float | None:
    if field.value is None or str(field.value).strip() == "":
        return None
    return max(0.0, min(1.0, field.confidence))


def compute_overall_confidence(doc: BillDocument) -> float:
    weighted_fields: list[tuple[FieldValue, float]] = [
        (doc.vendor_name, 1.2),
        (doc.invoice_number, 1.0),
        (doc.invoice_date, 0.9),
        (doc.total_amount, 1.5),
        (doc.subtotal, 0.8),
        (doc.tax_amount, 0.7),
        (doc.currency, 0.5),
        (doc.bill_to, 0.6),
    ]

    weighted_sum = 0.0
    weight_total = 0.0
    for field, weight in weighted_fields:
        score = _field_score(field)
        if score is not None:
            weighted_sum += score * weight
            weight_total += weight

    line_scores = [li.confidence for li in doc.line_items if li.description]
    if line_scores:
        line_avg = sum(line_scores) / len(line_scores)
        weighted_sum += line_avg * 0.8
        weight_total += 0.8

    validation_penalty = sum(
        0.05 for v in doc.validations if not v.passed and v.severity == "error"
    )
    validation_penalty += sum(
        0.02 for v in doc.validations if not v.passed and v.severity == "warning"
    )

    if weight_total == 0:
        base = doc.ocr_confidence * 0.5
    else:
        base = weighted_sum / weight_total

    ocr_blend = (base * 0.85) + (doc.ocr_confidence * 0.15)
    return max(0.0, min(1.0, ocr_blend - validation_penalty))


def confidence_label(score: float) -> str:
    if score >= 0.85:
        return "High"
    if score >= 0.65:
        return "Medium"
    if score >= 0.45:
        return "Low"
    return "Very Low"


def confidence_color(score: float) -> str:
    if score >= 0.85:
        return "#22c55e"
    if score >= 0.65:
        return "#eab308"
    if score >= 0.45:
        return "#f97316"
    return "#ef4444"
