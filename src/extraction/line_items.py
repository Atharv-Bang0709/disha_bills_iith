from __future__ import annotations

import re
from typing import Optional

from src.extraction.field_extractor import parse_amount
from src.models.schemas import LineItem


class LineItemParser:
    LINE_PATTERNS = [
        r"^(.+?)\s+(\d+(?:\.\d+)?)\s+([\d,]+\.?\d*)\s+([\d,]+\.?\d*)\s*$",
        r"^(.+?)\s+([\d,]+\.?\d*)\s*$",
        r"^(\d+)\s+(.+?)\s+([\d,]+\.?\d*)\s+([\d,]+\.?\d*)\s*$",
    ]

    HEADER_MARKERS = (
        "description",
        "item",
        "qty",
        "quantity",
        "unit",
        "price",
        "amount",
        "total",
    )

    def parse(self, text: str) -> list[LineItem]:
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        items: list[LineItem] = []
        in_table = False

        for line in lines:
            lower = line.lower()
            if any(marker in lower for marker in self.HEADER_MARKERS) and re.search(
                r"\d|qty|price|amount", lower
            ):
                in_table = True
                continue

            if not in_table:
                continue

            if re.search(
                r"sub\s*total|grand\s*total|tax|discount|balance due",
                lower,
            ):
                break

            item = self._parse_line(line)
            if item:
                items.append(item)

        if not items:
            items = self._fallback_parse(lines)

        return items[:50]

    def _parse_line(self, line: str) -> Optional[LineItem]:
        for pattern in self.LINE_PATTERNS:
            match = re.match(pattern, line, re.IGNORECASE)
            if not match:
                continue
            groups = match.groups()
            if len(groups) == 4:
                if groups[0].isdigit():
                    desc, qty, unit, amt = groups[1], groups[0], groups[2], groups[3]
                else:
                    desc, qty, unit, amt = groups[0], groups[1], groups[2], groups[3]
                return LineItem(
                    description=desc.strip(),
                    quantity=float(qty),
                    unit_price=parse_amount(unit),
                    amount=parse_amount(amt),
                    confidence=0.72,
                )
            if len(groups) == 2:
                desc, amt = groups
                if parse_amount(amt) is not None:
                    return LineItem(
                        description=desc.strip(),
                        amount=parse_amount(amt),
                        confidence=0.55,
                    )
        return None

    def _fallback_parse(self, lines: list[str]) -> list[LineItem]:
        items: list[LineItem] = []
        pattern = re.compile(r"^(.{3,60}?)\s{2,}.*?([\d,]+\.\d{2})\s*$")
        for line in lines:
            match = pattern.match(line)
            if match:
                amount = parse_amount(match.group(2))
                if amount and amount < 1_000_000:
                    items.append(
                        LineItem(
                            description=match.group(1).strip(),
                            amount=amount,
                            confidence=0.45,
                        )
                    )
        return items
