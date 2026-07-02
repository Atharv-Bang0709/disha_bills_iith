from __future__ import annotations

import io
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from src.config import get_setting

try:
    import fitz  # PyMuPDF
except ImportError:
    fitz = None

try:
    import pytesseract
except ImportError:
    pytesseract = None


@dataclass
class OCRPage:
    page_number: int
    text: str
    confidence: float
    method: str


@dataclass
class OCRResult:
    pages: list[OCRPage] = field(default_factory=list)
    full_text: str = ""
    average_confidence: float = 0.0
    source_type: str = ""
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "full_text": self.full_text,
            "average_confidence": self.average_confidence,
            "source_type": self.source_type,
            "pages": [
                {
                    "page_number": p.page_number,
                    "text": p.text,
                    "confidence": p.confidence,
                    "method": p.method,
                }
                for p in self.pages
            ],
            "warnings": self.warnings,
        }


class OCREngine:
    def __init__(self) -> None:
        self.languages = get_setting("ocr.languages", "eng")
        self.dpi = int(get_setting("ocr.dpi", 300))
        self.preprocess = bool(get_setting("ocr.preprocess", True))
        cmd = get_setting("ocr.tesseract_cmd")
        if cmd and pytesseract:
            pytesseract.pytesseract.tesseract_cmd = cmd
        elif pytesseract and shutil.which("tesseract") is None:
            common_paths = [
                r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
            ]
            for path in common_paths:
                if Path(path).exists():
                    pytesseract.pytesseract.tesseract_cmd = path
                    break

    def process_file(self, file_bytes: bytes, filename: str) -> OCRResult:
        ext = Path(filename).suffix.lower().lstrip(".")
        if ext == "pdf":
            return self._process_pdf(file_bytes)
        if ext in {"png", "jpg", "jpeg", "tiff", "bmp", "webp"}:
            return self._process_image(file_bytes, ext)
        raise ValueError(f"Unsupported file format: {ext}")

    def _process_pdf(self, file_bytes: bytes) -> OCRResult:
        if fitz is None:
            raise RuntimeError("PyMuPDF is required for PDF processing.")

        result = OCRResult(source_type="pdf")
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        text_pages: list[OCRPage] = []

        for idx, page in enumerate(doc):
            native_text = page.get_text("text").strip()
            if len(native_text) >= 40:
                text_pages.append(
                    OCRPage(
                        page_number=idx + 1,
                        text=native_text,
                        confidence=0.95,
                        method="native_pdf",
                    )
                )
            else:
                ocr_page = self._ocr_pdf_page(page, idx + 1)
                text_pages.append(ocr_page)

        doc.close()
        result.pages = text_pages
        result.full_text = "\n\n".join(p.text for p in text_pages if p.text)
        confidences = [p.confidence for p in text_pages if p.text]
        result.average_confidence = (
            sum(confidences) / len(confidences) if confidences else 0.0
        )
        if pytesseract is None:
            result.warnings.append(
                "Tesseract not available; scanned PDF pages may be incomplete."
            )
        return result

    def _ocr_pdf_page(self, page: Any, page_number: int) -> OCRPage:
        if pytesseract is None:
            return OCRPage(
                page_number=page_number,
                text="",
                confidence=0.0,
                method="unavailable",
            )

        pix = page.get_pixmap(dpi=self.dpi)
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        return self._run_tesseract(img, page_number)

    def _process_image(self, file_bytes: bytes, ext: str) -> OCRResult:
        if pytesseract is None:
            raise RuntimeError(
                "Tesseract OCR is not installed. Install Tesseract and pytesseract."
            )

        img = Image.open(io.BytesIO(file_bytes))
        page = self._run_tesseract(img, 1)
        result = OCRResult(
            pages=[page],
            full_text=page.text,
            average_confidence=page.confidence,
            source_type=ext,
        )
        return result

    def _run_tesseract(self, image: Image.Image, page_number: int) -> OCRPage:
        processed = self._preprocess_image(image) if self.preprocess else image
        data = pytesseract.image_to_data(
            processed,
            lang=self.languages,
            output_type=pytesseract.Output.DICT,
        )
        text = pytesseract.image_to_string(processed, lang=self.languages)
        confs = [
            int(c)
            for c, txt in zip(data["conf"], data["text"])
            if str(c).isdigit() and int(c) >= 0 and str(txt).strip()
        ]
        avg_conf = (sum(confs) / len(confs) / 100.0) if confs else 0.5
        return OCRPage(
            page_number=page_number,
            text=text.strip(),
            confidence=round(avg_conf, 3),
            method="tesseract",
        )

    def _preprocess_image(self, image: Image.Image) -> Image.Image:
        gray = np.array(image.convert("L"))
        denoised = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)
        _, binary = cv2.threshold(
            denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        return Image.fromarray(binary)
