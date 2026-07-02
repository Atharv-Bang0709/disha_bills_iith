from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from src.config import MODELS_DIR, get_setting

try:
    import spacy
    from spacy.training import Example
    from spacy.util import compounding, minibatch
except ImportError:
    spacy = None
    Example = None


LABELS = [
    "VENDOR",
    "INVOICE_NO",
    "INVOICE_DATE",
    "DUE_DATE",
    "TOTAL",
    "TAX",
    "SUBTOTAL",
    "BILL_TO",
    "TAX_ID",
    "CURRENCY",
]


class NERTrainer:
    """Fine-tune a local spaCy NER model on annotated bill data."""

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or get_setting(
            "training.default_model_name", "bill_ner"
        )
        self.model_dir = Path(get_setting("training.model_dir", str(MODELS_DIR)))
        self.n_iter = int(get_setting("training.n_iter", 30))
        self.dropout = float(get_setting("training.dropout", 0.35))

    def load_annotations(self, path: Path) -> list[tuple[str, dict]]:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return [(item["text"], {"entities": item["entities"]}) for item in data]

    def train(
        self,
        annotations_path: Path,
        output_name: str | None = None,
        base_model: str = "en_core_web_sm",
    ) -> Path:
        if spacy is None:
            raise RuntimeError("spaCy is required for training. pip install spacy")

        train_data = self.load_annotations(annotations_path)
        if not train_data:
            raise ValueError("No training annotations found.")

        try:
            nlp = spacy.load(base_model)
        except OSError:
            raise RuntimeError(
                f"Base model '{base_model}' not found. Run: python -m spacy download {base_model}"
            )

        if "ner" not in nlp.pipe_names:
            ner = nlp.add_pipe("ner")
        else:
            ner = nlp.get_pipe("ner")

        for label in LABELS:
            ner.add_label(label)

        other_pipes = [p for p in nlp.pipe_names if p != "ner"]
        with nlp.disable_pipes(*other_pipes):
            if "ner" not in nlp.pipe_names:
                nlp.initialize()
            else:
                nlp.resume_training()

            for _ in range(self.n_iter):
                random.shuffle(train_data)
                losses: dict[str, float] = {}
                batches = minibatch(train_data, size=compounding(2.0, 8.0, 1.5))
                for batch in batches:
                    examples = []
                    for text, annot in batch:
                        doc = nlp.make_doc(text)
                        examples.append(Example.from_dict(doc, annot))
                    nlp.update(examples, drop=self.dropout, losses=losses)

        out_path = self.model_dir / (output_name or self.model_name)
        out_path.mkdir(parents=True, exist_ok=True)
        nlp.to_disk(out_path)
        return out_path

    def export_template(self, path: Path) -> None:
        template = [
            {
                "text": "ACME Corp\nInvoice # INV-2024-001\nDate: 15/01/2024\nTotal: $1,250.00",
                "entities": [
                    [0, 9, "VENDOR"],
                    [22, 34, "INVOICE_NO"],
                    [42, 52, "INVOICE_DATE"],
                    [61, 71, "TOTAL"],
                ],
            }
        ]
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(template, f, indent=2)

    def list_models(self) -> list[dict[str, Any]]:
        models = []
        if not self.model_dir.exists():
            return models
        for item in self.model_dir.iterdir():
            if item.is_dir() and (item / "meta.json").exists():
                models.append({"name": item.name, "path": str(item)})
        return models
