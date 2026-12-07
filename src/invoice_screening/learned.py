"""Small trained heads on frozen encoders and invoice geometry."""

from pathlib import Path

import joblib
import numpy as np
import pymupdf
import torch
from PIL import Image
from sentence_transformers import SentenceTransformer
from torchvision.models import ResNet18_Weights, resnet18

from invoice_screening.baseline.screening import (
    AMOUNT_FIELDS,
    REQUIRED_FIELDS,
    BranchResult,
    Evidence,
    ScreeningResult,
    extract_fields,
    extract_pdf_lines,
    score_layout,
    score_logic,
    score_text,
    score_visual,
)

BRANCHES = ("visual", "text", "layout")


class FeatureExtractor:
    def __init__(self, weights: Path):
        self.visual = resnet18()
        self.visual.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.visual.fc = torch.nn.Identity()
        self.visual.eval().requires_grad_(False)
        self.transform = ResNet18_Weights.DEFAULT.transforms()
        self.text = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")

    def extract(self, page, lines):
        fields = extract_fields(lines)
        selected = [fields[name][0] for name in AMOUNT_FIELDS if len(fields.get(name, [])) == 1]
        visual = None
        if len(selected) == 3:
            images = []
            for line in selected:
                # Use the surrounding pixels as well as the printed glyphs.
                x0, y0, x1, y1 = line.box
                clip = pymupdf.Rect(x0 - 5, y0 - 5, x1 + 5, y1 + 5) & page.rect
                pixmap = page.get_pixmap(clip=clip, matrix=pymupdf.Matrix(2, 2))
                image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
                images.append(self.transform(image.resize((224, 224))))
            with torch.inference_mode():
                embeddings = self.visual(torch.stack(images)).numpy()
            reference = np.median(embeddings, axis=0)
            visual = np.max(np.abs(embeddings - reference), axis=0)

        field_text = "\n".join(
            f"{name}: {', '.join(line.text for line in fields.get(name, []))}"
            for name in REQUIRED_FIELDS
        )
        text_check = score_text(fields)
        text = np.append(self.text.encode(field_text, normalize_embeddings=True), text_check.score)

        layout = [float(len(fields.get(name, []))) for name in REQUIRED_FIELDS]
        left_edges = [line.box[0] / page.rect.width for line in selected]
        if len(left_edges) == 3:
            layout.extend(abs(x - np.median(left_edges)) for x in left_edges)
        else:
            layout.extend([0.0] * 3)
        layout.append(float(len(left_edges) == 3))

        return (visual, text, np.array(layout)), (text_check, score_layout(fields, page.rect.width), score_logic(fields))


def fusion_features(scores):
    return [score if score is not None else 0.0 for score in scores] + [
        float(score is None) for score in scores
    ]


class LearnedScreening:
    def __init__(self, model_dir: Path, use_ocr: bool = False):
        self.heads, self.fusion = joblib.load(model_dir / "heads.joblib")
        self.extractor = FeatureExtractor(model_dir / "resnet18-f37072fd.pth")
        self.ocr = None
        if use_ocr:
            from invoice_screening.ocr import InvoiceOCR

            self.ocr = InvoiceOCR()

    def screen(self, page):
        lines = self.ocr.read(page) if self.ocr else extract_pdf_lines(page)
        if not any(line.text.strip() for line in lines):
            raise ValueError("No readable invoice text was found.")
        features, (text, layout, logic) = self.extractor.extract(page, lines)
        branches = {}
        for name, values, known in zip(BRANCHES, features, (None, text, layout)):
            score = None if values is None else float(self.heads[name].predict_proba([values])[0, 1])
            evidence = known.evidence if known else ()
            if score is None:
                evidence = (Evidence("Three readable amount rows are required for the visual model."),)
            elif score >= 0.5 and not evidence:
                if name == "visual":
                    evidence = score_visual(page, extract_fields(lines)).evidence
                if not evidence:
                    evidence = (Evidence(f"The {name} model flagged this invoice for review."),)
            branches[name] = BranchResult(score, evidence)
        branches["logic"] = logic
        inputs = fusion_features([branch.score for branch in branches.values()])
        score = float(self.fusion.predict_proba([inputs])[0, 1])
        return ScreeningResult(round(score, 4), branches)
