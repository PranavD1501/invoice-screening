"""Fit the demo heads on controlled synthetic invoices split by template."""

import argparse
from decimal import Decimal
from itertools import product
from pathlib import Path
from random import Random

import joblib
import numpy as np
import pymupdf
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torchvision.models import ResNet18_Weights

from invoice_screening.baseline.screening import extract_pdf_lines
from invoice_screening.learned import BRANCHES, FeatureExtractor, fusion_features


def make_examples(extractor, templates, ocr=None):
    examples = []
    for template in templates:
        random = Random(100 + template)
        for visual, text, layout, logic in product((0, 1), repeat=4):
            with pymupdf.open() as document:
                page = document.new_page(width=595, height=842)
                x, y = 70 + 42 * template, 345 + 24 * template
                subtotal = Decimal(random.randrange(1000, 9900))
                tax = subtotal * Decimal("0.18")
                total = subtotal + tax + logic * Decimal(random.randrange(50, 950))
                font = ("helv", "tiro", "cour")[template % 3]
                page.insert_text((50, 80), "SAMPLE INVOICE", fontname=font, fontsize=22)
                page.insert_text((50, 124), f"Invoice Number: EX-{random.randrange(10000, 99999)}", fontname=font)
                valid = f"2026-{random.randrange(1, 13):02d}-{random.randrange(1, 29):02d}"
                invalid = ("2026-02-30", "2026-04-31", "2026-13-11")[template % 3]
                page.insert_text((50, 148), f"Invoice Date: {invalid if text else valid}", fontname=font)
                page.insert_text((x, y), f"Subtotal: INR {subtotal:,.2f}", fontname=font)
                page.insert_text((x, y + 24), f"Tax: INR {tax:,.2f}", fontname=font)
                total_x = x + (random.randrange(30, 54) if layout else random.randrange(-3, 4))
                if visual:
                    shade = random.uniform(0.60, 0.81)
                    page.draw_rect((total_x - 4, y + 32, total_x + 176, y + 53), color=None, fill=(shade,) * 3)
                page.insert_text((total_x, y + 48), f"Grand Total: INR {total:,.2f}", fontname=font)
                lines = ocr.read(page) if ocr else extract_pdf_lines(page)
                features, (_, _, logic_check) = extractor.extract(page, lines)
                examples.append((features, (visual, text, layout, logic), logic_check.score))
        print(f"Processed template {template + 1}", flush=True)
    return examples


def fusion_inputs(examples, heads):
    for features, _, logic_score in examples:
        scores = [
            float(heads[name].predict_proba([value])[0, 1]) if value is not None else None
            for name, value in zip(BRANCHES, features)
        ]
        yield fusion_features([*scores, logic_score])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/demo-models"))
    parser.add_argument("--ocr", action="store_true", help="Train with PaddleOCR extraction")
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=True)
    weights = args.output / "resnet18-f37072fd.pth"
    if not weights.exists():
        torch.hub.download_url_to_file(ResNet18_Weights.DEFAULT.url, str(weights), hash_prefix="f37072fd")
    extractor = FeatureExtractor(weights)
    ocr = None
    if args.ocr:
        from invoice_screening.ocr import InvoiceOCR

        ocr = InvoiceOCR()

    train = make_examples(extractor, range(4), ocr)
    fusion_train = make_examples(extractor, range(4, 5), ocr)
    test = make_examples(extractor, range(5, 6), ocr)
    heads = {
        "visual": make_pipeline(StandardScaler(), LogisticRegression(C=0.1)),
        "text": LogisticRegression(C=50),
        "layout": make_pipeline(
            StandardScaler(), MLPClassifier(hidden_layer_sizes=(8,), solver="lbfgs", max_iter=500, random_state=42)
        ),
    }
    for index, name in enumerate(BRANCHES):
        available = [(features[index], labels[index]) for features, labels, _ in train if features[index] is not None]
        features, labels = zip(*available)
        heads[name].fit(features, labels)
        test_pairs = [(features[index], labels[index]) for features, labels, _ in test if features[index] is not None]
        if test_pairs:
            test_features, test_labels = zip(*test_pairs)
            print(f"{name} held-out template accuracy: {heads[name].score(test_features, test_labels):.2f}")

    fusion = LogisticRegression(C=10, class_weight="balanced")
    fusion.fit(list(fusion_inputs(fusion_train, heads)), [int(any(labels)) for _, labels, _ in fusion_train])
    predictions = fusion.predict(list(fusion_inputs(test, heads)))
    expected = np.array([int(any(labels)) for _, labels, _ in test])
    print(
        f"Fusion held-out template: {(predictions[expected == 1] == 1).sum()}/{sum(expected == 1)} flagged cases caught, "
        f"{(predictions[expected == 0] == 0).sum()}/{sum(expected == 0)} clean cases passed"
    )
    joblib.dump((heads, fusion), args.output / "heads.joblib")
    print(f"Saved demo models to {args.output}")


if __name__ == "__main__":
    main()
