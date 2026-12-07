"""Convert PaddleOCR line detections into PDF page coordinates."""

import numpy as np
import pymupdf
from paddleocr import PaddleOCR

from invoice_screening.baseline.screening import Line


class InvoiceOCR:
    def __init__(self):
        self.model = PaddleOCR(
            device="cpu",
            cpu_threads=2,
            enable_mkldnn=False,
            text_detection_model_name="PP-OCRv5_mobile_det",
            text_recognition_model_name="en_PP-OCRv5_mobile_rec",
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
        )

    def read(self, page):
        scale = min(2.5, 1900 / max(page.rect.width, page.rect.height))
        pixmap = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale))
        pixels = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(pixmap.height, pixmap.width, 3)
        bgr = np.ascontiguousarray(pixels[:, :, ::-1])
        return [
            Line(text, tuple(float(value) / scale for value in box))
            for result in self.model.predict(bgr)
            for text, confidence, box in zip(result["rec_texts"], result["rec_scores"], result["rec_boxes"])
            if confidence >= 0.75
        ]
