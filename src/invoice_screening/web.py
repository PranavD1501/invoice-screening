"""Local web interface for the invoice-screening baseline."""

import argparse
from base64 import b64encode
from pathlib import Path, PureWindowsPath

import pymupdf
from flask import Flask, render_template, request

from invoice_screening.baseline.screening import open_invoice, screen_page

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024


@app.context_processor
def screening_mode():
    model = app.config.get("LEARNED_SCREENING")
    return {"learned": model is not None, "ocr_enabled": model is not None and model.ocr is not None}


@app.errorhandler(413)
def upload_too_large(_error):
    return render_template("screen.html", error="The upload exceeds the 10 MB limit."), 413


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "GET":
        return render_template("screen.html")

    upload = request.files.get("invoice")
    if not upload or not upload.filename:
        return render_template("screen.html", error="Choose an invoice PDF to screen."), 400

    try:
        with open_invoice(upload.read()) as page:
            model = app.config.get("LEARNED_SCREENING")
            result = model.screen(page) if model else screen_page(page)
            for branch in result.branches.values():
                if branch.score is None or branch.score < 0.5:
                    continue
                for evidence in branch.evidence:
                    if evidence.box is not None:
                        box = pymupdf.Rect(evidence.box) & page.rect
                        if not box.is_empty:
                            page.draw_rect(box, color=(0.8, 0.32, 0.05), width=1.5, stroke_opacity=0.9)
            scale = min(2, 1400 / max(page.rect.width, page.rect.height))
            preview = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale)).tobytes("png")
    except ValueError as exc:
        return render_template("screen.html", error=str(exc)), 400
    except (RuntimeError, OSError):
        return render_template("screen.html", error="The file could not be read as an invoice PDF."), 400

    return render_template(
        "screen.html",
        result=result,
        filename=PureWindowsPath(upload.filename).name,
        preview=b64encode(preview).decode("ascii"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model-dir", type=Path, help="Load locally trained demo models")
    parser.add_argument("--ocr", action="store_true", help="Use PaddleOCR with the trained model demo")
    args = parser.parse_args()
    if args.ocr and not args.model_dir:
        parser.error("--ocr requires --model-dir")
    if args.model_dir:
        import torch

        from invoice_screening.learned import LearnedScreening

        torch.set_num_threads(2)
        app.config["LEARNED_SCREENING"] = LearnedScreening(args.model_dir, args.ocr)
    app.run(host="127.0.0.1", port=args.port, threaded=False)


if __name__ == "__main__":
    main()
