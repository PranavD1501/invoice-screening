"""Four rule-based branches and fixed-weight score fusion."""

import re
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from statistics import median

from invoice_screening.baseline.arithmetic import check_total

Box = tuple[float, float, float, float]
AMOUNT_FIELDS = ("subtotal", "tax", "total")
REQUIRED_FIELDS = (*AMOUNT_FIELDS, "invoice number", "invoice date")
FIELD_PATTERN = re.compile(
    r"^(invoice (?:number|date)|subtotal|tax|(?:grand )?total)\s*:\s*(.*)$",
    re.IGNORECASE,
)
AMOUNT_PATTERN = re.compile(r"(?:INR\s*|₹\s*)?(-?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]{1,2})?)", re.IGNORECASE)


@dataclass(frozen=True)
class Line:
    text: str
    box: Box


@dataclass(frozen=True)
class Evidence:
    message: str
    box: Box | None = None


@dataclass(frozen=True)
class BranchResult:
    score: float | None
    evidence: tuple[Evidence, ...] = ()


@dataclass(frozen=True)
class ScreeningResult:
    fused_score: float
    branches: dict[str, BranchResult]


def extract_fields(lines: list[Line]) -> dict[str, list[Line]]:
    fields: dict[str, list[Line]] = {}
    for line in lines:
        match = FIELD_PATTERN.fullmatch(line.text.strip())
        if match:
            name, value = match.groups()
            fields.setdefault(name.lower().removeprefix("grand "), []).append(
                Line(value.strip(), line.box)
            )
    return fields


def parse_amount(value: str) -> Decimal | None:
    match = AMOUNT_PATTERN.fullmatch(value)
    return Decimal(match[1].replace(",", "")) if match else None


def valid_date(value: str) -> bool:
    try:
        return date.fromisoformat(value).isoformat() == value
    except ValueError:
        return False


def score_text(fields: dict[str, list[Line]]) -> BranchResult:
    evidence = []
    for name in REQUIRED_FIELDS:
        values = fields.get(name, [])
        if not any(value.text for value in values):
            evidence.append(Evidence(f"Missing {name}.", values[0].box if values else None))
    for name in AMOUNT_FIELDS:
        for value in fields.get(name, []):
            if value.text and parse_amount(value.text) is None:
                evidence.append(Evidence(f"Invalid amount in {name}.", value.box))
    for value in fields.get("invoice date", []):
        if value.text and not valid_date(value.text):
            evidence.append(Evidence("Invoice date must be a valid YYYY-MM-DD date.", value.box))
    return BranchResult(min(1.0, len(evidence) / 2), tuple(evidence))


def score_layout(fields: dict[str, list[Line]], page_width: float) -> BranchResult:
    evidence = [
        Evidence(f"Duplicate {name} field.", value.box)
        for name, values in fields.items()
        for value in values[1:]
    ]
    amounts = [fields[name][0] for name in AMOUNT_FIELDS if name in fields]
    if len(amounts) == 3:
        expected_left = median(line.box[0] for line in amounts)
        for line in amounts:
            if abs(line.box[0] - expected_left) > page_width * 0.04:
                evidence.append(Evidence("Amount row starts away from the other amount rows.", line.box))
    if not evidence and len(amounts) < 3:
        return BranchResult(None, (Evidence("Three amount rows are required to check alignment."),))
    return BranchResult(float(bool(evidence)), tuple(evidence))


def score_logic(fields: dict[str, list[Line]]) -> BranchResult:
    amounts = []
    for name in AMOUNT_FIELDS:
        values = fields.get(name, [])
        amounts.append(parse_amount(values[0].text) if len(values) == 1 else None)
    result = check_total(*amounts)
    if result.status == "inconclusive":
        return BranchResult(None, (Evidence("Subtotal, tax, and total must each have one readable amount."),))
    return BranchResult(
        float(result.status == "mismatch"),
        (Evidence(
            f"Printed total {result.printed_total}, calculated total {result.expected_total}.",
            fields["total"][0].box,
        ),),
    )


@contextmanager
def open_invoice(source: str | bytes):
    """Open an unlocked single-page invoice in the evidence coordinate space."""
    import pymupdf

    options = {"stream": source, "filetype": "pdf"} if isinstance(source, bytes) else {"filename": source}
    with pymupdf.open(**options) as document:
        if document.needs_pass:
            raise ValueError("Provide an unlocked PDF.")
        if not document.is_pdf or len(document) != 1:
            raise ValueError("Provide a single-page PDF.")
        page = document[0]
        page.set_rotation(0)
        yield page


def screen_pdf(path: str) -> ScreeningResult:
    with open_invoice(path) as page:
        return screen_page(page)


def extract_pdf_lines(page) -> list[Line]:
    """Read text and line coordinates from the PDF text layer."""
    import pymupdf

    text_flags = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES
    return [
        Line(" ".join(span["text"].strip() for span in line["spans"]), tuple(line["bbox"]))
        for block in page.get_text("dict", flags=text_flags)["blocks"]
        for line in block.get("lines", [])
    ]


def screen_page(page) -> ScreeningResult:
    """Run all baseline branches on an open invoice page."""
    lines = extract_pdf_lines(page)
    if not any(line.text.strip() for line in lines):
        raise ValueError("This baseline requires a PDF with extractable text.")
    fields = extract_fields(lines)
    branches = {
        "visual": score_visual(page, fields),
        "text": score_text(fields),
        "layout": score_layout(fields, page.rect.width),
        "logic": score_logic(fields),
    }

    available = [branch.score for branch in branches.values() if branch.score is not None]
    return ScreeningResult(round(sum(available) / len(available), 4), branches)


def score_visual(page, fields: dict[str, list[Line]]) -> BranchResult:
    import pymupdf

    rows = [fields[name][0] for name in AMOUNT_FIELDS if len(fields.get(name, [])) == 1]
    if len(rows) < 3:
        return BranchResult(None, (Evidence("Three distinct amount rows are required for the visual check."),))
    backgrounds = []
    for row in rows:
        region = pymupdf.Rect(*row.box) & page.rect
        if region.is_empty:
            return BranchResult(None, (Evidence("An amount row is outside the rendered page.", row.box),))
        scale = min(1.0, 1000 / max(region.width, region.height))
        pixmap = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=region, colorspace=pymupdf.csGRAY)
        # The median is dominated by background pixels in ordinary text rows.
        backgrounds.append(median(pixmap.samples))
    typical = median(backgrounds)
    evidence = tuple(
        Evidence("Amount row has a different background tone from its peers.", row.box)
        for row, background in zip(rows, backgrounds)
        if abs(background - typical) >= 24
    )
    return BranchResult(float(bool(evidence)), evidence)
