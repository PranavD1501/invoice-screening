"""Generate clearly marked synthetic fixtures for each screening branch."""

import argparse
from pathlib import Path

import pymupdf


def write_invoice(path: Path, case: str) -> None:
    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_text((54, 65), "SYNTHETIC DEMO INVOICE", fontsize=18)
        page.insert_text((54, 94), "Fictional vendor | Evaluation fixture")
        page.insert_text((54, 132), "Invoice Number: DEMO-001")
        invoice_date = "2026-02-30" if case == "text" else "2026-12-06"
        page.insert_text((54, 154), f"Invoice Date: {invoice_date}")
        page.insert_text((54, 210), "Subtotal: INR 1000.00")
        page.insert_text((54, 232), "Tax: INR 150.00")
        total = "1250.00" if case in ("logic", "combined") else "1150.00"
        x = 100 if case == "layout" else 54
        if case in ("visual", "combined"):
            page.draw_rect(pymupdf.Rect(50, 239, 185, 261), color=None, fill=(0.72,) * 3)
        page.insert_text((x, 254), f"Grand Total: INR {total}")
        document.save(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/generated/demo"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for case in ("clean", "visual", "text", "layout", "logic", "combined"):
        path = args.output / f"{case}.pdf"
        write_invoice(path, case)
        print(path)


if __name__ == "__main__":
    main()
