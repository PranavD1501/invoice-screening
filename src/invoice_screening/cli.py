"""Command-line entry point for the invoice baseline."""

import argparse
import json
from dataclasses import asdict
from decimal import Decimal, InvalidOperation

from invoice_screening.baseline.arithmetic import check_total
from invoice_screening.baseline.screening import screen_pdf


def parse_amount(value: str) -> Decimal:
    try:
        amount = Decimal(value)
    except InvalidOperation as exc:
        raise argparse.ArgumentTypeError("enter a decimal amount such as 1250.00") from exc
    if not amount.is_finite():
        raise argparse.ArgumentTypeError("enter a finite decimal amount")
    return amount


def main() -> None:
    parser = argparse.ArgumentParser(description="Invoice fraud-risk screening")
    commands = parser.add_subparsers(dest="command", required=True)
    total_parser = commands.add_parser("check-total", help="Compare the printed and calculated totals")
    total_parser.add_argument("--subtotal", type=parse_amount)
    total_parser.add_argument("--tax", type=parse_amount)
    total_parser.add_argument("--total", type=parse_amount)
    screen_parser = commands.add_parser("screen", help="Run the four-branch PDF baseline")
    screen_parser.add_argument("pdf")
    args = parser.parse_args()

    if args.command == "screen":
        try:
            result = screen_pdf(args.pdf)
        except ModuleNotFoundError as exc:
            if exc.name != "pymupdf":
                raise
            parser.error('PDF screening requires PyMuPDF. Install with python -m pip install -e ".[pdf]".')
        except (ValueError, OSError, RuntimeError) as exc:
            parser.error(str(exc))
    else:
        result = check_total(args.subtotal, args.tax, args.total)
    print(json.dumps(asdict(result), default=str, indent=2))


if __name__ == "__main__":
    main()
