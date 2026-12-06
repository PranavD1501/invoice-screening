"""Check invoice totals using decimal currency values."""

from dataclasses import dataclass
from decimal import Decimal
from typing import Literal


@dataclass(frozen=True)
class TotalCheck:
    status: Literal["consistent", "mismatch", "inconclusive"]
    printed_total: Decimal | None
    expected_total: Decimal | None
    discrepancy: Decimal | None


def check_total(
    subtotal: Decimal | None,
    tax: Decimal | None,
    total: Decimal | None,
) -> TotalCheck:
    """Compare subtotal plus tax with the printed total to within one paisa."""
    if any(value is not None and not value.is_finite() for value in (subtotal, tax, total)):
        raise ValueError("Invoice amounts must be finite decimal values.")

    expected = subtotal + tax if subtotal is not None and tax is not None else None
    if expected is None or total is None:
        return TotalCheck("inconclusive", total, expected, None)

    discrepancy = abs(total - expected)
    status = "consistent" if discrepancy <= Decimal("0.01") else "mismatch"
    return TotalCheck(status, total, expected, discrepancy)
