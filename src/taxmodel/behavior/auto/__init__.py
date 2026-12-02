"""Auto-loan interest responses to an auto-interest deduction."""

from taxmodel.behavior.auto.hanson import (
    DEFAULTS,
    ZERO_RESPONSE,
    auto_interest_hanson,
)

__all__ = ["DEFAULTS", "ZERO_RESPONSE", "auto_interest_hanson"]
