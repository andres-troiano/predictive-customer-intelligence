"""Lifecycle contract constants and documented vs assumed distinctions.

This module is the machine-readable companion to the public lifecycle narrative in
`docs/methodology/subscription_lifecycle.md`. It does not redefine monetary or
analytical-population payment rules.
"""

from __future__ import annotations

from datetime import date
from typing import Final

# --- Documented KKBox / competition semantics (source facts) ---
DOCUMENTED_CHURN_DEFINITION: Final[str] = (
    "No new valid service subscription within 30 days after the current "
    "membership expires (KKBox competition rules / data documentation)."
)
DOCUMENTED_CANCEL_NOTE: Final[str] = (
    "is_cancel indicates active cancellation in the transaction; cancellation "
    "does not imply churn. Users may cancel due to plan changes or other reasons."
)
DOCUMENTED_EXPIRE_FIELD: Final[str] = (
    "membership_expire_date is the membership expiration associated with the "
    "transaction after it is applied."
)

# --- Project-specific assumptions (owner-approved M1.B working contract) ---
GRACE_PERIOD_DAYS: Final[int] = 30
OBSERVATION_END: Final[date] = date(2017, 3, 31)
OBSERVATION_START: Final[date] = date(2015, 1, 1)

# Inclusive grace: renewal on expire + 30 continues the episode.
GRACE_INCLUSIVE: Final[bool] = True

# Primary same-day policy: process cancellations before non-cancel updates.
# Rationale: competition examples treat cancel as plan-change bookkeeping that
# adjusts expiration before a same-day renewal establishes the new plan.
# This is NOT a claim of true intra-day chronology.
PRIMARY_SAME_DAY_POLICY: Final[str] = "cancel_before_renew"
SENSITIVITY_SAME_DAY_POLICY: Final[str] = "renew_before_cancel"

# Expiration validity window for entitlement updates (project rule).
EXPIRE_VALID_MIN: Final[date] = date(2015, 1, 1)
EXPIRE_VALID_MAX: Final[date] = date(2030, 12, 31)

# Landmarks / horizon used only for lifecycle validation diagnostics.
LANDMARKS_DAYS: Final[tuple[int, ...]] = (30, 60)
HORIZON_DAYS: Final[int] = 180
