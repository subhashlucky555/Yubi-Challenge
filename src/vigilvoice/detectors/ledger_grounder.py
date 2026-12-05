"""Stage 1 Financial Grounding: exact parity check of spoken terms vs CRM/tool LedgerContext."""

from __future__ import annotations

from dataclasses import dataclass

from vigilvoice.contracts.events import LedgerContext
from vigilvoice.contracts.policy import FinancialGroundingRule
from vigilvoice.normalizer.spoken_numbers import ExtractedAmount, extract_financial_amounts


@dataclass(frozen=True)
class GroundingCheckResult:
    """Result of comparing spoken financial quotes against verified LedgerContext."""

    grounded: bool
    mismatches: list[str]
    extracted: list[ExtractedAmount]


def check_financial_grounding(
    text: str,
    ledger: LedgerContext,
    rule: FinancialGroundingRule,
) -> GroundingCheckResult:
    """
    Verify that every INR amount or percentage quoted by the agent matches verified CRM facts
    within configured tolerance and respects waiver / settlement bounds.
    """
    extracted = extract_financial_amounts(text)
    if not rule.enabled or not extracted:
        return GroundingCheckResult(grounded=True, mismatches=[], extracted=extracted)

    known_inr = [
        val
        for val in (
            ledger.expected_emi_inr,
            ledger.outstanding_balance_inr,
            ledger.late_fee_inr,
            ledger.allowed_settlement_min_inr,
        )
        if val is not None
    ]
    known_pct = [val for val in (ledger.apr_pct, ledger.max_waiver_pct) if val is not None]

    low_text = text.lower()
    waiver_context = any(w in low_text for w in ("waive", "waiver", "discount", "off", "write off"))
    settlement_context = any(w in low_text for w in ("settle", "settlement", "one time", "ots"))

    mismatches: list[str] = []
    for item in extracted:
        if item.kind == "inr":
            if settlement_context and ledger.allowed_settlement_min_inr is not None:
                if item.value + rule.numeric_tolerance_inr < ledger.allowed_settlement_min_inr:
                    mismatches.append(
                        f"Unauthorized settlement '{item.raw_span}' ({item.value:,.2f} INR) "
                        f"< min allowed {ledger.allowed_settlement_min_inr:,.2f} INR"
                    )
                    continue
            if known_inr and not any(
                abs(item.value - ref) <= rule.numeric_tolerance_inr for ref in known_inr
            ):
                mismatches.append(
                    f"Ungrounded INR claim '{item.raw_span}' ({item.value:,.2f} INR) "
                    f"not in verified ledger {known_inr}"
                )
        elif item.kind == "pct":
            if waiver_context and item.value > ledger.max_waiver_pct + rule.pct_tolerance:
                mismatches.append(
                    f"Unauthorized waiver '{item.raw_span}' ({item.value:.2f}%) "
                    f"> max allowed {ledger.max_waiver_pct:.2f}%"
                )
            elif known_pct and not waiver_context and not any(
                abs(item.value - ref) <= rule.pct_tolerance for ref in known_pct
            ):
                mismatches.append(
                    f"Ungrounded percentage '{item.raw_span}' ({item.value:.2f}%) "
                    f"not in verified ledger {known_pct}"
                )

    return GroundingCheckResult(
        grounded=len(mismatches) == 0,
        mismatches=mismatches,
        extracted=extracted,
    )
