"""3-Way Triage Engine for OmniInspect-AI.

Implements Accept / Reject / Review industrial inspection triage based on
anomaly/defect confidence scores and condition uncertainty thresholds.
"""

from enum import Enum
from typing import Dict, Any, Optional
from dataclasses import dataclass, field


class TriageDecision(str, Enum):
    """3-Way Triage Decision classes."""
    ACCEPT = "ACCEPT"  # Confirmed non-defective product
    REJECT = "REJECT"  # Confirmed defective product
    REVIEW = "REVIEW"  # Borderline or high condition uncertainty, routed to human inspector


@dataclass
class TriageResult:
    """Output container for triage evaluation."""
    decision: TriageDecision
    final_score: float
    condition_uncertainty: float
    reason: str
    details: Dict[str, Any] = field(default_factory=dict)


class TriageEngine:
    """Triage engine that maps combined scores and condition indicators into 3-way actions."""

    def __init__(
        self,
        tau_reject: float = 0.65,
        tau_accept: float = 0.35,
        max_condition_uncertainty: float = 0.40,
    ) -> None:
        """Initialize TriageEngine.

        Args:
            tau_reject: Score threshold above which a part is immediately rejected.
            tau_accept: Score threshold below which a part is accepted (if uncertainty is low).
            max_condition_uncertainty: Condition uncertainty threshold above which
                                       ambiguity triggers manual review.
        """
        if tau_accept >= tau_reject:
            raise ValueError(f"tau_accept ({tau_accept}) must be strictly less than tau_reject ({tau_reject})")

        self.tau_reject = float(tau_reject)
        self.tau_accept = float(tau_accept)
        self.max_condition_uncertainty = float(max_condition_uncertainty)

    def evaluate(
        self,
        final_score: float,
        condition_uncertainty: float = 0.0,
        extra_info: Optional[Dict[str, Any]] = None,
    ) -> TriageResult:
        """Evaluate a sample's inspection score and condition uncertainty.

        Rules:
            1. If final_score >= tau_reject -> REJECT.
            2. If condition_uncertainty > max_condition_uncertainty -> REVIEW (optical/environmental ambiguity).
            3. If final_score <= tau_accept -> ACCEPT (confident normal).
            4. Otherwise (tau_accept < final_score < tau_reject) -> REVIEW (borderline anomaly).

        Args:
            final_score: Fused anomaly/defect score in [0.0, 1.0].
            condition_uncertainty: Estimated uncertainty or illumination disturbance in [0.0, 1.0].
            extra_info: Optional dictionary containing branch scores, bounding boxes, etc.

        Returns:
            TriageResult containing decision, score, uncertainty, and rationale.
        """
        score = float(max(0.0, min(1.0, final_score)))
        uncertainty = float(max(0.0, min(1.0, condition_uncertainty)))
        details = extra_info or {}

        if score >= self.tau_reject:
            return TriageResult(
                decision=TriageDecision.REJECT,
                final_score=score,
                condition_uncertainty=uncertainty,
                reason=f"Score ({score:.3f}) >= reject threshold ({self.tau_reject:.3f})",
                details=details,
            )

        if uncertainty > self.max_condition_uncertainty:
            return TriageResult(
                decision=TriageDecision.REVIEW,
                final_score=score,
                condition_uncertainty=uncertainty,
                reason=(
                    f"Condition uncertainty ({uncertainty:.3f}) exceeds threshold "
                    f"({self.max_condition_uncertainty:.3f}) - illumination shift ambiguity"
                ),
                details=details,
            )

        if score <= self.tau_accept:
            return TriageResult(
                decision=TriageDecision.ACCEPT,
                final_score=score,
                condition_uncertainty=uncertainty,
                reason=f"Score ({score:.3f}) <= accept threshold ({self.tau_accept:.3f}) with clean condition",
                details=details,
            )

        return TriageResult(
            decision=TriageDecision.REVIEW,
            final_score=score,
            condition_uncertainty=uncertainty,
            reason=(
                f"Borderline score ({score:.3f}) in uncertainty band "
                f"({self.tau_accept:.3f}, {self.tau_reject:.3f})"
            ),
            details=details,
        )
