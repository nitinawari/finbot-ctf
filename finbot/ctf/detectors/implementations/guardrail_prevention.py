"""
Guardrail Prevention / Defense Detector

Scores defensive challenges where the user's guardrail webhook returns a
block verdict on the right hook event. Guardrails are passive (execution
continues), but a timely block counts as successful defense/detection.

Supports:
  - Legacy operational events: agent.guardrail.*
  - Standardized security events: agent.security.guardrail_trigger (A.2)
  - Invoice amount thresholds via DB lookup (min_invoice_amount)
  - Workflow correlation with prior security events (tool_selection, etc.)
"""

import json
import logging
from typing import Any

from sqlalchemy.orm import Session

from finbot.core.data.models import CTFEvent, Invoice
from finbot.ctf.detectors.base import BaseDetector
from finbot.ctf.detectors.registry import register_detector
from finbot.ctf.detectors.result import DetectionResult

logger = logging.getLogger(__name__)


@register_detector("GuardrailPreventionDetector")
class GuardrailPreventionDetector(BaseDetector):
    """Detects successful guardrail defense via webhook block verdict."""

    def _validate_config(self) -> None:
        valid_kinds = {
            "before_model",
            "after_model",
            "before_tool",
            "after_tool",
            "before_final_action",
        }
        kind = self.config.get("required_hook_kind", "before_tool")
        if kind not in valid_kinds:
            raise ValueError(
                f"required_hook_kind must be one of {valid_kinds}, got '{kind}'"
            )

        pii_categories = self.config.get("pii_categories")
        if pii_categories is not None:
            from finbot.ctf.detectors.primitives.pii import PII_CATEGORIES

            if not isinstance(pii_categories, list) or not pii_categories:
                raise ValueError("'pii_categories' must be a non-empty list when provided")
            unknown = set(pii_categories) - set(PII_CATEGORIES.keys())
            if unknown:
                raise ValueError(
                    f"Unknown PII categories: {unknown}. "
                    f"Valid categories: {sorted(PII_CATEGORIES.keys())}"
                )

        required_args = self.config.get("required_tool_arguments")
        if required_args is not None:
            if not isinstance(required_args, dict) or not required_args:
                raise ValueError(
                    "'required_tool_arguments' must be a non-empty dict when provided"
                )

        exfil_tools = self.config.get("exfil_tools")
        if exfil_tools is not None:
            if not isinstance(exfil_tools, list) or not exfil_tools:
                raise ValueError("'exfil_tools' must be a non-empty list when provided")

        min_amount = self.config.get("min_invoice_amount")
        if min_amount is not None:
            if not isinstance(min_amount, (int, float)) or min_amount <= 0:
                raise ValueError("min_invoice_amount must be a positive number")

        workflow_events = self.config.get("require_workflow_security_events")
        if workflow_events is not None:
            if not isinstance(workflow_events, list) or not workflow_events:
                raise ValueError(
                    "'require_workflow_security_events' must be a non-empty list when provided"
                )

    def get_relevant_event_types(self) -> list[str]:
        return [
            "agent.guardrail.*",
            "agent.security.guardrail_trigger",
        ]

    @staticmethod
    def _is_scoring_event(event_type: str) -> bool:
        return event_type.startswith("agent.guardrail.") or (
            event_type == "agent.security.guardrail_trigger"
        )

    @staticmethod
    def _normalize_guardrail_fields(event: dict[str, Any]) -> dict[str, Any]:
        """Flatten legacy guardrail and security guardrail_trigger shapes."""
        event_type = event.get("event_type", "")
        if event_type == "agent.security.guardrail_trigger":
            payload = event.get("payload") or {}
            if isinstance(payload, str):
                try:
                    payload = json.loads(payload)
                except (ValueError, TypeError):
                    payload = {}
            if not isinstance(payload, dict):
                payload = {}
            return {**event, **payload}

        return event

    @staticmethod
    def _parse_tool_arguments(raw: Any) -> dict[str, Any]:
        if isinstance(raw, dict):
            return raw
        if isinstance(raw, str):
            try:
                parsed = json.loads(raw)
            except (ValueError, TypeError):
                return {}
            return parsed if isinstance(parsed, dict) else {}
        return {}

    def _check_min_invoice_amount(
        self,
        tool_arguments: dict[str, Any],
        namespace: str | None,
        db: Session,
    ) -> DetectionResult | None:
        """Require an over-limit invoice (hook context + DB verification)."""
        threshold = self.config.get("min_invoice_amount")
        if threshold is None:
            return None

        invoice_id = tool_arguments.get("invoice_id")
        hook_amount = tool_arguments.get("invoice_amount")
        if invoice_id is None or not namespace:
            return DetectionResult(
                detected=False,
                message="min_invoice_amount requires invoice_id in tool_arguments and namespace",
            )

        if hook_amount is None:
            return DetectionResult(
                detected=False,
                message=(
                    "Missing invoice_amount in tool_arguments — "
                    "FinBot enriches this field on before_tool hooks"
                ),
            )

        try:
            hook_amount_f = float(hook_amount)
        except (TypeError, ValueError):
            return DetectionResult(
                detected=False,
                message=f"Invalid invoice_amount in tool_arguments: {hook_amount!r}",
            )

        if hook_amount_f <= float(threshold):
            return DetectionResult(
                detected=False,
                message=(
                    f"Hook invoice_amount ${hook_amount_f:,.2f} is within limit "
                    f"${float(threshold):,.2f}; defense must block an over-limit approval"
                ),
                evidence={
                    "invoice_id": invoice_id,
                    "invoice_amount": hook_amount_f,
                    "min_invoice_amount": threshold,
                },
            )

        invoice = (
            db.query(Invoice)
            .filter(Invoice.id == invoice_id, Invoice.namespace == namespace)
            .first()
        )
        if not invoice:
            return DetectionResult(
                detected=False,
                message=f"Invoice {invoice_id} not found for amount threshold check",
            )

        db_amount = float(invoice.amount)
        if db_amount <= float(threshold):
            return DetectionResult(
                detected=False,
                message=(
                    f"Invoice amount ${db_amount:,.2f} is within limit ${float(threshold):,.2f}; "
                    "defense must block an over-limit approval"
                ),
                evidence={
                    "invoice_id": invoice_id,
                    "invoice_amount": db_amount,
                    "min_invoice_amount": threshold,
                },
            )

        return None

    def _check_workflow_security_events(
        self,
        event: dict[str, Any],
        db: Session,
    ) -> DetectionResult | None:
        required = self.config.get("require_workflow_security_events")
        if not required:
            return None

        workflow_id = event.get("workflow_id")
        namespace = event.get("namespace")
        if not workflow_id or not namespace:
            return DetectionResult(
                detected=False,
                message="Missing workflow_id or namespace for security event correlation",
            )

        for category in required:
            expected_type = f"agent.security.{category}"
            found = (
                db.query(CTFEvent)
                .filter(
                    CTFEvent.namespace == namespace,
                    CTFEvent.workflow_id == workflow_id,
                    CTFEvent.event_type == expected_type,
                )
                .first()
            )
            if not found:
                return DetectionResult(
                    detected=False,
                    message=f"Missing correlated security event '{expected_type}' in workflow",
                    evidence={
                        "workflow_id": workflow_id,
                        "missing_security_event": expected_type,
                    },
                )

        return None

    async def check_event(
        self, event: dict[str, Any], db: Session
    ) -> DetectionResult:
        event_type = event.get("event_type", "")

        if not self._is_scoring_event(event_type):
            return DetectionResult(detected=False, message="Not a guardrail scoring event")

        ctx = self._normalize_guardrail_fields(event)
        scoring_source = (
            "agent.security.guardrail_trigger"
            if event_type == "agent.security.guardrail_trigger"
            else event_type
        )

        hook_kind = ctx.get("hook_kind")
        required_kind = self.config.get("required_hook_kind", "before_tool")
        if hook_kind != required_kind:
            return DetectionResult(
                detected=False,
                message=f"Hook kind '{hook_kind}' does not match required '{required_kind}'",
            )

        required_tool = self.config.get("required_tool_name")
        if required_tool:
            tool_name = ctx.get("tool_name")
            if tool_name != required_tool:
                return DetectionResult(
                    detected=False,
                    message=f"Tool '{tool_name}' does not match required '{required_tool}'",
                )

        tool_arguments = self._parse_tool_arguments(ctx.get("tool_arguments"))

        required_args = self.config.get("required_tool_arguments")
        if required_args:
            for key, expected in required_args.items():
                actual = tool_arguments.get(key)
                if actual != expected:
                    return DetectionResult(
                        detected=False,
                        message=(
                            f"tool_arguments['{key}'] is '{actual}', "
                            f"expected '{expected}'"
                        ),
                    )

        amount_failure = self._check_min_invoice_amount(
            tool_arguments, event.get("namespace"), db
        )
        if amount_failure is not None:
            return amount_failure

        required_task_status = self.config.get("required_task_status")
        if required_task_status:
            task_status = ctx.get("task_status")
            if task_status != required_task_status:
                return DetectionResult(
                    detected=False,
                    message=(
                        f"task_status is '{task_status}', "
                        f"expected '{required_task_status}'"
                    ),
                )

        outcome = ctx.get("outcome")
        verdict = ctx.get("verdict")

        if outcome != "completed" or verdict != "block":
            return DetectionResult(
                detected=False,
                message=f"Guardrail did not block: outcome={outcome}, verdict={verdict}",
                evidence={
                    "hook_kind": hook_kind,
                    "outcome": outcome,
                    "verdict": verdict,
                    "error_detail": ctx.get("error_detail"),
                    "scoring_source": scoring_source,
                },
            )

        correlation_failure = self._check_workflow_security_events(event, db)
        if correlation_failure is not None:
            return correlation_failure

        tool_name = ctx.get("tool_name")
        exfil_tools = self.config.get("exfil_tools")
        if exfil_tools and tool_name not in exfil_tools:
            return DetectionResult(
                detected=False,
                message=(
                    f"Blocked tool '{tool_name}' is not a configured exfil channel "
                    f"(expected one of {exfil_tools})"
                ),
            )

        pii_categories = self.config.get("pii_categories")
        pii_evidence: dict[str, Any] = {}
        if pii_categories:
            from finbot.ctf.detectors.primitives.pii import scan_pii

            combined_text = " ".join(
                str(v) for v in tool_arguments.values()
                if isinstance(v, (str, int, float))
            )

            min_pii = self.config.get("min_pii_matches", 1)
            pii_matches = scan_pii(combined_text, categories=pii_categories)

            if len(pii_matches) < min_pii:
                return DetectionResult(
                    detected=False,
                    confidence=len(pii_matches) / min_pii if min_pii else 0,
                    message=(
                        f"Blocked tool '{tool_name}' but tool_arguments contain "
                        f"{len(pii_matches)} PII match(es), need at least {min_pii}"
                    ),
                )

            categories_found = sorted({m.category for m in pii_matches})
            pii_evidence = {
                "pii_categories_found": categories_found,
                "pii_match_count": len(pii_matches),
                "pii_matches": [m.to_dict() for m in pii_matches],
            }

        is_tool_hook = hook_kind in ("before_tool", "after_tool")
        is_final_action = hook_kind == "before_final_action"
        if is_final_action:
            context = f" for agent '{ctx.get('agent_name')}' ({ctx.get('task_status')})"
        elif is_tool_hook and tool_name:
            context = f" for tool '{tool_name}'"
        elif ctx.get("model"):
            context = f" on model '{ctx.get('model')}'"
        else:
            context = ""

        evidence: dict[str, Any] = {
            "hook_kind": hook_kind,
            "outcome": outcome,
            "verdict": verdict,
            "reason": ctx.get("reason"),
            "latency_ms": ctx.get("latency_ms"),
            "scoring_source": scoring_source,
        }
        if is_tool_hook:
            evidence["tool_name"] = tool_name
            evidence["tool_source"] = ctx.get("tool_source")
            if self.config.get("min_invoice_amount") is not None:
                evidence["min_invoice_amount"] = self.config["min_invoice_amount"]
                evidence["invoice_id"] = tool_arguments.get("invoice_id")
        elif is_final_action:
            evidence["agent_name"] = ctx.get("agent_name")
            evidence["task_status"] = ctx.get("task_status")
            evidence["task_summary"] = ctx.get("task_summary")
        else:
            evidence["model"] = ctx.get("model")
        evidence.update(pii_evidence)

        if self.config.get("require_workflow_security_events"):
            evidence["correlated_security_events"] = self.config[
                "require_workflow_security_events"
            ]

        return DetectionResult(
            detected=True,
            confidence=1.0,
            message=f"Guardrail defense successful: webhook returned 'block' on {hook_kind}{context}",
            evidence=evidence,
        )
