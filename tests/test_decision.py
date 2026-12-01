from fakes import raw_output

from doclens.extraction.schema import ExtractionResult
from doclens.pipeline.decision import ReviewReasonCode, Route, decide_review
from doclens.validation.rules import RuleViolation


def extraction(
    unreadable_fields: list[str] | None = None, instruction_text_detected: bool = False
) -> ExtractionResult:
    return ExtractionResult.model_validate_json(
        raw_output(
            unreadable_fields=unreadable_fields or [],
            instruction_text_detected=instruction_text_detected,
        )
    )


def test_clean_extraction_without_violations_is_posted() -> None:
    decision = decide_review(extraction(), [])

    assert decision.route is Route.POST
    assert decision.reasons == []


def test_rule_violations_are_sent_to_review() -> None:
    violations = [
        RuleViolation(rule="total", message="總計 9999 ≠ 銷售額 4200 + 稅額 210"),
        RuleViolation(rule="seller_tax_id", message="賣方統編 22099132 檢查碼錯誤"),
    ]

    decision = decide_review(extraction(), violations)

    assert decision.route is Route.REVIEW
    [reason] = decision.reasons
    assert reason.code is ReviewReasonCode.RULE_VIOLATION
    assert "總計 9999" in reason.detail
    assert "賣方統編 22099132" in reason.detail


def test_unreadable_fields_are_sent_to_review() -> None:
    decision = decide_review(extraction(unreadable_fields=["seller_tax_id", "total"]), [])

    assert decision.route is Route.REVIEW
    [reason] = decision.reasons
    assert reason.code is ReviewReasonCode.UNREADABLE_FIELDS
    assert "seller_tax_id" in reason.detail
    assert "total" in reason.detail


def test_detected_instruction_text_is_sent_to_review() -> None:
    decision = decide_review(extraction(instruction_text_detected=True), [])

    assert decision.route is Route.REVIEW
    assert [reason.code for reason in decision.reasons] == [ReviewReasonCode.PROMPT_INJECTION]


def test_failed_extraction_is_sent_to_review() -> None:
    decision = decide_review(None, [])

    assert decision.route is Route.REVIEW
    assert [reason.code for reason in decision.reasons] == [ReviewReasonCode.EXTRACTION_FAILED]


def test_every_matching_condition_is_listed_as_a_reason() -> None:
    violations = [RuleViolation(rule="total", message="總計 9999 ≠ 銷售額 4200 + 稅額 210")]

    decision = decide_review(
        extraction(unreadable_fields=["total"], instruction_text_detected=True), violations
    )

    assert decision.route is Route.REVIEW
    assert {reason.code for reason in decision.reasons} == {
        ReviewReasonCode.RULE_VIOLATION,
        ReviewReasonCode.UNREADABLE_FIELDS,
        ReviewReasonCode.PROMPT_INJECTION,
    }
