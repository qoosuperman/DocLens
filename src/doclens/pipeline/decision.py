"""送審判斷：決定一張發票直接入帳，還是交給人工審核。

純函式，不呼叫任何外部服務。之後要改用信心度模型判斷時，只換這個函式。
"""

from enum import StrEnum

from pydantic import BaseModel

from doclens.extraction.schema import ExtractionResult
from doclens.validation.rules import RuleViolation


class ReviewReasonCode(StrEnum):
    EXTRACTION_FAILED = "extraction_failed"
    RULE_VIOLATION = "rule_violation"
    UNREADABLE_FIELDS = "unreadable_fields"
    PROMPT_INJECTION = "prompt_injection"


class ReviewReason(BaseModel):
    code: ReviewReasonCode
    detail: str


class ReviewDecision(BaseModel):
    reasons: list[ReviewReason]

    @property
    def needs_review(self) -> bool:
        """任一原因成立就送審；沒有原因就直接入帳。"""
        return bool(self.reasons)


def decide_review(
    extraction: ExtractionResult | None, violations: list[RuleViolation]
) -> ReviewDecision:
    """`extraction` 為 None 表示擷取重試到上限仍失敗（格式驗證或 OpenAI 暫時性錯誤）。"""
    reasons: list[ReviewReason] = []
    if extraction is None:
        reasons.append(
            ReviewReason(
                code=ReviewReasonCode.EXTRACTION_FAILED,
                detail="擷取重試到上限仍失敗",
            )
        )
    if violations:
        reasons.append(
            ReviewReason(
                code=ReviewReasonCode.RULE_VIOLATION,
                detail="；".join(violation.message for violation in violations),
            )
        )
    if extraction is not None and extraction.unreadable_fields:
        reasons.append(
            ReviewReason(
                code=ReviewReasonCode.UNREADABLE_FIELDS,
                detail=f"看不清楚的欄位：{'、'.join(extraction.unreadable_fields)}",
            )
        )
    if extraction is not None and extraction.instruction_text_detected:
        reasons.append(
            ReviewReason(
                code=ReviewReasonCode.PROMPT_INJECTION, detail="單據上有對 AI 下指令的文字"
            )
        )
    return ReviewDecision(reasons=reasons)
