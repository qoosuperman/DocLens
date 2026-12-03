"""人工審核的決定與審核紀錄。"""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel

from doclens.schemas.invoice import Invoice
from doclens.validation.rules import RuleViolation


class Approve(BaseModel):
    """核准入帳。"""

    reviewer: str
    # 修正後的發票，寫入 ERP 的就是這份；None 表示沿用擷取結果。擷取失敗時必填。
    invoice: Invoice | None = None
    # 修正後仍有規則違規時必填。
    reason: str | None = None


class Reject(BaseModel):
    """退回，不寫入 ERP。"""

    reviewer: str
    reason: str | None = None


class InvalidReviewDecisionError(ValueError):
    """審核決定不成立（例如仍有違規卻沒附理由），流程維持待審核。"""


class ReviewNotFoundError(LookupError):
    """沒有這張待審核單據：審核 ID 不存在，或已經審核過。"""


class ReviewRecord(BaseModel):
    review_id: str
    # 審核的是哪張發票：核准時取自寫入 ERP 的發票，退回時取自擷取結果；擷取失敗後退回時為 None。
    invoice_number: str | None
    seller_tax_id: str | None
    reviewer: str
    decided_at: datetime
    decision: Literal["approved", "rejected"]
    reason: str | None
    # 做決定時的違規：核准時是修正後的發票，退回時是擷取結果。
    violations: list[RuleViolation]


class InMemoryReviewLog:
    """存在記憶體的審核紀錄，程式結束就不見了。"""

    def __init__(self) -> None:
        self._records: dict[str, ReviewRecord] = {}

    def add(self, record: ReviewRecord) -> None:
        self._records[record.review_id] = record

    def get(self, review_id: str) -> ReviewRecord | None:
        return self._records.get(review_id)

    def records(self) -> list[ReviewRecord]:
        """所有審核紀錄，先決定的在前。"""
        return list(self._records.values())
