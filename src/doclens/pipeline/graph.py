"""發票處理流程：擷取 → 規則檢核 → 送審判斷 → 寫入 ERP，或送審時暫停等待人工審核。"""

import uuid
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel

from doclens.extraction.extract import ExtractionError
from doclens.extraction.schema import ExtractionResult
from doclens.pipeline.decision import (
    ReviewDecision,
    ReviewReason,
    ReviewReasonCode,
    decide_review,
)
from doclens.pipeline.erp import Erp, TransientErpError
from doclens.pipeline.review import (
    Approve,
    InMemoryReviewLog,
    InvalidReviewDecisionError,
    Reject,
    ReviewNotFoundError,
    ReviewRecord,
)
from doclens.retry import Backoff
from doclens.schemas.invoice import Invoice
from doclens.validation.rules import RuleViolation, check_invoice

# 擷取一份單據；重試到上限仍失敗（格式驗證或 OpenAI 暫時性錯誤）時丟出 `ExtractionError`。
Extractor = Callable[[Path], ExtractionResult]


class Booked(BaseModel):
    status: Literal["booked"] = "booked"
    erp_id: str
    # 擷取失敗、由審核人員填入發票後核准時為 None。
    extraction: ExtractionResult | None


class NeedsReview(BaseModel):
    status: Literal["needs_review"] = "needs_review"
    # 交給 `resolve_review` 指定要審核哪一張。
    review_id: str
    # 送出的原始單據，審核時對照用。
    document: Path
    # 擷取失敗時為 None。
    extraction: ExtractionResult | None
    reasons: list[ReviewReason]


class BookingFailed(BaseModel):
    """發票沒有入帳：ERP 暫時性錯誤重試用盡，或審核核准後寫入 ERP 失敗。"""

    status: Literal["booking_failed"] = "booking_failed"
    # 擷取失敗、由審核人員填入發票後核准時為 None。
    extraction: ExtractionResult | None
    error: str


class Rejected(BaseModel):
    status: Literal["rejected"] = "rejected"
    review_id: str


class _State(TypedDict, total=False):
    document: Path
    extraction: ExtractionResult | None
    # 擷取結果轉成的發票，直接入帳時寫入 ERP 的就是這份。
    invoice: Invoice
    violations: list[RuleViolation]
    decision: ReviewDecision
    review: ReviewRecord
    # 審核人員這次核准要寫入 ERP 的發票。跟 `invoice` 分開放，入帳失敗回到待審核後，
    # 再核准時沿用的才會是擷取結果，而不是上一次核准的修正。
    approved_invoice: Invoice
    erp_id: str
    booking_error: str


class _Resolution(TypedDict):
    """`resolve_review` 傳給暫停中流程的審核結果。"""

    record: ReviewRecord
    # 核准時是要寫入 ERP 的發票；退回時為 None。
    invoice: Invoice | None


# 流程存進 checkpoint 的自訂型別。LangGraph 預設會反序列化任何型別但記警告，之後的版本會擋下；
# 明確列出才不會被擋，也不會反序列化清單以外的型別。巢狀的 Pydantic model 跟著最外層還原，
# 不用列；Enum 會單獨序列化，要列。
_CHECKPOINT_TYPES: list[type] = [
    ExtractionResult,
    Invoice,
    RuleViolation,
    ReviewDecision,
    ReviewReasonCode,
    ReviewRecord,
]


def checkpoint_serde() -> JsonPlusSerializer:
    """建立流程用的 checkpointer 時傳入，例如 `InMemorySaver(serde=checkpoint_serde())`。"""
    return JsonPlusSerializer(allowed_msgpack_modules=_CHECKPOINT_TYPES)


class Pipeline:
    def __init__(
        self,
        *,
        extractor: Extractor,
        erp: Erp,
        backoff: Backoff,
        checkpointer: BaseCheckpointSaver[str],
        review_log: InMemoryReviewLog,
    ) -> None:
        """`checkpointer` 保存送審時暫停的流程，`serde` 要用 `checkpoint_serde()`。"""
        self._checkpointer = checkpointer
        self._review_log = review_log
        self._graph = _build_graph(extractor, erp, backoff, checkpointer, review_log)

    def submit(self, document: Path) -> Booked | NeedsReview | BookingFailed:
        """擷取重試到上限仍失敗時送審；ERP 暫時性錯誤重試用盡時回傳 `BookingFailed`。都不丟例外。

        送審時流程暫停，等 `resolve_review` 接續。

        其他例外原樣丟出：不支援的檔案格式（`ValueError`）、OpenAI 非暫時性的 API 錯誤
        （`openai.APIError`）、ERP 非暫時性的錯誤。
        """
        review_id = uuid.uuid4().hex
        state = self._graph.invoke({"document": document}, _thread_config(review_id))
        decision = state["decision"]
        if decision.needs_review:
            return _needs_review(review_id, state)
        if "booking_error" in state:
            return BookingFailed(extraction=state["extraction"], error=state["booking_error"])
        return Booked(erp_id=state["erp_id"], extraction=state["extraction"])

    def resolve_review(
        self, review_id: str, decision: Approve | Reject
    ) -> Booked | BookingFailed | Rejected:
        """從送審時暫停的地方接續流程。

        核准後寫入 ERP 失敗（暫時性錯誤重試用盡，或非暫時性錯誤）時回傳 `BookingFailed`，
        單據回到待審核，不留審核紀錄。
        核准時重新檢核規則。以下情況丟出 `InvalidReviewDecisionError`，單據維持待審核：
        沒填審核人；修正後仍有違規卻沒附理由；擷取失敗卻沒附發票。審核 ID 不存在或已審核過時
        丟出 `ReviewNotFoundError`。
        """
        config = _thread_config(review_id)
        snapshot = self._graph.get_state(config)
        if not snapshot.interrupts:
            raise ReviewNotFoundError(review_id)
        if not decision.reviewer.strip():
            raise InvalidReviewDecisionError("必須填寫審核人名稱")
        # 只有空白的理由視同沒填。
        reason = decision.reason.strip() if decision.reason and decision.reason.strip() else None
        if isinstance(decision, Approve):
            invoice = decision.invoice or snapshot.values.get("invoice")
            if invoice is None:
                raise InvalidReviewDecisionError("擷取失敗，核准必須附上發票")
            violations = self.recheck(invoice)
            if violations and reason is None:
                raise InvalidReviewDecisionError("修正後仍有規則違規，核准必須附上理由")
        else:
            invoice = None
            violations = snapshot.values["violations"]
        reviewed_invoice = invoice or snapshot.values.get("invoice")
        resolution: _Resolution = {
            "record": ReviewRecord(
                review_id=review_id,
                invoice_number=reviewed_invoice.invoice_number if reviewed_invoice else None,
                seller_tax_id=reviewed_invoice.seller_tax_id if reviewed_invoice else None,
                reviewer=decision.reviewer,
                decided_at=datetime.now(UTC),
                decision="rejected" if invoice is None else "approved",
                reason=reason,
                violations=violations,
            ),
            "invoice": invoice,
        }
        state = self._graph.invoke(Command(resume=resolution), config)
        if invoice is None:
            return Rejected(review_id=review_id)
        # 核准後寫入 ERP 失敗時，流程回到待審核，可以再核准一次。
        if "__interrupt__" in state:
            return BookingFailed(extraction=state["extraction"], error=state["booking_error"])
        return Booked(erp_id=state["erp_id"], extraction=state["extraction"])

    def recheck(self, invoice: Invoice) -> list[RuleViolation]:
        """審核時依修正後的發票重新檢核，跟核准時 `resolve_review` 用的是同一套規則。"""
        return check_invoice(invoice)

    def review_records(self) -> list[ReviewRecord]:
        """所有審核紀錄，先決定的在前。"""
        return self._review_log.records()

    def pending_reviews(self) -> list[NeedsReview]:
        """所有暫停等待審核的單據，先送審的在前。"""
        # 用每條 thread 最早的 checkpoint 當送出時間；入帳失敗回到待審核的單據不會排到後面。
        submitted_at: dict[str, str] = {}
        for checkpoint in self._checkpointer.list(None):
            review_id = _review_id(checkpoint.config)
            created_at = checkpoint.checkpoint["ts"]
            submitted_at[review_id] = min(created_at, submitted_at.get(review_id, created_at))
        snapshots = [
            self._graph.get_state(_thread_config(review_id))
            for review_id in sorted(submitted_at, key=submitted_at.__getitem__)
        ]
        return [
            _needs_review(_review_id(snapshot.config), snapshot.values)
            for snapshot in snapshots
            if snapshot.interrupts
        ]


# 每次送出用一條獨立的 thread，thread ID 就是審核 ID。
def _thread_config(review_id: str) -> RunnableConfig:
    return {"configurable": {"thread_id": review_id}}


def _review_id(config: RunnableConfig) -> str:
    return str(config["configurable"]["thread_id"])


# `state` 是 graph 回傳或 checkpoint 存的 state，LangGraph 的型別只標成 dict。
def _needs_review(review_id: str, state: Mapping[str, Any]) -> NeedsReview:
    return NeedsReview(
        review_id=review_id,
        document=state["document"],
        extraction=state["extraction"],
        reasons=state["decision"].reasons,
    )


def _build_graph(
    extractor: Extractor,
    erp: Erp,
    backoff: Backoff,
    checkpointer: BaseCheckpointSaver[str],
    review_log: InMemoryReviewLog,
) -> CompiledStateGraph[_State]:
    def extract(state: _State) -> _State:
        try:
            return {"extraction": extractor(state["document"])}
        except ExtractionError:
            return {"extraction": None}

    def check(state: _State) -> _State:
        extraction = state["extraction"]
        if extraction is None:
            return {"violations": []}
        invoice = extraction.invoice.to_invoice()
        return {"invoice": invoice, "violations": check_invoice(invoice)}

    # 回傳型別列出可能的下一步，LangGraph 靠它畫出分支。
    def decide(state: _State) -> Command[Literal["book", "await_review"]]:
        decision = decide_review(state["extraction"], state["violations"])
        return Command(
            update={"decision": decision},
            goto="await_review" if decision.needs_review else "book",
        )

    # 接續時這個節點會從頭重新執行，所以這裡不能有副作用，寫紀錄放在之後的節點。
    def await_review(state: _State) -> Command[Literal["book", "record_review"]]:
        resolution: _Resolution = interrupt(None)
        if resolution["invoice"] is None:
            return Command(update={"review": resolution["record"]}, goto="record_review")
        return Command(
            update={"review": resolution["record"], "approved_invoice": resolution["invoice"]},
            goto="book",
        )

    def record_review(state: _State) -> _State:
        review_log.add(state["review"])
        return {}

    # 經過審核的單據（state 有 "review"）入帳成功才寫紀錄；任何寫入失敗都回到待審核，
    # 不讓審核過的單據卡在流程中間。直接入帳時，非暫時性錯誤照舊原樣丟出。
    # "__end__" 就是 END 的值，直接寫字串 mypy 才能對上 Literal（END 的型別是 str）。
    def book(state: _State) -> Command[Literal["record_review", "await_review", "__end__"]]:
        reviewed = "review" in state
        invoice = state["approved_invoice"] if reviewed else state["invoice"]
        try:
            erp_id = backoff.call(
                lambda: erp.book_invoice(invoice),
                is_transient=lambda error: isinstance(error, TransientErpError),
            )
        except Exception as error:
            if not reviewed and not isinstance(error, TransientErpError):
                raise
            return Command(
                update={"booking_error": str(error)},
                goto="await_review" if reviewed else "__end__",
            )
        return Command(update={"erp_id": erp_id}, goto="record_review" if reviewed else "__end__")

    graph = StateGraph(_State)
    graph.add_node("extract", extract)
    graph.add_node("check", check)
    graph.add_node("decide", decide)
    graph.add_node("await_review", await_review)
    graph.add_node("record_review", record_review)
    graph.add_node("book", book)
    graph.add_edge(START, "extract")
    graph.add_edge("extract", "check")
    graph.add_edge("check", "decide")
    graph.add_edge("record_review", END)
    return graph.compile(checkpointer=checkpointer)
