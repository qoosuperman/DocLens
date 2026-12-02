"""發票處理流程：擷取 → 規則檢核 → 送審判斷 → 寫入 ERP。"""

from collections.abc import Callable
from pathlib import Path
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command
from pydantic import BaseModel

from doclens.extraction.extract import ExtractionError
from doclens.extraction.schema import ExtractionResult
from doclens.pipeline.decision import ReviewDecision, ReviewReason, decide_review
from doclens.pipeline.erp import Erp, TransientErpError
from doclens.retry import Backoff
from doclens.schemas.invoice import Invoice
from doclens.validation.rules import RuleViolation, check_invoice

# 擷取一份單據；重試到上限仍失敗（格式驗證或 OpenAI 暫時性錯誤）時丟出 `ExtractionError`。
Extractor = Callable[[Path], ExtractionResult]


class Booked(BaseModel):
    status: Literal["booked"] = "booked"
    erp_id: str
    extraction: ExtractionResult


class NeedsReview(BaseModel):
    status: Literal["needs_review"] = "needs_review"
    # 擷取失敗時為 None。
    extraction: ExtractionResult | None
    reasons: list[ReviewReason]


class BookingFailed(BaseModel):
    """ERP 暫時性錯誤重試用盡，發票沒有入帳。"""

    status: Literal["booking_failed"] = "booking_failed"
    extraction: ExtractionResult
    error: str


class _State(TypedDict, total=False):
    document: Path
    extraction: ExtractionResult | None
    invoice: Invoice
    violations: list[RuleViolation]
    decision: ReviewDecision
    erp_id: str
    booking_error: str


class Pipeline:
    def __init__(self, *, extractor: Extractor, erp: Erp, backoff: Backoff) -> None:
        self._graph = _build_graph(extractor, erp, backoff)

    def submit(self, document: Path) -> Booked | NeedsReview | BookingFailed:
        """擷取重試到上限仍失敗時送審；ERP 暫時性錯誤重試用盡時回傳 `BookingFailed`。都不丟例外。

        其他例外原樣丟出：不支援的檔案格式（`ValueError`）、OpenAI 非暫時性的 API 錯誤
        （`openai.APIError`）、ERP 非暫時性的錯誤。
        """
        state = self._graph.invoke({"document": document})
        decision = state["decision"]
        if decision.needs_review:
            return NeedsReview(extraction=state["extraction"], reasons=decision.reasons)
        if "booking_error" in state:
            return BookingFailed(extraction=state["extraction"], error=state["booking_error"])
        return Booked(erp_id=state["erp_id"], extraction=state["extraction"])


def _build_graph(extractor: Extractor, erp: Erp, backoff: Backoff) -> CompiledStateGraph[_State]:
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

    # 回傳型別列出可能的下一步，LangGraph 靠它畫出分支。"__end__" 就是 END 的值，
    # 直接寫字串 mypy 才能對上 Literal（END 的型別是 str）。
    def decide(state: _State) -> Command[Literal["book", "__end__"]]:
        decision = decide_review(state["extraction"], state["violations"])
        return Command(
            update={"decision": decision},
            goto="__end__" if decision.needs_review else "book",
        )

    def book(state: _State) -> _State:
        try:
            erp_id = backoff.call(
                lambda: erp.book_invoice(state["invoice"]),
                is_transient=lambda error: isinstance(error, TransientErpError),
            )
        except TransientErpError as error:
            return {"booking_error": str(error)}
        return {"erp_id": erp_id}

    graph = StateGraph(_State)
    graph.add_node("extract", extract)
    graph.add_node("check", check)
    graph.add_node("decide", decide)
    graph.add_node("book", book)
    graph.add_edge(START, "extract")
    graph.add_edge("extract", "check")
    graph.add_edge("check", "decide")
    graph.add_edge("book", END)
    return graph.compile()
