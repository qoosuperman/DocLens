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
from doclens.pipeline.erp import Erp
from doclens.schemas.invoice import Invoice
from doclens.validation.rules import RuleViolation, check_invoice

# 擷取一份單據；重試到上限仍無法通過格式驗證時丟出 `ExtractionError`。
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


class _State(TypedDict, total=False):
    document: Path
    extraction: ExtractionResult | None
    invoice: Invoice
    violations: list[RuleViolation]
    decision: ReviewDecision
    erp_id: str


class Pipeline:
    def __init__(self, *, extractor: Extractor, erp: Erp) -> None:
        self._graph = _build_graph(extractor, erp)

    def submit(self, document: Path) -> Booked | NeedsReview:
        """擷取重試到上限仍失敗時送審，不丟例外。

        擷取器丟出的其他例外原樣丟出：不支援的檔案格式（`ValueError`）、OpenAI API 錯誤
        （`openai.APIError`）。
        """
        state = self._graph.invoke({"document": document})
        decision = state["decision"]
        if not decision.needs_review:
            return Booked(erp_id=state["erp_id"], extraction=state["extraction"])
        return NeedsReview(extraction=state["extraction"], reasons=decision.reasons)


def _build_graph(extractor: Extractor, erp: Erp) -> CompiledStateGraph[_State]:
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
        return {"erp_id": erp.book_invoice(state["invoice"])}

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
