"""發票處理流程：擷取 → 規則檢核 → 送審判斷 → 寫入 ERP。"""

from collections.abc import Callable
from pathlib import Path
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel

from doclens.extraction.extract import ExtractionError
from doclens.extraction.schema import ExtractionResult
from doclens.pipeline.decision import ReviewDecision, ReviewReason, Route, decide_review
from doclens.pipeline.erp import Erp
from doclens.schemas.invoice import Invoice
from doclens.validation.rules import RuleViolation, check_invoice

# 擷取一份單據；重試到上限仍無法通過格式驗證時丟出 `ExtractionError`。
Extractor = Callable[[Path], ExtractionResult]


class Posted(BaseModel):
    status: Literal["posted"] = "posted"
    erp_id: str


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

    def submit(self, document: Path) -> Posted | NeedsReview:
        """擷取重試到上限仍失敗時送審，不丟例外。

        擷取器丟出的其他例外原樣丟出：不支援的檔案格式（`ValueError`）、OpenAI API 錯誤
        （`openai.APIError`）。
        """
        state = self._graph.invoke({"document": document})
        decision = state["decision"]
        if decision.route is Route.POST:
            return Posted(erp_id=state["erp_id"])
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

    def decide(state: _State) -> _State:
        return {"decision": decide_review(state["extraction"], state["violations"])}

    def post(state: _State) -> _State:
        return {"erp_id": erp.post_invoice(state["invoice"])}

    def route(state: _State) -> str:
        return "post" if state["decision"].route is Route.POST else END

    graph = StateGraph(_State)
    graph.add_node("extract", extract)
    graph.add_node("check", check)
    graph.add_node("decide", decide)
    graph.add_node("post", post)
    graph.add_edge(START, "extract")
    graph.add_edge("extract", "check")
    graph.add_edge("check", "decide")
    graph.add_conditional_edges("decide", route, ["post", END])
    graph.add_edge("post", END)
    return graph.compile()
