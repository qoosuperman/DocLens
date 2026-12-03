"""審核頁：對照原圖修正欄位，核准或退回待審核的單據。

只呼叫流程對外的操作，不包含業務邏輯。修正後的規則檢核用的是核准時流程重新檢核的同一個
`check_invoice`；仍有違規卻沒附理由的核准，由 `resolve_review` 擋下，這裡只顯示它的訊息。
"""

from datetime import date
from decimal import Decimal
from typing import Any

import streamlit as st
from pydantic import ValidationError

from doclens.config import Settings
from doclens.pipeline.graph import Booked, BookingFailed, NeedsReview, Rejected
from doclens.pipeline.review import (
    Approve,
    InvalidReviewDecisionError,
    Reject,
    ReviewNotFoundError,
)
from doclens.schemas.invoice import Invoice
from doclens.ui import shared
from doclens.validation.rules import check_invoice

_ITEM_COLUMNS = {
    "description": "品名",
    "quantity": "數量",
    "unit_price": "單價",
    "amount": "小計",
}


def _label(index: int, review: NeedsReview) -> str:
    number = review.extraction.invoice.invoice_number if review.extraction else "（擷取失敗）"
    codes = "、".join(reason.code for reason in review.reasons)
    return f"{index}. {number}｜{codes}"


def _show_result(result: Booked | BookingFailed | Rejected) -> None:
    if isinstance(result, Booked):
        st.success(f"已核准入帳，ERP 單號 {result.erp_id}")
    elif isinstance(result, BookingFailed):
        st.error("寫入 ERP 失敗，單據回到待審核")
        st.text(result.error)
    else:
        st.info("已退回，沒有寫入 ERP")


def _decimal(value: Any) -> Decimal | None:
    # 先轉 str，避免 Decimal(float) 帶進二進位誤差。
    return None if value is None else Decimal(str(value))


def _edit_invoice(review: NeedsReview) -> Invoice | None:
    """顯示可編輯的欄位，回傳修正後的發票；格式不符時顯示錯誤並回傳 None。"""
    extracted = review.extraction.invoice if review.extraction else None
    # key 帶審核 ID，換一張單據時欄位會重新帶入那張的擷取結果。
    key = review.review_id
    invoice_number = st.text_input(
        "發票號碼", extracted.invoice_number if extracted else "", key=f"{key}-invoice_number"
    )
    invoice_date: date | None = st.date_input(
        "發票日期", extracted.invoice_date if extracted else None, key=f"{key}-invoice_date"
    )
    seller_tax_id = st.text_input(
        "賣方統編", extracted.seller_tax_id if extracted else "", key=f"{key}-seller_tax_id"
    )
    buyer_tax_id = st.text_input(
        "買方統編（沒有就留空）",
        (extracted.buyer_tax_id or "") if extracted else "",
        key=f"{key}-buyer_tax_id",
    )
    st.caption("品項（可新增、刪除列）")
    items = st.data_editor(
        {
            label: [getattr(item, field) for item in extracted.line_items] if extracted else []
            for field, label in _ITEM_COLUMNS.items()
        },
        num_rows="dynamic",
        column_config={
            "品名": st.column_config.TextColumn(),
            "數量": st.column_config.NumberColumn(),
            "單價": st.column_config.NumberColumn(),
            "小計": st.column_config.NumberColumn(),
        },
        key=f"{key}-line_items",
    )
    amounts = {
        field: st.text_input(
            label, str(getattr(extracted, field)) if extracted else "", key=f"{key}-{field}"
        )
        for field, label in [("subtotal", "銷售額"), ("tax", "稅額"), ("total", "總計")]
    }
    try:
        return Invoice.model_validate(
            {
                "invoice_number": invoice_number.strip(),
                "invoice_date": invoice_date,
                "seller_tax_id": seller_tax_id.strip(),
                "buyer_tax_id": buyer_tax_id.strip() or None,
                "line_items": [
                    {
                        "description": items["品名"][row],
                        "quantity": _decimal(items["數量"][row]),
                        "unit_price": _decimal(items["單價"][row]),
                        "amount": _decimal(items["小計"][row]),
                    }
                    for row in range(len(items["品名"]))
                ],
                **{field: value.strip() for field, value in amounts.items()},
            }
        )
    except ValidationError as error:
        st.error("欄位格式不符，修正後才能核准")
        for detail in error.errors():
            st.text(f"{'.'.join(str(part) for part in detail['loc'])}：{detail['msg']}")
        return None


def _show_violations(invoice: Invoice) -> None:
    st.subheader("規則檢核（依目前的欄位）")
    violations = check_invoice(invoice)
    if not violations:
        st.success("全部通過")
    for violation in violations:
        st.text(f"✗ {violation.message}")


def main() -> None:
    st.set_page_config(page_title="DocLens 審核", layout="wide")
    st.title("審核")

    # 決定後重跑頁面，單據從清單消失；決定的結果留到這次重跑再顯示。
    if (result := st.session_state.pop("review_result", None)) is not None:
        _show_result(result)

    pipeline = shared.pipeline(Settings())
    pending = {review.review_id: review for review in pipeline.pending_reviews()}
    if not pending:
        st.info("目前沒有待審核的單據。")
        return

    labels = {
        review_id: _label(index, review)
        for index, (review_id, review) in enumerate(pending.items(), start=1)
    }
    review_id = st.selectbox(
        f"待審核清單（共 {len(pending)} 張，先送審的在前）",
        list(pending),
        format_func=labels.__getitem__,
    )
    review = pending[review_id]

    image_column, edit_column = st.columns(2)
    if review.document.exists():
        image_column.image(str(review.document))
    else:
        image_column.warning(f"找不到原始單據：{review.document}")
    with edit_column:
        st.subheader("送審原因")
        # detail 可能含模型輸出的自由字串，用 st.text 照原樣顯示，不轉成 Markdown。
        for review_reason in review.reasons:
            st.text(f"{review_reason.code}：{review_reason.detail}")
        st.subheader("擷取出的欄位")
        invoice = _edit_invoice(review)
        if invoice is not None:
            _show_violations(invoice)

        st.subheader("審核決定")
        reviewer = st.text_input("審核人名稱", key="reviewer").strip()
        reason = st.text_area("理由（修正後仍有違規時，核准必填）", key=f"{review_id}-reason")
        approve_column, reject_column = st.columns(2)
        decision: Approve | Reject | None = None
        if approve_column.button("核准", type="primary", disabled=invoice is None):
            decision = Approve(reviewer=reviewer, invoice=invoice, reason=reason)
        if reject_column.button("退回"):
            decision = Reject(reviewer=reviewer, reason=reason)
        if decision is None:
            return
        if not reviewer:
            st.error("請先填寫審核人名稱")
            return
        try:
            st.session_state["review_result"] = pipeline.resolve_review(review_id, decision)
        except InvalidReviewDecisionError as error:
            st.error(str(error))
            return
        except ReviewNotFoundError:
            st.warning("這張單據已經審核過了")
        st.rerun()


if __name__ == "__main__":
    main()
