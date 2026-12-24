"""審核頁：對照原圖修正欄位，核准或退回待審核的單據。

只呼叫流程對外的操作，不包含業務邏輯：修正後的規則檢核用 `recheck`；沒填審核人、仍有違規
卻沒附理由的核准，由 `resolve_review` 擋下，這裡只顯示它的訊息。
"""

from datetime import date
from decimal import Decimal
from typing import Any, assert_never

import streamlit as st
from pydantic import ValidationError

from doclens.config import Settings
from doclens.pipeline.graph import Booked, BookingFailed, NeedsReview, Pipeline, Rejected
from doclens.pipeline.review import (
    Approve,
    InvalidReviewDecisionError,
    Reject,
    ReviewNotFoundError,
)
from doclens.schemas.invoice import Invoice
from doclens.ui import shared

# 決定的結果暫存在 session_state 的 key，重跑頁面後顯示。
_RESULT_KEY = "review_result"
# 待審核清單選單的 key。有 key 時選單的身分固定，別的分頁新增或審掉單據、清單改變時，
# 原本選的那張還在清單裡就維持選取，改到一半的欄位不會不見。
_SELECTED_KEY = "selected_review"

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
    elif isinstance(result, Rejected):
        st.info("已退回，沒有寫入 ERP")
    else:
        assert_never(result)


def _decimal(value: Any) -> Decimal | None:
    # 先轉 str，避免 Decimal(float) 帶進二進位誤差。
    return None if value is None else Decimal(str(value))


def _edit_invoice(review: NeedsReview) -> Invoice | None:
    """顯示可編輯的欄位，回傳修正後的發票；格式不符時顯示錯誤並回傳 None。"""
    extracted = review.extraction.invoice if review.extraction else None
    # key 帶審核 ID，換一張單據時欄位會重新帶入那張的擷取結果。
    widget_prefix = review.review_id
    invoice_number = st.text_input(
        "發票號碼",
        extracted.invoice_number if extracted else "",
        key=f"{widget_prefix}-invoice_number",
    )
    invoice_date: date | None = st.date_input(
        "發票日期",
        extracted.invoice_date if extracted else None,
        key=f"{widget_prefix}-invoice_date",
    )
    seller_tax_id = st.text_input(
        "賣方統編",
        extracted.seller_tax_id if extracted else "",
        key=f"{widget_prefix}-seller_tax_id",
    )
    buyer_tax_id = st.text_input(
        "買方統編（沒有就留空）",
        (extracted.buyer_tax_id or "") if extracted else "",
        key=f"{widget_prefix}-buyer_tax_id",
    )
    st.caption("品項（可新增、刪除列）")
    # 擷取失敗時先給一列空白：欄位全空時型別會被推斷成數字，品名欄就不能輸入文字。
    rows: list[dict[str, Any]] = (
        [item.model_dump() for item in extracted.line_items]
        if extracted
        else [{"description": "", "quantity": None, "unit_price": None, "amount": None}]
    )
    items = st.data_editor(
        {label: [row[field] for row in rows] for field, label in _ITEM_COLUMNS.items()},
        num_rows="dynamic",
        column_config={
            label: st.column_config.TextColumn()
            if field == "description"
            else st.column_config.NumberColumn()
            for field, label in _ITEM_COLUMNS.items()
        },
        key=f"{widget_prefix}-line_items",
    )
    amounts = {
        field: st.text_input(
            label,
            str(getattr(extracted, field)) if extracted else "",
            key=f"{widget_prefix}-{field}",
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
                        field: items[label][row]
                        if field == "description"
                        else _decimal(items[label][row])
                        for field, label in _ITEM_COLUMNS.items()
                    }
                    for row in range(len(items[_ITEM_COLUMNS["description"]]))
                ],
                **{field: value.strip() for field, value in amounts.items()},
            }
        )
    except ValidationError as error:
        st.error("欄位格式不符，修正後才能核准")
        for detail in error.errors():
            st.text(f"{'.'.join(str(part) for part in detail['loc'])}：{detail['msg']}")
        return None


def _show_violations(pipeline: Pipeline, invoice: Invoice) -> None:
    st.subheader("規則檢核（依目前的欄位）")
    violations = pipeline.recheck(invoice)
    if not violations:
        st.success("全部通過")
    for violation in violations:
        st.text(f"✗ {violation.message}")


def main() -> None:
    st.set_page_config(page_title="DocLens 審核", layout="wide")
    st.title("審核")

    # 決定後重跑頁面，單據從清單消失；決定的結果留到這次重跑再顯示。
    if (result := st.session_state.pop(_RESULT_KEY, None)) is not None:
        _show_result(result)

    pipeline = shared.pipeline(Settings())
    pending = {review.review_id: review for review in pipeline.pending_reviews()}
    # 原本選的那張已經不在清單（例如在別的分頁審核過了）：選單會改選第一張，
    # 這次的點擊或修改不會套用，要讓審核人知道。剛在這個分頁做完決定的那張不算。
    selected = st.session_state.get(_SELECTED_KEY)
    if result is None and selected is not None and selected not in pending:
        st.warning("剛才選的單據已經不在待審核清單（可能已在別的分頁審核），剛才的操作沒有套用。")
    if not pending:
        st.info("目前沒有待審核的單據。")
        return

    labels = {
        review_id: _label(index, review)
        for index, (review_id, review) in enumerate(pending.items(), start=1)
    }
    # format_func 對已不在清單的審核 ID 不能丟例外：Streamlit 會改用上次的標籤比對，
    # 標籤相同的另一張（例如同一位置的另一張擷取失敗單據）就會被選中。回傳 ID 本身就對不上，
    # 選單重設到第一張。
    review_id = st.selectbox(
        "待審核清單",
        list(pending),
        format_func=lambda review_id: labels.get(review_id, review_id),
        key=_SELECTED_KEY,
    )
    st.caption(f"共 {len(pending)} 張，先送審的在前")
    review = pending[review_id]

    image_column, edit_column = st.columns(2)
    if review.document.exists():
        shared.show_document(image_column, review.document)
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
            _show_violations(pipeline, invoice)

        st.subheader("審核決定")
        reviewer = st.text_input("審核人名稱", key="reviewer")
        reason = st.text_area("理由（修正後仍有違規時，核准必填）", key=f"{review_id}-reason")
        approve_column, reject_column = st.columns(2)
        decision: Approve | Reject | None = None
        # 按鈕的 key 帶審核 ID：別的分頁先審掉這張時，重跑後清單會改選另一張，
        # 沒有 key 的話這次點擊會套用到那一張審核人沒看過的單據上。
        if approve_column.button(
            "核准", type="primary", disabled=invoice is None, key=f"{review_id}-approve"
        ):
            decision = Approve(reviewer=reviewer, invoice=invoice, reason=reason)
        if reject_column.button("退回", key=f"{review_id}-reject"):
            decision = Reject(reviewer=reviewer, reason=reason)
        if decision is None:
            return
        try:
            st.session_state[_RESULT_KEY] = pipeline.resolve_review(review_id, decision)
        except InvalidReviewDecisionError as error:
            st.error(str(error))
            return
        except ReviewNotFoundError:
            # 不重跑頁面，否則提示會被清掉；下一次操作時清單就會更新。
            st.warning("這張單據已經審核過了")
            return
        st.rerun()


if __name__ == "__main__":
    main()
