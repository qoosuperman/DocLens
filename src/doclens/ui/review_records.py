"""審核紀錄查詢頁：每張經過人工審核的單據，誰在什麼時候做了什麼決定、為什麼。"""

import streamlit as st

from doclens.config import Settings
from doclens.ui import shared


def main() -> None:
    st.set_page_config(page_title="DocLens 審核紀錄", layout="wide")
    st.title("審核紀錄")

    records = shared.pipeline(Settings()).review_records()
    if not records:
        st.info("還沒有審核紀錄。")
        return
    st.dataframe(
        [
            {
                "時間": record.decided_at.astimezone().strftime("%Y-%m-%d %H:%M:%S"),
                "發票號碼": record.invoice_number or "（擷取失敗）",
                "賣方統編": record.seller_tax_id or "",
                "審核人": record.reviewer,
                "決定": "核准" if record.decision == "approved" else "退回",
                "理由": record.reason or "",
                "當時的違規": "；".join(violation.message for violation in record.violations)
                or "（無）",
                "審核 ID": record.review_id,
            }
            # 新的在前。
            for record in reversed(records)
        ],
        hide_index=True,
    )


if __name__ == "__main__":
    main()
