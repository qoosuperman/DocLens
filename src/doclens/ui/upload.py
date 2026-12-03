"""上傳頁：上傳一張發票，顯示原圖與處理結果。

啟動：`streamlit run src/doclens/ui/upload.py`。只呼叫流程對外的操作，不包含業務邏輯。
"""

import tempfile
from functools import partial
from pathlib import Path

import openai
import streamlit as st
from langgraph.checkpoint.memory import InMemorySaver

from doclens.config import Settings
from doclens.extraction.extract import extract_invoice
from doclens.extraction.schema import ExtractionResult
from doclens.pipeline.erp import InMemoryErp
from doclens.pipeline.graph import Booked, BookingFailed, NeedsReview, Pipeline, checkpoint_serde
from doclens.pipeline.review import InMemoryReviewLog
from doclens.retry import Backoff


# Streamlit 每次互動都會重跑整支 script；快取起來，整個 server 共用同一條流程與 ERP。
# 參數用基本型別，st.cache_resource 用它們當快取鍵。
@st.cache_resource
def _cached_pipeline(
    api_key: str, model: str, max_retries: int, backoff_max_retries: int, backoff_base_delay: float
) -> Pipeline:
    backoff = Backoff(max_retries=backoff_max_retries, base_delay=backoff_base_delay)
    extractor = partial(
        extract_invoice,
        client=openai.OpenAI(api_key=api_key),
        model=model,
        max_retries=max_retries,
        backoff=backoff,
    )
    # 目前只有 in-memory 版，重啟 server 後入帳結果、待審核單據與審核紀錄就不見了。
    return Pipeline(
        extractor=extractor,
        erp=InMemoryErp(),
        backoff=backoff,
        checkpointer=InMemorySaver(serde=checkpoint_serde()),
        review_log=InMemoryReviewLog(),
    )


def _submit(pipeline: Pipeline, name: str, content: bytes) -> Booked | NeedsReview | BookingFailed:
    # `submit` 吃檔案路徑，並依副檔名判斷圖片格式，所以先寫成同副檔名的暫存檔。
    with tempfile.TemporaryDirectory() as directory:
        document = Path(directory) / f"invoice{Path(name).suffix}"
        document.write_bytes(content)
        return pipeline.submit(document)


def _show_extraction(extraction: ExtractionResult | None) -> None:
    st.subheader("擷取出的欄位")
    if extraction is None:
        st.info("擷取重試到上限仍失敗，沒有可顯示的欄位。")
        return
    invoice = extraction.invoice
    st.table(
        [
            {"欄位": label, "值": str(value)}
            for label, value in [
                ("發票號碼", invoice.invoice_number),
                ("發票日期", invoice.invoice_date),
                ("賣方統編", invoice.seller_tax_id),
                ("買方統編", invoice.buyer_tax_id or "（無）"),
                ("銷售額", invoice.subtotal),
                ("稅額", invoice.tax),
                ("總計", invoice.total),
            ]
        ]
    )
    st.dataframe(
        [
            {
                "品名": item.description,
                "數量": item.quantity,
                "單價": item.unit_price,
                "小計": item.amount,
            }
            for item in invoice.line_items
        ],
        hide_index=True,
    )


def main() -> None:
    st.set_page_config(page_title="DocLens 上傳發票", layout="wide")
    st.title("上傳發票")

    settings = Settings()
    if not settings.openai_api_key:
        st.error("沒有設定 OPENAI_API_KEY，請寫進 .env 後重新啟動。")
        st.stop()

    uploaded = st.file_uploader("發票圖片（PNG/JPG）", type=["png", "jpg", "jpeg"])
    if uploaded is None:
        return

    # 同一個上傳檔只送出一次，避免重跑時重複呼叫 OpenAI 與重複入帳。
    results: dict[str, Booked | NeedsReview | BookingFailed] = st.session_state.setdefault(
        "results", {}
    )
    if uploaded.file_id not in results:
        pipeline = _cached_pipeline(
            settings.openai_api_key,
            settings.openai_model,
            settings.extraction_max_retries,
            settings.backoff_max_retries,
            settings.backoff_base_delay,
        )
        try:
            with st.spinner("處理中…"):
                results[uploaded.file_id] = _submit(pipeline, uploaded.name, uploaded.getvalue())
        except openai.APIError as error:
            st.error(f"呼叫 OpenAI 失敗：{error}")
            return
    result = results[uploaded.file_id]

    image_column, result_column = st.columns(2)
    image_column.image(uploaded, caption=uploaded.name)
    with result_column:
        if isinstance(result, Booked):
            st.success(f"已入帳，ERP 單號 {result.erp_id}")
        elif isinstance(result, BookingFailed):
            st.error("寫入 ERP 失敗，發票沒有入帳")
            st.text(result.error)
        else:
            st.warning("需要審核")
            # detail 可能含模型輸出的自由字串（例如 unreadable_fields），用 st.text 照原樣顯示，
            # 不讓單據誘導模型填入的 Markdown 變成連結或外部圖片。
            for reason in result.reasons:
                st.text(f"{reason.code}：{reason.detail}")
        _show_extraction(result.extraction)


if __name__ == "__main__":
    main()
