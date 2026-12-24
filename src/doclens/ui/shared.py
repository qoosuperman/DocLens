"""各頁共用的流程與原始單據顯示。

Streamlit 每次互動都會重跑整支 script；用 st.cache_resource 快取起來，整個 server 的每一頁
共用同一條流程、ERP 與審核紀錄。目前只有 in-memory 版，重啟 server 後入帳結果、待審核單據
與審核紀錄就不見了。
"""

from functools import partial
from pathlib import Path

import openai
import streamlit as st
from langgraph.checkpoint.memory import InMemorySaver
from streamlit.delta_generator import DeltaGenerator
from streamlit.runtime.uploaded_file_manager import UploadedFile

from doclens.config import Settings
from doclens.extraction.extract import extract_invoice
from doclens.pipeline.erp import InMemoryErp
from doclens.pipeline.graph import Pipeline, checkpoint_serde
from doclens.pipeline.review import InMemoryReviewLog
from doclens.retry import Backoff


def pipeline(settings: Settings) -> Pipeline:
    return _cached_pipeline(
        settings.openai_api_key,
        settings.openai_model,
        settings.extraction_max_retries,
        settings.backoff_max_retries,
        settings.backoff_base_delay,
    )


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
    return Pipeline(
        extractor=extractor,
        erp=InMemoryErp(),
        backoff=backoff,
        checkpointer=InMemorySaver(serde=checkpoint_serde()),
        review_log=InMemoryReviewLog(),
    )


def show_document(
    container: DeltaGenerator, document: Path | UploadedFile, caption: str | None = None
) -> None:
    """顯示原始單據：PDF 用可捲動的 PDF 檢視器顯示所有頁面，圖片直接顯示。"""
    if Path(document.name).suffix.lower() == ".pdf":
        if caption:
            container.caption(caption)
        container.pdf(document, height=800)
    else:
        container.image(str(document) if isinstance(document, Path) else document, caption=caption)
