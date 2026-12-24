"""對一張發票跑完處理流程：`python -m doclens.pipeline invoice.png`（或 PDF）。"""

import argparse
from functools import partial
from pathlib import Path

import openai
from langgraph.checkpoint.memory import InMemorySaver

from doclens.config import Settings
from doclens.extraction.extract import extract_invoice
from doclens.pipeline.erp import InMemoryErp
from doclens.pipeline.graph import Pipeline, checkpoint_serde
from doclens.pipeline.review import InMemoryReviewLog


def main() -> None:
    parser = argparse.ArgumentParser(
        description="對一張發票（PNG/JPG/PDF）跑完擷取、規則檢核、送審判斷與入帳，印出結果"
    )
    parser.add_argument("image", type=Path, help="發票檔案路徑")
    args = parser.parse_args()

    settings = Settings()
    if not settings.openai_api_key:
        parser.error("沒有設定 OPENAI_API_KEY，請寫進 .env")
    if not args.image.is_file():
        parser.error(f"找不到檔案 {args.image}")

    client = openai.OpenAI(api_key=settings.openai_api_key)
    backoff = settings.backoff()
    extractor = partial(
        extract_invoice,
        client=client,
        model=settings.openai_model,
        max_retries=settings.extraction_max_retries,
        backoff=backoff,
    )
    # 目前只有 in-memory 版，入帳結果與待審核單據都不會保存。
    pipeline = Pipeline(
        extractor=extractor,
        erp=InMemoryErp(),
        backoff=backoff,
        checkpointer=InMemorySaver(serde=checkpoint_serde()),
        review_log=InMemoryReviewLog(),
    )
    try:
        result = pipeline.submit(args.image)
    except ValueError as error:
        parser.error(str(error))

    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
