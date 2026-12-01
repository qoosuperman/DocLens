from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from fakes import FakeModel, raw_output

from doclens.extraction.extract import extract_invoice
from doclens.extraction.schema import ExtractionResult
from doclens.pipeline.decision import ReviewReasonCode
from doclens.pipeline.erp import InMemoryErp
from doclens.pipeline.graph import NeedsReview, Pipeline, Posted


def clean_output(**invoice_overrides: Any) -> str:
    return raw_output(unreadable_fields=[], instruction_text_detected=False, **invoice_overrides)


def make_pipeline(fake: FakeModel, erp: InMemoryErp) -> Pipeline:
    client = fake.client()

    def extractor(document: Path) -> ExtractionResult:
        return extract_invoice(document, client, model="gpt-4o-mini", max_retries=2)

    return Pipeline(extractor=extractor, erp=erp)


@pytest.fixture
def document(tmp_path: Path) -> Path:
    path = tmp_path / "invoice.png"
    path.write_bytes(b"\x89PNG\r\n\x1a\n")
    return path


def test_clean_invoice_is_posted_to_erp(document: Path) -> None:
    erp = InMemoryErp()

    result = make_pipeline(FakeModel([clean_output()]), erp).submit(document)

    assert isinstance(result, Posted)
    posted = erp.invoices[result.erp_id]
    assert posted.invoice_number == "AB12345678"
    assert posted.total == Decimal("4410")


@pytest.mark.parametrize(
    ("output", "reason"),
    [
        (clean_output(total=9999), ReviewReasonCode.RULE_VIOLATION),
        (
            raw_output(unreadable_fields=["seller_tax_id"], instruction_text_detected=False),
            ReviewReasonCode.UNREADABLE_FIELDS,
        ),
        (
            raw_output(unreadable_fields=[], instruction_text_detected=True),
            ReviewReasonCode.PROMPT_INJECTION,
        ),
    ],
    ids=["rule-violation", "unreadable-fields", "instruction-text"],
)
def test_each_review_reason_sends_invoice_to_review_without_posting(
    document: Path, output: str, reason: ReviewReasonCode
) -> None:
    erp = InMemoryErp()

    result = make_pipeline(FakeModel([output]), erp).submit(document)

    assert isinstance(result, NeedsReview)
    assert [r.code for r in result.reasons] == [reason]
    assert result.extraction is not None
    assert erp.invoices == {}


def test_failed_extraction_is_sent_to_review_without_posting(document: Path) -> None:
    # 擷取 3 次（重試 2 次）都輸出民國年日期，格式驗證失敗。
    fake = FakeModel([clean_output(invoice_date="0115-11-01")] * 3)
    erp = InMemoryErp()

    result = make_pipeline(fake, erp).submit(document)

    assert isinstance(result, NeedsReview)
    assert [r.code for r in result.reasons] == [ReviewReasonCode.EXTRACTION_FAILED]
    assert result.extraction is None
    assert erp.invoices == {}
    assert len(fake.requests) == 3
