from decimal import Decimal
from pathlib import Path

import httpx2
import openai
import pytest
from fakes import FakeModel, raw_output

from doclens.extraction.extract import extract_invoice
from doclens.extraction.schema import ExtractionResult
from doclens.pipeline.decision import ReviewReasonCode
from doclens.pipeline.erp import InMemoryErp, TransientErpError
from doclens.pipeline.graph import Booked, BookingFailed, NeedsReview, Pipeline
from doclens.retry import Backoff
from doclens.schemas.invoice import Invoice


def make_pipeline(fake: FakeModel, erp: InMemoryErp, sleeps: list[float] | None = None) -> Pipeline:
    """`sleeps` 記錄退避重試要等待的秒數，測試不需要真的等待。"""
    client = fake.client()
    backoff = Backoff(sleep=(sleeps if sleeps is not None else []).append)

    def extractor(document: Path) -> ExtractionResult:
        return extract_invoice(
            document, client, model="gpt-4o-mini", max_retries=2, backoff=backoff
        )

    return Pipeline(extractor=extractor, erp=erp, backoff=backoff)


@pytest.fixture
def document(tmp_path: Path) -> Path:
    path = tmp_path / "invoice.png"
    path.write_bytes(b"\x89PNG\r\n\x1a\n")
    return path


def test_clean_invoice_is_booked_to_erp(document: Path) -> None:
    erp = InMemoryErp()

    result = make_pipeline(FakeModel([raw_output()]), erp).submit(document)

    assert isinstance(result, Booked)
    booked = erp.invoices[result.erp_id]
    assert booked.invoice_number == "AB12345678"
    assert booked.total == Decimal("4410")


def test_booked_result_includes_extracted_fields(document: Path) -> None:
    result = make_pipeline(FakeModel([raw_output()]), InMemoryErp()).submit(document)

    assert isinstance(result, Booked)
    assert result.extraction.invoice.invoice_number == "AB12345678"
    assert result.extraction.invoice.total == 4410


@pytest.mark.parametrize(
    ("output", "reason"),
    [
        (raw_output(total=9999), ReviewReasonCode.RULE_VIOLATION),
        (
            raw_output(unreadable_fields=["seller_tax_id"]),
            ReviewReasonCode.UNREADABLE_FIELDS,
        ),
        (
            raw_output(instruction_text_detected=True),
            ReviewReasonCode.PROMPT_INJECTION,
        ),
    ],
    ids=["rule-violation", "unreadable-fields", "instruction-text"],
)
def test_each_review_reason_sends_invoice_to_review_without_booking(
    document: Path, output: str, reason: ReviewReasonCode
) -> None:
    erp = InMemoryErp()

    result = make_pipeline(FakeModel([output]), erp).submit(document)

    assert isinstance(result, NeedsReview)
    assert [r.code for r in result.reasons] == [reason]
    assert result.extraction is not None
    assert erp.invoices == {}


def test_failed_extraction_is_sent_to_review_without_booking(document: Path) -> None:
    # 擷取 3 次（重試 2 次）都輸出民國年日期，格式驗證失敗。
    fake = FakeModel([raw_output(invoice_date="0115-11-01")] * 3)
    erp = InMemoryErp()

    result = make_pipeline(fake, erp).submit(document)

    assert isinstance(result, NeedsReview)
    assert [r.code for r in result.reasons] == [ReviewReasonCode.EXTRACTION_FAILED]
    assert result.extraction is None
    assert erp.invoices == {}
    assert len(fake.requests) == 3


each_transient_openai_error = pytest.mark.parametrize(
    "error",
    [
        429,
        500,
        503,
        408,
        httpx2.ReadTimeout("fake timeout"),
        httpx2.ConnectError("fake connection reset"),
    ],
    ids=["rate-limit", "server-error", "unavailable", "request-timeout", "timeout", "connection"],
)


@each_transient_openai_error
def test_transient_openai_errors_are_retried_with_backoff_then_booked(
    document: Path, error: int | Exception
) -> None:
    fake = FakeModel([error, error, error, raw_output()])
    erp = InMemoryErp()
    sleeps: list[float] = []

    result = make_pipeline(fake, erp, sleeps).submit(document)

    assert isinstance(result, Booked)
    assert result.erp_id in erp.invoices
    assert len(fake.requests) == 4
    # 約 1、2、4 秒，加上隨機抖動。
    assert len(sleeps) == 3
    assert 0.5 <= sleeps[0] <= 1.5
    assert 1.5 <= sleeps[1] <= 2.5
    assert 3 <= sleeps[2] <= 5


@each_transient_openai_error
def test_exhausted_openai_retries_send_invoice_to_review_without_booking(
    document: Path, error: int | Exception
) -> None:
    fake = FakeModel([error] * 4)
    erp = InMemoryErp()

    result = make_pipeline(fake, erp).submit(document)

    assert isinstance(result, NeedsReview)
    assert [r.code for r in result.reasons] == [ReviewReasonCode.EXTRACTION_FAILED]
    assert result.extraction is None
    assert erp.invoices == {}
    assert len(fake.requests) == 4


@pytest.mark.parametrize(
    ("status_code", "error"),
    [(400, openai.BadRequestError), (401, openai.AuthenticationError)],
)
def test_non_transient_openai_error_is_raised_without_retry_or_booking(
    document: Path, status_code: int, error: type[openai.APIError]
) -> None:
    fake = FakeModel([status_code, raw_output()])
    erp = InMemoryErp()
    sleeps: list[float] = []

    with pytest.raises(error):
        make_pipeline(fake, erp, sleeps).submit(document)

    assert len(fake.requests) == 1
    assert sleeps == []
    assert erp.invoices == {}


def test_transient_retries_are_counted_separately_from_format_retries(document: Path) -> None:
    # 第一次呼叫用掉 3 次退避重試後輸出格式錯誤，之後仍有 2 次格式驗證的重問。
    invalid = raw_output(invoice_date="0115-11-01")
    fake = FakeModel([429, 429, 429, invalid, invalid, raw_output()])
    erp = InMemoryErp()
    sleeps: list[float] = []

    result = make_pipeline(fake, erp, sleeps).submit(document)

    assert isinstance(result, Booked)
    assert len(fake.requests) == 6
    # 只有 429 會退避等待；格式驗證的重問不等待。
    assert len(sleeps) == 3


class FlakyErp(InMemoryErp):
    """前幾次寫入依序丟出指定的錯誤，之後正常入帳。"""

    def __init__(self, errors: list[Exception]) -> None:
        super().__init__()
        self._errors = list(errors)
        self.attempts = 0

    def book_invoice(self, invoice: Invoice) -> str:
        self.attempts += 1
        if self._errors:
            raise self._errors.pop(0)
        return super().book_invoice(invoice)


def test_transient_erp_error_is_retried_with_backoff_then_booked(document: Path) -> None:
    erp = FlakyErp([TransientErpError("503"), TransientErpError("逾時")])
    sleeps: list[float] = []

    result = make_pipeline(FakeModel([raw_output()]), erp, sleeps).submit(document)

    assert isinstance(result, Booked)
    assert result.erp_id in erp.invoices
    assert erp.attempts == 3
    assert len(sleeps) == 2


def test_exhausted_erp_retries_return_booking_failed_not_booked(document: Path) -> None:
    erp = FlakyErp([TransientErpError("503")] * 4)

    result = make_pipeline(FakeModel([raw_output()]), erp).submit(document)

    assert isinstance(result, BookingFailed)
    assert "503" in result.error
    assert result.extraction.invoice.invoice_number == "AB12345678"
    assert erp.invoices == {}
    assert erp.attempts == 4


def test_non_transient_erp_error_is_raised_without_retry(document: Path) -> None:
    erp = FlakyErp([ValueError("ERP 拒絕這張發票")])
    sleeps: list[float] = []

    with pytest.raises(ValueError, match="ERP 拒絕"):
        make_pipeline(FakeModel([raw_output()]), erp, sleeps).submit(document)

    assert erp.attempts == 1
    assert sleeps == []
