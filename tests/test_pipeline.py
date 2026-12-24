from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import httpx2
import openai
import pytest
from fakes import FakeModel, raw_output
from langgraph.checkpoint.memory import InMemorySaver
from PIL import Image

from doclens.extraction.extract import extract_invoice
from doclens.extraction.schema import ExtractionResult
from doclens.pipeline.decision import ReviewReasonCode
from doclens.pipeline.erp import InMemoryErp, TransientErpError
from doclens.pipeline.graph import (
    Booked,
    BookingFailed,
    NeedsReview,
    Pipeline,
    Rejected,
    checkpoint_serde,
)
from doclens.pipeline.review import (
    Approve,
    InMemoryReviewLog,
    InvalidReviewDecisionError,
    Reject,
    ReviewNotFoundError,
)
from doclens.retry import Backoff
from doclens.schemas.invoice import Invoice


def make_pipeline(
    fake: FakeModel,
    erp: InMemoryErp,
    sleeps: list[float] | None = None,
    review_log: InMemoryReviewLog | None = None,
) -> Pipeline:
    """`sleeps` 記錄退避重試要等待的秒數，測試不需要真的等待。"""
    client = fake.client()
    backoff = Backoff(sleep=(sleeps if sleeps is not None else []).append)

    def extractor(document: Path) -> ExtractionResult:
        return extract_invoice(
            document, client, model="gpt-4o-mini", max_retries=2, backoff=backoff
        )

    return Pipeline(
        extractor=extractor,
        erp=erp,
        backoff=backoff,
        checkpointer=InMemorySaver(serde=checkpoint_serde()),
        review_log=review_log if review_log is not None else InMemoryReviewLog(),
    )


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
    assert result.extraction is not None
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


def test_pdf_with_multiple_invoices_is_sent_to_review_without_booking(tmp_path: Path) -> None:
    pdf = tmp_path / "invoices.pdf"
    Image.new("RGB", (40, 20), "white").save(pdf)
    erp = InMemoryErp()

    result = make_pipeline(FakeModel([raw_output(multiple_invoices_detected=True)]), erp).submit(
        pdf
    )

    assert isinstance(result, NeedsReview)
    assert [r.code for r in result.reasons] == [ReviewReasonCode.UNREADABLE_FIELDS]
    assert result.document == pdf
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
    assert result.extraction is not None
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


def test_invoice_sent_to_review_is_listed_as_pending(document: Path) -> None:
    pipeline = make_pipeline(
        FakeModel([raw_output(), raw_output(total=9999), raw_output(unreadable_fields=["tax"])]),
        InMemoryErp(),
    )

    pipeline.submit(document)
    first = pipeline.submit(document)
    second = pipeline.submit(document)

    assert isinstance(first, NeedsReview)
    assert isinstance(second, NeedsReview)
    assert first.review_id != second.review_id
    # Instructor 會在擷取結果掛上原始回應，從 checkpoint 還原的沒有；比對欄位內容。
    assert [review.model_dump() for review in pipeline.pending_reviews()] == [
        first.model_dump(),
        second.model_dump(),
    ]


def test_pending_review_points_to_original_document(document: Path) -> None:
    pipeline = make_pipeline(FakeModel([raw_output(total=9999)]), InMemoryErp())

    pending = pipeline.submit(document)

    assert isinstance(pending, NeedsReview)
    assert pending.document == document
    assert [review.document for review in pipeline.pending_reviews()] == [document]


def test_approving_review_books_corrected_invoice(document: Path) -> None:
    fake = FakeModel([raw_output(unreadable_fields=["invoice_number"])])
    erp = InMemoryErp()
    pipeline = make_pipeline(fake, erp)
    pending = pipeline.submit(document)
    assert isinstance(pending, NeedsReview)
    assert pending.extraction is not None
    corrected = pending.extraction.invoice.to_invoice().model_copy(
        update={"invoice_number": "CD87654321"}
    )

    result = pipeline.resolve_review(
        pending.review_id, Approve(reviewer="王小明", invoice=corrected)
    )

    assert isinstance(result, Booked)
    assert erp.invoices == {result.erp_id: corrected}
    assert pipeline.pending_reviews() == []
    # 從暫停處接續，不會重新擷取。
    assert len(fake.requests) == 1


def test_rejecting_review_does_not_book(document: Path) -> None:
    erp = InMemoryErp()
    pipeline = make_pipeline(FakeModel([raw_output(instruction_text_detected=True)]), erp)
    pending = pipeline.submit(document)
    assert isinstance(pending, NeedsReview)

    result = pipeline.resolve_review(pending.review_id, Reject(reviewer="王小明"))

    assert result == Rejected(review_id=pending.review_id)
    assert erp.invoices == {}
    assert pipeline.pending_reviews() == []


def submit_for_review(pipeline: Pipeline, document: Path) -> NeedsReview:
    pending = pipeline.submit(document)
    assert isinstance(pending, NeedsReview)
    return pending


def extracted_invoice(pending: NeedsReview) -> Invoice:
    assert pending.extraction is not None
    return pending.extraction.invoice.to_invoice()


@pytest.mark.parametrize("reason", [None, "", "  "], ids=["none", "empty", "blank"])
def test_approving_invoice_still_violating_rules_without_reason_is_refused(
    document: Path, reason: str | None
) -> None:
    erp = InMemoryErp()
    pipeline = make_pipeline(FakeModel([raw_output(total=9999)]), erp)
    pending = submit_for_review(pipeline, document)

    with pytest.raises(InvalidReviewDecisionError, match="理由"):
        pipeline.resolve_review(
            pending.review_id,
            Approve(reviewer="王小明", invoice=extracted_invoice(pending), reason=reason),
        )

    assert erp.invoices == {}
    assert [review.review_id for review in pipeline.pending_reviews()] == [pending.review_id]


def test_approving_invoice_still_violating_rules_with_reason_is_booked(document: Path) -> None:
    erp = InMemoryErp()
    pipeline = make_pipeline(FakeModel([raw_output(total=9999)]), erp)
    pending = submit_for_review(pipeline, document)
    invoice = extracted_invoice(pending)

    result = pipeline.resolve_review(
        pending.review_id,
        Approve(reviewer="王小明", invoice=invoice, reason="廠商印錯，已電話確認"),
    )

    assert isinstance(result, Booked)
    assert erp.invoices == {result.erp_id: invoice}


def test_approval_is_recorded_with_violations_at_decision_time(document: Path) -> None:
    review_log = InMemoryReviewLog()
    pipeline = make_pipeline(FakeModel([raw_output(total=9999)]), InMemoryErp(), None, review_log)
    pending = submit_for_review(pipeline, document)
    # 審核人修正了稅額，但總計仍對不上。
    invoice = extracted_invoice(pending).model_copy(update={"tax": Decimal("200")})
    before = datetime.now(UTC)

    pipeline.resolve_review(
        pending.review_id,
        Approve(reviewer="王小明", invoice=invoice, reason="廠商印錯，已電話確認"),
    )

    record = review_log.get(pending.review_id)
    assert record is not None
    assert record.reviewer == "王小明"
    assert before <= record.decided_at <= datetime.now(UTC)
    assert record.decision == "approved"
    assert record.reason == "廠商印錯，已電話確認"
    assert [violation.message for violation in record.violations] == [
        "總計 9999.0 ≠ 銷售額 4200.0 + 稅額 200"
    ]


def test_rejection_is_recorded_with_extracted_violations(document: Path) -> None:
    review_log = InMemoryReviewLog()
    pipeline = make_pipeline(FakeModel([raw_output(total=9999)]), InMemoryErp(), None, review_log)
    pending = submit_for_review(pipeline, document)

    pipeline.resolve_review(pending.review_id, Reject(reviewer="陳小華", reason="不是本公司的發票"))

    record = review_log.get(pending.review_id)
    assert record is not None
    assert record.reviewer == "陳小華"
    assert record.decision == "rejected"
    assert record.reason == "不是本公司的發票"
    assert [violation.rule for violation in record.violations] == ["total"]


def test_review_records_list_every_decision_in_order(document: Path) -> None:
    pipeline = make_pipeline(
        FakeModel([raw_output(total=9999), raw_output(unreadable_fields=["tax"])]),
        InMemoryErp(),
    )
    approved = submit_for_review(pipeline, document)
    rejected = submit_for_review(pipeline, document)

    # 決定的順序跟送出的順序相反。
    pipeline.resolve_review(rejected.review_id, Reject(reviewer="陳小華"))
    pipeline.resolve_review(approved.review_id, Approve(reviewer="王小明", reason="已確認"))

    assert [
        (record.review_id, record.reviewer, record.decision) for record in pipeline.review_records()
    ] == [
        (rejected.review_id, "陳小華", "rejected"),
        (approved.review_id, "王小明", "approved"),
    ]


def test_recheck_reports_violations_of_corrected_invoice(document: Path) -> None:
    pipeline = make_pipeline(FakeModel([raw_output(total=9999)]), InMemoryErp())
    pending = submit_for_review(pipeline, document)
    invoice = extracted_invoice(pending)

    assert [violation.rule for violation in pipeline.recheck(invoice)] == ["total"]
    assert pipeline.recheck(invoice.model_copy(update={"total": Decimal("4410")})) == []


@pytest.mark.parametrize("reviewer", ["", "  "], ids=["empty", "blank"])
@pytest.mark.parametrize("decision_type", [Approve, Reject], ids=["approve", "reject"])
def test_decision_without_reviewer_is_refused(
    document: Path, reviewer: str, decision_type: type[Approve] | type[Reject]
) -> None:
    erp = InMemoryErp()
    pipeline = make_pipeline(FakeModel([raw_output(unreadable_fields=["tax"])]), erp)
    pending = submit_for_review(pipeline, document)

    with pytest.raises(InvalidReviewDecisionError, match="審核人"):
        pipeline.resolve_review(pending.review_id, decision_type(reviewer=reviewer))

    assert erp.invoices == {}
    assert pipeline.review_records() == []
    assert [review.review_id for review in pipeline.pending_reviews()] == [pending.review_id]


def test_approval_record_names_the_corrected_invoice(document: Path) -> None:
    pipeline = make_pipeline(
        FakeModel([raw_output(unreadable_fields=["invoice_number"])]), InMemoryErp()
    )
    pending = submit_for_review(pipeline, document)
    corrected = extracted_invoice(pending).model_copy(update={"invoice_number": "CD87654321"})

    pipeline.resolve_review(pending.review_id, Approve(reviewer="王小明", invoice=corrected))

    [record] = pipeline.review_records()
    assert (record.invoice_number, record.seller_tax_id) == ("CD87654321", "22099131")


def test_rejection_record_names_the_extracted_invoice(document: Path) -> None:
    pipeline = make_pipeline(FakeModel([raw_output(total=9999)]), InMemoryErp())
    pending = submit_for_review(pipeline, document)

    pipeline.resolve_review(pending.review_id, Reject(reviewer="陳小華"))

    [record] = pipeline.review_records()
    assert (record.invoice_number, record.seller_tax_id) == ("AB12345678", "22099131")


def test_rejection_record_of_failed_extraction_names_no_invoice(document: Path) -> None:
    pipeline = make_pipeline(failed_extraction(), InMemoryErp())
    pending = submit_for_review(pipeline, document)

    pipeline.resolve_review(pending.review_id, Reject(reviewer="陳小華"))

    [record] = pipeline.review_records()
    assert (record.invoice_number, record.seller_tax_id) == (None, None)


def test_approving_without_corrections_books_extracted_invoice(document: Path) -> None:
    erp = InMemoryErp()
    pipeline = make_pipeline(FakeModel([raw_output(unreadable_fields=["tax"])]), erp)
    pending = submit_for_review(pipeline, document)

    result = pipeline.resolve_review(pending.review_id, Approve(reviewer="王小明"))

    assert isinstance(result, Booked)
    assert erp.invoices == {result.erp_id: extracted_invoice(pending)}


def failed_extraction() -> FakeModel:
    # 擷取 3 次（重試 2 次）都輸出民國年日期，格式驗證失敗。
    return FakeModel([raw_output(invoice_date="0115-11-01")] * 3)


def test_approving_failed_extraction_requires_an_invoice(document: Path) -> None:
    erp = InMemoryErp()
    pipeline = make_pipeline(failed_extraction(), erp)
    pending = submit_for_review(pipeline, document)

    with pytest.raises(InvalidReviewDecisionError, match="發票"):
        pipeline.resolve_review(pending.review_id, Approve(reviewer="王小明"))

    assert erp.invoices == {}
    assert [review.review_id for review in pipeline.pending_reviews()] == [pending.review_id]


def test_approving_failed_extraction_books_invoice_entered_by_reviewer(document: Path) -> None:
    clean_invoice = ExtractionResult.model_validate_json(raw_output()).invoice.to_invoice()
    erp = InMemoryErp()
    pipeline = make_pipeline(failed_extraction(), erp)
    pending = submit_for_review(pipeline, document)

    result = pipeline.resolve_review(
        pending.review_id, Approve(reviewer="王小明", invoice=clean_invoice)
    )

    assert isinstance(result, Booked)
    assert result.extraction is None
    assert erp.invoices == {result.erp_id: clean_invoice}


def test_resolving_review_twice_is_refused_without_booking_again(document: Path) -> None:
    erp = InMemoryErp()
    pipeline = make_pipeline(FakeModel([raw_output(unreadable_fields=["tax"])]), erp)
    pending = submit_for_review(pipeline, document)
    pipeline.resolve_review(pending.review_id, Approve(reviewer="王小明"))

    with pytest.raises(ReviewNotFoundError):
        pipeline.resolve_review(pending.review_id, Approve(reviewer="陳小華"))

    assert len(erp.invoices) == 1


@pytest.mark.parametrize(
    "decision", [Approve(reviewer="王小明"), Reject(reviewer="王小明")], ids=["approve", "reject"]
)
def test_resolving_unknown_review_is_refused(document: Path, decision: Approve | Reject) -> None:
    pipeline = make_pipeline(FakeModel([]), InMemoryErp())

    with pytest.raises(ReviewNotFoundError):
        pipeline.resolve_review("no-such-review", decision)


def test_approved_invoice_returns_to_pending_when_erp_retries_are_exhausted(
    document: Path,
) -> None:
    # 前 4 次寫入（第一次加 3 次重試）都失敗，之後恢復正常。
    erp = FlakyErp([TransientErpError("503")] * 4)
    review_log = InMemoryReviewLog()
    pipeline = make_pipeline(
        FakeModel([raw_output(unreadable_fields=["tax"])]), erp, None, review_log
    )
    pending = submit_for_review(pipeline, document)

    failed = pipeline.resolve_review(pending.review_id, Approve(reviewer="王小明"))

    assert isinstance(failed, BookingFailed)
    assert "503" in failed.error
    assert erp.invoices == {}
    assert review_log.get(pending.review_id) is None
    assert [review.review_id for review in pipeline.pending_reviews()] == [pending.review_id]

    booked = pipeline.resolve_review(pending.review_id, Approve(reviewer="王小明"))

    assert isinstance(booked, Booked)
    assert erp.invoices == {booked.erp_id: extracted_invoice(pending)}
    record = review_log.get(pending.review_id)
    assert record is not None
    assert record.decision == "approved"
    assert pipeline.pending_reviews() == []


def test_blank_reason_is_recorded_as_no_reason(document: Path) -> None:
    review_log = InMemoryReviewLog()
    pipeline = make_pipeline(FakeModel([raw_output(total=9999)]), InMemoryErp(), None, review_log)
    pending = submit_for_review(pipeline, document)

    pipeline.resolve_review(pending.review_id, Reject(reviewer="陳小華", reason="  "))

    record = review_log.get(pending.review_id)
    assert record is not None
    assert record.reason is None


def test_approving_again_after_failed_booking_does_not_reuse_earlier_correction(
    document: Path,
) -> None:
    erp = FlakyErp([TransientErpError("503")] * 4)
    pipeline = make_pipeline(FakeModel([raw_output(unreadable_fields=["tax"])]), erp)
    pending = submit_for_review(pipeline, document)
    corrected = extracted_invoice(pending).model_copy(update={"invoice_number": "CD87654321"})
    failed = pipeline.resolve_review(
        pending.review_id, Approve(reviewer="王小明", invoice=corrected)
    )
    assert isinstance(failed, BookingFailed)

    # 沒附發票就是沿用待審清單上的擷取結果，不是上一次核准時的修正。
    booked = pipeline.resolve_review(pending.review_id, Approve(reviewer="陳小華"))

    assert isinstance(booked, Booked)
    assert erp.invoices == {booked.erp_id: extracted_invoice(pending)}


def test_invoice_back_to_pending_after_failed_booking_keeps_its_place(document: Path) -> None:
    erp = FlakyErp([TransientErpError("503")] * 4)
    pipeline = make_pipeline(
        FakeModel([raw_output(unreadable_fields=["tax"]), raw_output(total=9999)]), erp
    )
    first = submit_for_review(pipeline, document)
    second = submit_for_review(pipeline, document)

    pipeline.resolve_review(first.review_id, Approve(reviewer="王小明"))

    assert [review.review_id for review in pipeline.pending_reviews()] == [
        first.review_id,
        second.review_id,
    ]


def test_approved_invoice_returns_to_pending_on_non_transient_erp_error(document: Path) -> None:
    erp = FlakyErp([ValueError("ERP 拒絕這張發票")])
    review_log = InMemoryReviewLog()
    pipeline = make_pipeline(
        FakeModel([raw_output(unreadable_fields=["tax"])]), erp, None, review_log
    )
    pending = submit_for_review(pipeline, document)

    failed = pipeline.resolve_review(pending.review_id, Approve(reviewer="王小明"))

    assert isinstance(failed, BookingFailed)
    assert "ERP 拒絕" in failed.error
    assert erp.attempts == 1
    assert review_log.get(pending.review_id) is None
    assert [review.review_id for review in pipeline.pending_reviews()] == [pending.review_id]

    booked = pipeline.resolve_review(pending.review_id, Approve(reviewer="王小明"))

    assert isinstance(booked, Booked)
    assert erp.invoices == {booked.erp_id: extracted_invoice(pending)}
