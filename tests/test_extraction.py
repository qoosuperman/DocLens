import json
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

import openai
import pytest
from fakes import FakeModel, raw_output

from doclens.extraction.extract import ExtractionError, extract_invoice
from doclens.retry import Backoff
from doclens.schemas.invoice import Invoice, LineItem

# 退避重試不真的等待。
NO_WAIT = Backoff(sleep=lambda _: None)


@pytest.fixture
def image(tmp_path: Path) -> Path:
    path = tmp_path / "invoice.png"
    path.write_bytes(b"\x89PNG\r\n\x1a\n")
    return path


def test_extraction_converts_to_invoice(image: Path) -> None:
    fake = FakeModel(
        [raw_output(unreadable_fields=["line_items[1].amount"], instruction_text_detected=True)]
    )

    result = extract_invoice(
        image, fake.client(), model="gpt-4o-mini", max_retries=2, backoff=NO_WAIT
    )

    assert result.unreadable_fields == ["line_items[1].amount"]
    assert result.instruction_text_detected is True
    assert result.invoice.to_invoice() == Invoice(
        invoice_number="AB12345678",
        invoice_date=date(2026, 11, 1),
        seller_tax_id="22099131",
        buyer_tax_id="04595257",
        line_items=[
            LineItem(
                description="A4 影印紙",
                quantity=Decimal("10"),
                unit_price=Decimal("120"),
                amount=Decimal("1200"),
            ),
            LineItem(
                description="碳粉匣",
                quantity=Decimal("2"),
                unit_price=Decimal("1500"),
                amount=Decimal("3000"),
            ),
        ],
        subtotal=Decimal("4200"),
        tax=Decimal("210"),
        total=Decimal("4410"),
    )


@pytest.mark.parametrize(
    ("invalid", "field"),
    [
        ({"invoice_date": "0115-11-01"}, "invoice_date"),
        ({"seller_tax_id": "2209913"}, "seller_tax_id"),
        ({"line_items": []}, "line_items"),
        (
            {
                "line_items": [
                    {"description": "A4 影印紙", "quantity": 0, "unit_price": 120, "amount": 0}
                ]
            },
            "quantity",
        ),
    ],
    ids=["roc-year-date", "malformed-tax-id", "no-line-items", "zero-quantity"],
)
def test_invalid_output_is_fed_back_and_retried(
    image: Path, invalid: dict[str, Any], field: str
) -> None:
    fake = FakeModel([raw_output(**invalid), raw_output()])

    result = extract_invoice(
        image, fake.client(), model="gpt-4o-mini", max_retries=2, backoff=NO_WAIT
    )

    assert result.invoice.invoice_date == date(2026, 11, 1)
    assert len(fake.requests) == 2
    # 只看最後一則錯誤回饋；前一則是模型上次的輸出，本來就含所有欄位名稱。
    feedback = fake.requests[1]["messages"][-1]["content"]
    assert field in feedback


def test_business_rule_violations_are_not_retried(image: Path) -> None:
    # 總計對不上（4200 + 210 ≠ 9999）是業務規則問題，照單據回傳，留給規則檢查。
    fake = FakeModel([raw_output(total=9999)])

    result = extract_invoice(
        image, fake.client(), model="gpt-4o-mini", max_retries=2, backoff=NO_WAIT
    )

    assert len(fake.requests) == 1
    assert result.invoice.to_invoice().total == Decimal("9999")


def test_non_integer_amounts_convert_to_exact_decimals(image: Path) -> None:
    fake = FakeModel(
        [
            raw_output(
                line_items=[
                    {"description": "膠帶", "quantity": 0.5, "unit_price": 19.9, "amount": 9.95}
                ],
                subtotal=9.95,
                tax=0.5,
                total=10.45,
            )
        ]
    )

    invoice = extract_invoice(
        image, fake.client(), model="gpt-4o-mini", max_retries=2, backoff=NO_WAIT
    ).invoice.to_invoice()

    item = invoice.line_items[0]
    assert (item.quantity, item.unit_price, item.amount) == (
        Decimal("0.5"),
        Decimal("19.9"),
        Decimal("9.95"),
    )
    assert (invoice.subtotal, invoice.tax, invoice.total) == (
        Decimal("9.95"),
        Decimal("0.5"),
        Decimal("10.45"),
    )


def test_unsupported_image_format_is_rejected_before_calling_the_model(tmp_path: Path) -> None:
    image = tmp_path / "invoice.gif"
    image.write_bytes(b"GIF89a")
    fake = FakeModel([raw_output()])

    with pytest.raises(ValueError, match="不支援的圖片格式"):
        extract_invoice(image, fake.client(), model="gpt-4o-mini", max_retries=2, backoff=NO_WAIT)

    assert fake.requests == []


@pytest.mark.parametrize("max_retries", [0, 2])
def test_raises_after_max_retries(image: Path, max_retries: int) -> None:
    fake = FakeModel([raw_output(invoice_date="0115-11-01")] * (max_retries + 1))

    with pytest.raises(ExtractionError):
        extract_invoice(
            image, fake.client(), model="gpt-4o-mini", max_retries=max_retries, backoff=NO_WAIT
        )

    assert len(fake.requests) == max_retries + 1


def test_document_is_sent_only_in_user_message_with_strict_schema(image: Path) -> None:
    fake = FakeModel([raw_output()])

    extract_invoice(image, fake.client(), model="gpt-4o-mini", max_retries=2, backoff=NO_WAIT)

    request = fake.requests[0]
    system, user = request["messages"]
    assert system["role"] == "system"
    assert "data:image" not in json.dumps(system)
    assert user["role"] == "user"
    assert user["content"][0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert request["model"] == "gpt-4o-mini"
    assert request["response_format"]["json_schema"]["strict"] is True


@pytest.mark.parametrize(
    ("status_code", "error"),
    [
        (400, openai.BadRequestError),
        (401, openai.AuthenticationError),
    ],
)
def test_non_transient_api_errors_are_raised_without_retry(
    image: Path, status_code: int, error: type[openai.APIError]
) -> None:
    fake = FakeModel([status_code, raw_output()])
    sleeps: list[float] = []

    with pytest.raises(error):
        extract_invoice(
            image,
            fake.client(),
            model="gpt-4o-mini",
            max_retries=2,
            backoff=Backoff(sleep=sleeps.append),
        )

    assert len(fake.requests) == 1
    assert sleeps == []


def test_sdk_automatic_retries_do_not_add_to_backoff_retries(image: Path) -> None:
    # 正式環境的 client 沿用 SDK 預設的自動重試；擷取仍只照 `backoff` 重試 3 次。
    fake = FakeModel([429] * 4)

    with pytest.raises(ExtractionError, match="OpenAI 暫時無法服務"):
        extract_invoice(
            image,
            fake.client(max_retries=2),
            model="gpt-4o-mini",
            max_retries=2,
            backoff=NO_WAIT,
        )

    assert len(fake.requests) == 4


def test_backoff_retries_and_delay_are_configurable(image: Path) -> None:
    fake = FakeModel([503, 503])
    sleeps: list[float] = []

    with pytest.raises(ExtractionError):
        extract_invoice(
            image,
            fake.client(),
            model="gpt-4o-mini",
            max_retries=2,
            backoff=Backoff(max_retries=1, base_delay=10, sleep=sleeps.append),
        )

    assert len(fake.requests) == 2
    assert len(sleeps) == 1
    assert 5 <= sleeps[0] <= 15


def test_negative_backoff_retries_do_not_retry_forever(image: Path) -> None:
    fake = FakeModel([503] * 5)

    with pytest.raises(ExtractionError):
        extract_invoice(
            image,
            fake.client(),
            model="gpt-4o-mini",
            max_retries=2,
            backoff=Backoff(max_retries=-1, sleep=lambda _: None),
        )

    assert len(fake.requests) == 1
