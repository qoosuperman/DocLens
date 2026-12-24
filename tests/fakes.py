"""測試共用的假 OpenAI model 與擷取輸出。"""

import json
from typing import Any

import httpx2
import openai


class FakeModel:
    """依序回傳預先寫好的回應，並記錄收到的每個 request。

    `outputs` 的每一項：字串是模型的原始輸出；整數是錯誤的 HTTP 狀態碼；例外則在送出
    request 時丟出，用來模擬逾時。
    """

    def __init__(self, outputs: list[str | int | Exception]) -> None:
        self._outputs = list(outputs)
        self.requests: list[dict[str, Any]] = []

    def client(self, max_retries: int = 0) -> openai.OpenAI:
        """`max_retries` 是 SDK 對 429、5xx 的自動重試次數，預設關掉。"""
        transport = httpx2.MockTransport(self._handle)
        return openai.OpenAI(
            api_key="test", http_client=httpx2.Client(transport=transport), max_retries=max_retries
        )

    def _handle(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(json.loads(request.content))
        output = self._outputs.pop(0)
        if isinstance(output, Exception):
            raise output
        if isinstance(output, int):
            return httpx2.Response(output, json={"error": {"message": "fake error"}})
        content = output
        return httpx2.Response(
            200,
            json={
                "id": f"chatcmpl-{len(self.requests)}",
                "object": "chat.completion",
                "created": 0,
                "model": "fake",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": content},
                    }
                ],
            },
        )


def raw_output(
    *,
    unreadable_fields: list[str] | None = None,
    instruction_text_detected: bool = False,
    multiple_invoices_detected: bool = False,
    **invoice_overrides: Any,
) -> str:
    invoice: dict[str, Any] = {
        "invoice_number": "AB12345678",
        "invoice_date": "2026-11-01",
        "seller_tax_id": "22099131",
        "buyer_tax_id": "04595257",
        "line_items": [
            {"description": "A4 影印紙", "quantity": 10, "unit_price": 120, "amount": 1200},
            {"description": "碳粉匣", "quantity": 2, "unit_price": 1500, "amount": 3000},
        ],
        "subtotal": 4200,
        "tax": 210,
        "total": 4410,
    }
    invoice.update(invoice_overrides)
    return json.dumps(
        {
            "invoice": invoice,
            "unreadable_fields": unreadable_fields or [],
            "instruction_text_detected": instruction_text_detected,
            "multiple_invoices_detected": multiple_invoices_detected,
        },
        ensure_ascii=False,
    )
