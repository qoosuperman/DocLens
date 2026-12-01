"""測試共用的假 OpenAI model 與擷取輸出。"""

import json
from typing import Any

import httpx2
import openai


class FakeModel:
    """依序回傳預先寫好的原始輸出，並記錄收到的每個 request。"""

    def __init__(self, outputs: list[str], status_code: int = 200) -> None:
        self._outputs = list(outputs)
        self._status_code = status_code
        self.requests: list[dict[str, Any]] = []

    def client(self) -> openai.OpenAI:
        transport = httpx2.MockTransport(self._handle)
        # 關掉 SDK 對 429、5xx 的自動重試，request 次數才只反映 Instructor 的重問。
        return openai.OpenAI(
            api_key="test", http_client=httpx2.Client(transport=transport), max_retries=0
        )

    def _handle(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(json.loads(request.content))
        if self._status_code != 200:
            return httpx2.Response(self._status_code, json={"error": {"message": "fake error"}})
        content = self._outputs.pop(0)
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
    instruction_text_detected: bool = True,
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
            "unreadable_fields": (
                ["line_items[1].amount"] if unreadable_fields is None else unreadable_fields
            ),
            "instruction_text_detected": instruction_text_detected,
        },
        ensure_ascii=False,
    )
