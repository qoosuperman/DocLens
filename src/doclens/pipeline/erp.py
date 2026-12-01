"""ERP 介面：寫入一張發票，回傳 ERP 單號。"""

from typing import Protocol

from doclens.schemas.invoice import Invoice


class Erp(Protocol):
    def book_invoice(self, invoice: Invoice) -> str: ...


class InMemoryErp(Erp):
    """存在記憶體的 ERP，測試時可以直接檢查寫入了什麼。"""

    def __init__(self) -> None:
        self.invoices: dict[str, Invoice] = {}

    def book_invoice(self, invoice: Invoice) -> str:
        erp_id = f"ERP-{len(self.invoices) + 1:06d}"
        self.invoices[erp_id] = invoice
        return erp_id
