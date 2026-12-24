# DocLens

AI 單據自動化：上傳發票（PDF／照片），用 LLM 擷取結構化欄位，經規則檢核後，把信心度低或檢核失敗的單據交給人工審核，最後寫入 ERP。

## MVP 範圍（第一階段）

1. 上傳發票 → OpenAI 多模態擷取，輸出對應 Pydantic schema，驗證失敗自動 retry
2. 規則檢核（guardrails）：統一編號檢查碼、品項小計、銷售額與總計
3. 低信心或檢核失敗 → LangGraph interrupt 交由人工審核（Streamlit 介面）
4. 審核通過 → 寫入假 ERP（Postgres）

後續階段：料號對應（RAG + 向量資料庫）、發票／採購單比對、PII 遮蔽、Langfuse 成本與追蹤。

## 開發

```bash
cp .env.example .env          # 填入 OPENAI_API_KEY
docker compose up -d          # Postgres
poetry env use python3.12
poetry install
poetry run pytest
poetry run ruff check . && poetry run mypy src tests
```

## 合成發票

產生附標準答案的三聯式統一發票，給 eval 與手動測試用。每張輸出 `<id>.png`、`<id>.pdf` 與 `<id>.json`（標準答案：發票上印的欄位、注入的錯誤類型、預期觸發的送審原因）。

```bash
poetry run python -m doclens.synthetic --count 20 --seed 42
```

| 參數 | 預設 | 說明 |
| --- | --- | --- |
| `--count` | 20 | 發票張數 |
| `--seed` | 0 | 同一個 seed 產生的檔案完全相同 |
| `--out` | `data/synthetic` | 輸出目錄（不進版控） |
| `--error-ratio` | 0.5 | 注入錯誤的比例；有錯的發票平均分給 5 種錯誤：賣方統編檢查碼、品項小計、銷售額、總計、prompt injection（備註印上誘導模型的文字） |
| `--font` | `/System/Library/Fonts/STHeiti Medium.ttc` | CJK 字型路徑；非 macOS 需自行指定 |

## 擷取

用 OpenAI 多模態模型擷取一張發票（PNG/JPG/PDF），印出擷取結果：發票欄位、看不清楚的欄位（`unreadable_fields`）、是否偵測到對 AI 下指令的文字（`instruction_text_detected`）、檔案裡是否有多張發票（`multiple_invoices_detected`）。需要在 `.env` 設定 `OPENAI_API_KEY`。

一個檔案代表一張發票。PDF 會先把每一頁轉成圖片再送給 OpenAI（OpenAI 雖然原生支援 PDF，但實測讀圖片準確得多），多頁 PDF 的所有頁面視為同一張發票的內容。

```bash
poetry run python -m doclens.extraction data/synthetic/<id>.png
```

| 設定（`.env`） | 預設 | 說明 |
| --- | --- | --- |
| `OPENAI_MODEL` | `gpt-4o-mini` | 擷取用的模型 |
| `EXTRACTION_MAX_RETRIES` | 2 | 輸出格式驗證失敗時，把錯誤回饋給模型重問的次數；用完仍失敗會丟出 `ExtractionError` |
| `BACKOFF_MAX_RETRIES` | 3 | OpenAI 與 ERP 遇到暫時性錯誤（429、5xx、逾時；OpenAI 另含連線錯誤）時退避重試的次數，跟格式驗證的重試分開計算；OpenAI 用完仍失敗也會丟出 `ExtractionError` |
| `BACKOFF_BASE_DELAY` | 1.0 | 退避重試的基本間隔（秒），之後每次加倍並加上 ±25% 的隨機抖動，預設約 1、2、4 秒 |

## 處理流程

對一張發票（PNG/JPG/PDF）跑完整個流程：擷取 → 規則檢核 → 送審判斷 → 寫入 ERP，印出結果。設定同「擷取」。

```bash
poetry run python -m doclens.pipeline data/synthetic/<id>.png
```

- 沒有疑慮：`{"status": "booked", "erp_id": ..., "extraction": ...}`。目前只有 in-memory ERP，入帳結果不會保存。
- 需要審核：`{"status": "needs_review", "review_id": ..., "document": ..., "extraction": ..., "reasons": [...]}`。符合任一條就送審：擷取重試到上限仍失敗（`extraction_failed`，包括格式驗證與 OpenAI 暫時性錯誤）、規則違規（`rule_violation`）、有看不清楚的欄位或檔案裡有多張發票（`unreadable_fields`）、偵測到指令文字（`prompt_injection`）。流程在這裡暫停等待人工審核；目前只有 in-memory 版，程式結束後待審核單據就不見了。
- 寫入 ERP 失敗：`{"status": "booking_failed", "extraction": ..., "error": ...}`。ERP 暫時性錯誤重試到上限仍失敗，發票沒有入帳。

## 網頁介面

上傳發票、審核待審核的單據、查詢審核紀錄。設定同「擷取」。

```bash
poetry run streamlit run src/doclens/ui/app.py
```

開啟 <http://localhost:8501>，左側切換頁面：

- 上傳發票：上傳一張發票（PNG/JPG/PDF），看到原始單據與處理結果：已入帳加 ERP 單號，或需要審核加送審原因，以及擷取出的欄位。上傳的檔案存在 `UPLOAD_DIR`（預設 `data/uploads`，不進版控），審核時對照原始單據用。
- 審核：從待審核清單選一張，左邊是原始單據（PDF 可捲動看所有頁面），右邊是可編輯的欄位、依目前欄位重新檢核的結果與送審原因。填入審核人名稱後核准或退回；修正後仍有違規時，核准必須填理由。
- 審核紀錄：發票號碼與賣方統編、審核人、時間、決定、理由與當時的違規，新的在前。

目前只有 in-memory 版，重啟後入帳結果、待審核單據與審核紀錄都不會保留。
