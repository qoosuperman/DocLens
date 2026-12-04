from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

from doclens.retry import Backoff


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    extraction_max_retries: int = 2
    # OpenAI 與 ERP 遇到暫時性錯誤（429、5xx、逾時）時的退避重試，跟格式驗證的重試分開計算。
    backoff_max_retries: int = 3
    backoff_base_delay: float = 1.0
    database_url: str = "postgresql://doclens:doclens@localhost:5432/doclens"
    # 上傳的原始單據存放處，審核時對照原圖用。
    upload_dir: Path = Path("data/uploads")

    def backoff(self) -> Backoff:
        return Backoff(max_retries=self.backoff_max_retries, base_delay=self.backoff_base_delay)
