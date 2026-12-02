"""暫時性錯誤的指數退避重試，OpenAI 擷取與寫入 ERP 共用。"""

import random
import time
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class Backoff:
    """暫時性錯誤最多重試 `max_retries` 次。

    第 n 次重試前等待約 `base_delay * 2**(n-1)` 秒，加上 ±25% 的隨機抖動；預設約 1、2、4 秒。
    `sleep` 可以換掉，測試不需要真的等待。
    """

    max_retries: int = 3
    base_delay: float = 1.0
    sleep: Callable[[float], None] = time.sleep

    def call[T](
        self, operation: Callable[[], T], *, is_transient: Callable[[Exception], bool]
    ) -> T:
        """執行 `operation`，遇到暫時性錯誤就退避重試；重試用盡仍失敗時丟出最後一次的錯誤。

        非暫時性錯誤不重試，直接丟出。
        """
        retries = 0
        while True:
            try:
                return operation()
            except Exception as error:
                if retries >= self.max_retries or not is_transient(error):
                    raise
            self.sleep(self.base_delay * 2**retries * random.uniform(0.75, 1.25))
            retries += 1
