from dataclasses import dataclass
import time


@dataclass
class TokenBucket:
    capacity: int          # 每分鐘允許的最大 Token 數 (TPM)
    tokens: float          # 目前桶內剩餘 Token
    last_refill: float     # 上次補充時間戳


class TPMRateLimiter:
    """
    針對 LLM API 的 Token-Per-Minute 限流器：
    採用「進場預扣 (input + max_tokens) -> 離場多退少補 (actual_tokens)」機制，
    防止單一用戶塞入超長文本或開大 max_tokens 打穿整池配額。
    """

    def __init__(self, tpm_limit: int, max_tokens_per_request: int) -> None:
        self.tpm_limit = tpm_limit
        self.max_tokens_per_request = max_tokens_per_request
        self._buckets: dict[str, TokenBucket] = {}

    def _refill(self, user_id: str, now: float) -> TokenBucket:
        bucket = self._buckets.get(user_id)
        if bucket is None:
            bucket = TokenBucket(capacity=self.tpm_limit, tokens=float(self.tpm_limit), last_refill=now)
            self._buckets[user_id] = bucket
            return bucket

        elapsed = max(0.0, now - bucket.last_refill)
        refill_rate = self.tpm_limit / 60.0  # 每秒補充的 Token 數
        bucket.tokens = min(float(bucket.capacity), bucket.tokens + elapsed * refill_rate)
        bucket.last_refill = now
        return bucket

    def try_reserve(self, user_id: str, estimated_input_tokens: int, max_output_tokens: int) -> tuple[bool, str]:
        """請求進場前檢查並預扣額度。"""
        total_reserve = estimated_input_tokens + max_output_tokens
        if total_reserve > self.max_tokens_per_request:
            return False, f"400 Bad Request: 單次請求預估 {total_reserve} tokens 超過上限 {self.max_tokens_per_request}"

        bucket = self._refill(user_id, time.monotonic())
        if bucket.tokens < total_reserve:
            return False, f"429 Too Many Requests: 剩餘額度 {bucket.tokens:.0f} 不足預扣 {total_reserve}"

        bucket.tokens -= total_reserve
        return True, f"放行 (預扣 {total_reserve}，桶內剩餘 {bucket.tokens:.0f})"

    def reconcile(self, user_id: str, reserved_tokens: int, actual_tokens: int) -> None:
        """LLM 回傳後，把「預扣過多」的額度退回桶內（若實際超支則再補扣）。"""
        bucket = self._buckets.get(user_id)
        if bucket is None:
            return
        diff = reserved_tokens - actual_tokens
        bucket.tokens = min(float(bucket.capacity), max(0.0, bucket.tokens + diff))


if __name__ == "__main__":
    limiter = TPMRateLimiter(tpm_limit=10_000, max_tokens_per_request=4_000)

    # 1. 惡意或失誤的超長請求：直接擋在 Gateway 外，連 LLM 都不會呼叫
    ok, msg = limiter.try_reserve("alice", estimated_input_tokens=3_500, max_output_tokens=1_000)
    print("[情境 1: 超長請求]", ok, "->", msg)

    # 2. 正常請求：預扣 1,000 + 2,000 = 3,000，實際 LLM 只用了 1,200 -> 退回 1,800
    ok, msg = limiter.try_reserve("alice", estimated_input_tokens=1_000, max_output_tokens=2_000)
    print("[情境 2: 進場預扣]", ok, "->", msg)
    limiter.reconcile("alice", reserved_tokens=3_000, actual_tokens=1_200)
    print(f"[情境 2: 多退少補後] alice 桶內剩餘: {limiter._buckets['alice'].tokens:.0f}")

    # 3. 連續轟炸打穿剩餘額度 (8,800 -> 連續預扣 3,500 三次)
    for i in range(3):
        ok, msg = limiter.try_reserve("alice", estimated_input_tokens=1_500, max_output_tokens=2_000)
        print(f"[情境 3: 連發 #{i+1}]", ok, "->", msg)
