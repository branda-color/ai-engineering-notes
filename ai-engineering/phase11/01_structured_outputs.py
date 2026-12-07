from dataclasses import dataclass
from datetime import date
import json


class DomainValidationError(Exception):
    """自訂驗證錯誤：把精確的錯誤欄位與原因帶回給 Retry Loop。"""


@dataclass
class LineItem:
    name: str
    amount: float


@dataclass
class InvoiceDomain:
    """
    Domain Model（系統內部合約）：
    注意欄位順序：reasoning 與 evidence_quote 放在最前面，
    強制自回歸模型先寫出推論與原文依據，再填後面的結構化數字與日期。
    """
    reasoning: str
    evidence_quote: str | None
    issue_date: date
    due_date: date | None  # 顯式退路：文件沒寫到期日時允許為 None，不逼模型亂猜
    items: list[LineItem]
    total_amount: float


def validate_invoice_payload(raw_json: str, source_text: str) -> InvoiceDomain:
    """
    兩段式驗證的第二層（Domain & 業務邏輯驗證）：
    假設第一層 Constrained Decoding 已經保證基本 JSON 結構，
    這裡負責擋下「語法合法但語意/業務規則錯誤」的輸出。
    """
    try:
        data = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise DomainValidationError(f"JSON 解析失敗: {exc}") from exc

    required_keys = {"reasoning", "evidence_quote", "issue_date", "due_date", "items", "total_amount"}
    missing = required_keys - data.keys()
    if missing:
        raise DomainValidationError(f"缺少必填欄位: {sorted(missing)}")

    # 1. Grounding 檢查：若有提供原文引用，必須真的出現在原文中，防止幻覺
    evidence = data["evidence_quote"]
    if evidence is not None and evidence not in source_text:
        raise DomainValidationError(
            f"evidence_quote '{evidence}' 未出現在原文中，請引用真實片段或設為 null。"
        )

    # 2. 日期解析與跨欄位不變量 (due_date >= issue_date)
    try:
        issue_dt = date.fromisoformat(data["issue_date"])
        due_dt = date.fromisoformat(data["due_date"]) if data["due_date"] is not None else None
    except ValueError as exc:
        raise DomainValidationError(f"日期格式必須為 YYYY-MM-DD: {exc}") from exc

    if due_dt is not None and due_dt < issue_dt:
        raise DomainValidationError(
            f"業務邏輯錯誤: due_date ({due_dt}) 早於 issue_date ({issue_dt})。"
        )

    # 3. 明細加總不變量 (sum(items) == total_amount)
    items = [LineItem(name=item["name"], amount=float(item["amount"])) for item in data["items"]]
    items_sum = round(sum(item.amount for item in items), 2)
    total = round(float(data["total_amount"]), 2)
    if abs(items_sum - total) > 1e-2:
        raise DomainValidationError(
            f"金額加總不符: 明細合計 {items_sum} != total_amount {total}。"
        )

    return InvoiceDomain(
        reasoning=data["reasoning"],
        evidence_quote=evidence,
        issue_date=issue_dt,
        due_date=due_dt,
        items=items,
        total_amount=total,
    )


class MockLLMClient:
    """模擬已開啟 Constrained Decoding 的模型：保證回傳合法 JSON，但語意與業務規則仍可能出錯。"""

    def __init__(self, responses: list[str]) -> None:
        self._responses = responses
        self.call_count = 0
        self.received_prompts: list[str] = []

    def generate(self, prompt: str) -> str:
        self.received_prompts.append(prompt)
        idx = min(self.call_count, len(self._responses) - 1)
        self.call_count += 1
        return self._responses[idx]


def extract_invoice_with_retry(
    llm: MockLLMClient,
    source_text: str,
    max_retries: int = 2,
) -> InvoiceDomain | None:
    """
    Bounded Retry Loop：
    將應用層捕捉到的 DomainValidationError 精確餵回 Prompt 要求修正，
    超過 max_retries 則走 Fallback（回傳 None / 送入 Dead-letter queue），防止無限重試。
    """
    base_prompt = f"請從以下文本抽取發票資訊並輸出 JSON：\n{source_text}"
    current_prompt = base_prompt

    for attempt in range(1, max_retries + 2):
        raw_output = llm.generate(current_prompt)
        try:
            result = validate_invoice_payload(raw_output, source_text)
            print(f"[Attempt {attempt}] 驗證通過。")
            return result
        except DomainValidationError as err:
            print(f"[Attempt {attempt}] 驗證失敗 -> {err}")
            if attempt > max_retries:
                print(f"[Fallback] 已達重試上限 ({max_retries} 次)，轉入人工複核佇列。")
                return None
            # 把具體錯誤原因與上一次的錯誤輸出附回去，讓模型做針對性修正
            current_prompt = (
                f"{base_prompt}\n\n"
                f"你上一次的輸出為：\n{raw_output}\n"
                f"違反了以下規則：{err}\n"
                "請修正上述問題後重新輸出完整 JSON。"
            )
    return None


if __name__ == "__main__":
    sample_doc = (
        "發票開立日：2026-11-20。項目：雲端主機費 1200.0 元、資料庫服務費 800.5 元。"
        "總金額為 2000.5 元。本單未記載付款期限。"
    )

    # 情境一：第一次語法合規但「明細加總不符 + 亂編日期」，第二次收到錯誤回饋後修正並保留 due_date=null
    print("=== 情境一：合規幻覺被攔截後自我修正 ===")
    bad_first = json.dumps({
        "reasoning": "共兩筆費用，總計應為 2000.5，猜測期限為一個月後。",
        "evidence_quote": "雲端主機費 1200.0 元、資料庫服務費 800.5 元",
        "issue_date": "2026-11-20",
        "due_date": "2026-11-10",  # 故意早於開立日
        "items": [{"name": "雲端主機費", "amount": 1200.0}, {"name": "資料庫服務費", "amount": 800.0}],
        "total_amount": 2000.5,
    }, ensure_ascii=False)

    fixed_second = json.dumps({
        "reasoning": "明細為 1200.0 與 800.5，合計 2000.5；原文未記載付款期限故填 null。",
        "evidence_quote": "本單未記載付款期限",
        "issue_date": "2026-11-20",
        "due_date": None,
        "items": [{"name": "雲端主機費", "amount": 1200.0}, {"name": "資料庫服務費", "amount": 800.5}],
        "total_amount": 2000.5,
    }, ensure_ascii=False)

    client_1 = MockLLMClient([bad_first, fixed_second])
    parsed = extract_invoice_with_retry(client_1, sample_doc, max_retries=2)
    print("最終結果：", parsed)

    # 情境二：持續出現未出現在原文的幻覺，觸發 Bounded Retry 上限後安全降級
    print("\n=== 情境二：超過重試上限觸發 Fallback ===")
    hallucinated = json.dumps({
        "reasoning": "依據標準合約推算。",
        "evidence_quote": "合約規定三十日內付款",  # 原文根本沒有這句
        "issue_date": "2026-11-20",
        "due_date": None,
        "items": [{"name": "雲端主機費", "amount": 1200.0}, {"name": "資料庫服務費", "amount": 800.5}],
        "total_amount": 2000.5,
    }, ensure_ascii=False)

    client_2 = MockLLMClient([hallucinated])
    fallback_res = extract_invoice_with_retry(client_2, sample_doc, max_retries=1)
    print("最終結果：", fallback_res)

