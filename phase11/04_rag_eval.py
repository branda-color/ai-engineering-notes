from dataclasses import dataclass


@dataclass
class EvalCase:
    query_id: str
    query: str
    expected_ids: set[str]


def recall_at_k(retrieved_ids: list[str], expected_ids: set[str], k: int) -> float:
    """前 K 名中命中多少比例的正確片段（沒進 Top-K，後面 LLM 再強也答不出來）。"""
    if not expected_ids:
        return 0.0
    top_k = set(retrieved_ids[:k])
    return len(top_k & expected_ids) / len(expected_ids)


def reciprocal_rank(retrieved_ids: list[str], expected_ids: set[str]) -> float:
    """MRR 的單題分數：第一個正確片段排第 r 名就拿 1/r 分，沒中拿 0 分。"""
    for rank, cid in enumerate(retrieved_ids, start=1):
        if cid in expected_ids:
            return 1.0 / rank
    return 0.0


def evaluate_and_gate(
    cases: list[EvalCase],
    baseline_results: dict[str, list[str]],
    candidate_results: dict[str, list[str]],
    k: int = 3,
) -> bool:
    """
    比對 Baseline（舊版）與 Candidate（新版）的檢索表現，並執行 CI/CD 發布門檻：
    1. 平均 Recall@K 與 MRR 不能倒退
    2. 單題回歸檢查（Per-Query Regression）：抓出「平均分上升但關鍵題排名變差」的隱性退步
    """
    base_recalls, cand_recalls = [], []
    base_mrrs, cand_mrrs = [], []
    regressions: list[str] = []

    for case in cases:
        b_ids = baseline_results[case.query_id]
        c_ids = candidate_results[case.query_id]

        b_rec, c_rec = recall_at_k(b_ids, case.expected_ids, k), recall_at_k(c_ids, case.expected_ids, k)
        b_rr, c_rr = reciprocal_rank(b_ids, case.expected_ids), reciprocal_rank(c_ids, case.expected_ids)

        base_recalls.append(b_rec)
        cand_recalls.append(c_rec)
        base_mrrs.append(b_rr)
        cand_mrrs.append(c_rr)

        if c_rr < b_rr:
            regressions.append(
                f"  - [{case.query_id}] {case.query} | MRR 倒退: {b_rr:.2f} -> {c_rr:.2f}"
            )

    avg_b_rec = sum(base_recalls) / len(cases)
    avg_c_rec = sum(cand_recalls) / len(cases)
    avg_b_mrr = sum(base_mrrs) / len(cases)
    avg_c_mrr = sum(cand_mrrs) / len(cases)

    print(f"Recall@{k}: Baseline={avg_b_rec:.3f} vs Candidate={avg_c_rec:.3f}")
    print(f"MRR     : Baseline={avg_b_mrr:.3f} vs Candidate={avg_c_mrr:.3f}")

    if regressions:
        print("偵測到單題回歸（平均分可能變高，但以下題目變差）：")
        for msg in regressions:
            print(msg)

    passed = (avg_c_rec >= avg_b_rec) and (avg_c_mrr >= avg_b_mrr) and not regressions
    print(f"Release Gate 結果: {'PASS (准許上線)' if passed else 'FAIL (阻擋合併)'}")
    return passed


if __name__ == "__main__":
    golden_set = [
        EvalCase("q1", "ERR_502_TIMEOUT 怎麼處理", {"c_nat"}),
        EvalCase("q2", "到職滿一年有幾天特休", {"c_leave"}),
        EvalCase("q3", "資料庫備份頻率規定", {"c_backup"}),
    ]

    # 舊版（假設純向量）：q1 沒撈進前 3 名，q2 排第 2，q3 排第 1
    baseline = {
        "q1": ["c_other1", "c_other2", "c_other3"],
        "q2": ["c_other1", "c_leave", "c_other2"],
        "q3": ["c_backup", "c_other1", "c_other2"],
    }

    # 新版（假設調了參數）：平均分全面暴漲，但 q3 從第 1 名掉到第 3 名（修 A 壞 B）
    candidate = {
        "q1": ["c_nat", "c_other1", "c_other2"],
        "q2": ["c_leave", "c_other1", "c_other2"],
        "q3": ["c_other1", "c_other2", "c_backup"],
    }

    evaluate_and_gate(golden_set, baseline, candidate, k=3)
