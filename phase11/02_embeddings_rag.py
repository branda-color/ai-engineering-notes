from dataclasses import dataclass
import json
import re
import numpy as np


@dataclass
class Chunk:
    """檢索最小單位：務必保留 doc_id 與 chunk_id，後續引用驗證與除錯全靠它。"""
    chunk_id: str
    doc_id: str
    text: str


def chunk_text(
    doc_id: str,
    text: str,
    chunk_size: int = 80,
    overlap: int = 20,
) -> list[Chunk]:
    """
    滑動視窗切塊（Sliding Window with Overlap）：
    step = chunk_size - overlap，確保相鄰兩塊保留重疊區，防止關鍵句在邊界被劈斷。
    """
    if overlap >= chunk_size:
        raise ValueError("overlap 必須小於 chunk_size，否則視窗不會前進。")

    cleaned = " ".join(text.split())  # 正規化多餘換行與空白
    step = chunk_size - overlap
    chunks: list[Chunk] = []

    for idx, start in enumerate(range(0, len(cleaned), step)):
        piece = cleaned[start : start + chunk_size]
        if not piece:
            break
        chunks.append(Chunk(chunk_id=f"{doc_id}#c{idx}", doc_id=doc_id, text=piece))
        if start + chunk_size >= len(cleaned):
            break

    return chunks


# --- 以下為純 CPU 測試用的極簡向量化替身（實務上直接換成 Embedding API / bge-m3）---
def _tokenize(text: str) -> list[str]:
    en_tokens = re.findall(r"[A-Za-z0-9_]+", text.lower())
    zh_chars = re.findall(r"[\u4e00-\u9fff]", text)
    zh_bigrams = [zh_chars[i] + zh_chars[i + 1] for i in range(len(zh_chars) - 1)]
    return en_tokens + zh_chars + zh_bigrams


class SimpleEmbedder:
    def __init__(self, texts: list[str]) -> None:
        vocab = sorted({tok for t in texts for tok in _tokenize(t)})
        self.vocab = {tok: i for i, tok in enumerate(vocab)}

    def encode(self, text: str) -> np.ndarray:
        vec = np.zeros(len(self.vocab), dtype=np.float32)
        for tok in _tokenize(text):
            if tok in self.vocab:
                vec[self.vocab[tok]] += 1.0
        # 關鍵：L2 Normalize（壓成單位向量），之後就能直接用內積算 Cosine Similarity
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec


# --- 核心檢索邏輯：內積計分 + Threshold 過濾 ---
def retrieve_top_k(
    query: str,
    embedder: SimpleEmbedder,
    doc_matrix: np.ndarray,
    chunks: list[Chunk],
    top_k: int = 2,
    threshold: float = 0.15,
) -> list[tuple[Chunk, float]]:
    """
    doc_matrix shape: (N, D)，每一列都是已 L2 Normalize 的 Chunk 向量。
    因為兩邊都是單位向量，doc_matrix @ query_vec 直接等於 Cosine Similarity。
    """
    query_vec = embedder.encode(query)
    scores = doc_matrix @ query_vec  # shape: (N,)

    ranked_indices = np.argsort(scores)[::-1]
    results: list[tuple[Chunk, float]] = []
    for idx in ranked_indices:
        score = float(scores[idx])
        if score < threshold:
            break  # 低於門檻直接截斷，防止「硬撈無關片段」誘導 LLM 幻覺
        results.append((chunks[idx], score))
        if len(results) >= top_k:
            break
    return results


# --- 第三步：Prompt 組裝 + Chunk ID 引用驗證 ---
def build_rag_prompt(query: str, hits: list[tuple[Chunk, float]]) -> str:
    context_lines = [f"[{chunk.chunk_id}] {chunk.text}" for chunk, _ in hits]
    context_block = "\n".join(context_lines)
    return (
        "你只能根據下方提供的參考片段回答問題，嚴禁使用外部知識或腦補。\n"
        "若參考片段無法回答問題，請將 answer 設為「查無相關資料」，cited_chunk_ids 設為 []。\n"
        "請輸出 JSON，格式：{\"answer\": str, \"cited_chunk_ids\": list[str]}\n\n"
        f"參考片段：\n{context_block}\n\n"
        f"使用者問題：{query}"
    )


def verify_citations(raw_json: str, retrieved_chunks: list[Chunk]) -> dict:
    """檢查模型引用的 chunk_id 是否真的存在於本次檢索結果中。"""
    payload = json.loads(raw_json)
    valid_ids = {c.chunk_id for c in retrieved_chunks}
    cited_ids = payload.get("cited_chunk_ids", [])

    invalid_ids = [cid for cid in cited_ids if cid not in valid_ids]
    if invalid_ids:
        raise ValueError(f"引用幻覺：模型捏造了不存在於本次檢索結果的 ID -> {invalid_ids}")
    return payload


if __name__ == "__main__":
    docs = {
        "infra_policy": (
            "公司雲端架構規範：所有生產環境資料庫必須啟用自動備份與跨區複寫。"
            "若發生 ERR_502_TIMEOUT 錯誤，請先檢查 Cloud NAT 連線數上限與連線池設定，"
            "並於 15 分鐘內在值班頻道回報。"
        ),
        "hr_leave": (
            "員工請假辦法：到職滿一年享有 7 天特別休假，請假需於系統提前三天送出申請。"
        ),
    }

    all_chunks: list[Chunk] = []
    for doc_id, content in docs.items():
        all_chunks.extend(chunk_text(doc_id, content, chunk_size=50, overlap=15))

    embedder = SimpleEmbedder([c.text for c in all_chunks])
    doc_matrix = np.vstack([embedder.encode(c.text) for c in all_chunks])

    # 情境 1：正常命中並通過引用驗證
    q1 = "ERR_502_TIMEOUT 要檢查什麼"
    hits1 = retrieve_top_k(q1, embedder, doc_matrix, all_chunks, top_k=2, threshold=0.15)
    prompt1 = build_rag_prompt(q1, hits1)
    llm_resp1 = json.dumps({
        "answer": "請先檢查 Cloud NAT 連線數上限與連線池設定，並在 15 分鐘內於值班頻道回報。",
        "cited_chunk_ids": ["infra_policy#c1"],
    }, ensure_ascii=False)
    print("=== 情境 1：正常命中與引用驗證 ===")
    print("Prompt 片段數：", len(hits1))
    print("驗證結果：", verify_citations(llm_resp1, [c for c, _ in hits1]))

    # 情境 2：低標撈到無關片段，由第三層 LLM 語意拒答
    q2 = "今天中午公司便當吃什麼"
    hits2 = retrieve_top_k(q2, embedder, doc_matrix, all_chunks, top_k=2, threshold=0.15)
    prompt2 = build_rag_prompt(q2, hits2)
    llm_resp2 = json.dumps({
        "answer": "查無相關資料",
        "cited_chunk_ids": [],
    }, ensure_ascii=False)
    print("\n=== 情境 2：無關問題靠第三層語意拒答 ===")
    print("檢索漏網片段：", [c.chunk_id for c, _ in hits2])
    print("驗證結果：", verify_citations(llm_resp2, [c for c, _ in hits2]))

    # 情境 3：模型捏造不存在的 Chunk ID，被後端擋下
    print("\n=== 情境 3：攔截模型捏造引用 ===")
    hallucinated_resp = json.dumps({
        "answer": "請先重開機。",
        "cited_chunk_ids": ["infra_policy#c99"],
    }, ensure_ascii=False)
    try:
        verify_citations(hallucinated_resp, [c for c, _ in hits1])
    except ValueError as err:
        print("成功攔截 ->", err)


