from collections import Counter
from dataclasses import dataclass
import math
import re


@dataclass
class ChildChunk:
    chunk_id: str
    parent_id: str
    text: str


def tokenize(text: str) -> list[str]:
    """英文/錯誤碼保留完整 token，中文切字元與雙字詞。"""
    en_tokens = re.findall(r"[A-Za-z0-9_]+", text.lower())
    zh_chars = re.findall(r"[\u4e00-\u9fff]", text)
    zh_bigrams = [zh_chars[i] + zh_chars[i + 1] for i in range(len(zh_chars) - 1)]
    return en_tokens + zh_chars + zh_bigrams


class BM25:
    """
    關鍵字檢索標準演算法（不看語意，專抓精確字串）：
    - IDF 自動壓低「公司」、「規定」等高頻廢字權重，拉高罕見詞（如 ERR_502_TIMEOUT）權重。
    - k1 控制詞頻飽和度（同一個詞出現 100 次不會比出現 3 次高 30 倍）。
    - b 控制文件長度懲罰（避免長段落單純靠字數多佔便宜）。
    """

    def __init__(self, chunks: list[ChildChunk], k1: float = 1.2, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.doc_tokens = [tokenize(c.text) for c in chunks]
        self.doc_lens = [len(toks) for toks in self.doc_tokens]
        self.avgdl = sum(self.doc_lens) / max(1, len(self.doc_lens))
        self.doc_freqs = [Counter(toks) for toks in self.doc_tokens]

        # 計算每個詞在幾份文件出現過 (DF)，進而得出 IDF
        df: Counter[str] = Counter()
        for freq in self.doc_freqs:
            for term in freq:
                df[term] += 1

        n_docs = len(chunks)
        self.idf = {
            term: math.log((n_docs - count + 0.5) / (count + 0.5) + 1.0)
            for term, count in df.items()
        }

    def search(self, query: str, top_k: int = 5) -> list[tuple[str, float]]:
        q_tokens = tokenize(query)
        scores: list[tuple[str, float]] = []

        for idx, chunk in enumerate(self.chunks):
            freq = self.doc_freqs[idx]
            dl = self.doc_lens[idx]
            score = 0.0
            for term in q_tokens:
                if term not in freq:
                    continue
                tf = freq[term]
                idf = self.idf.get(term, 0.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
                score += idf * (tf * (self.k1 + 1.0)) / denom
            if score > 0:
                scores.append((chunk.chunk_id, score))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]


def reciprocal_rank_fusion(
    ranked_lists: list[list[str]],
    k: int = 60,
) -> list[tuple[str, float]]:
    """
    RRF 融合：不管原始分數尺度（BM25 無上限 vs Cosine 0~1），只看名次相加。
    排名第 1 名拿 1/(k+1)，第 2 名拿 1/(k+2)... 兩路都上榜且越靠前分數越高。
    """
    rrf_scores: dict[str, float] = {}
    for ranked_ids in ranked_lists:
        for rank, chunk_id in enumerate(ranked_ids, start=1):
            rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0.0) + 1.0 / (k + rank)

    return sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)


class MockCrossEncoderReranker:
    """
    模擬 Cross-Encoder Reranker（實務上為 bge-reranker-v2-m3 或 Cohere Rerank API）：
    同時看 Query 與 Chunk，回傳校準在 0~1 的相關度機率分數。
    """

    def __init__(self, score_table: dict[tuple[str, str], float]) -> None:
        self._scores = score_table

    def score(self, query: str, chunk: ChildChunk) -> float:
        return self._scores.get((query, chunk.chunk_id), 0.05)


def rerank_and_filter(
    query: str,
    candidate_ids: list[str],
    chunk_store: dict[str, ChildChunk],
    reranker: MockCrossEncoderReranker,
    min_score: float = 0.5,
    top_k: int = 3,
) -> list[tuple[ChildChunk, float]]:
    """第三關 A：精排並用校準後的分數設嚴格門檻，踢掉不相關片段。"""
    scored: list[tuple[ChildChunk, float]] = []
    for cid in candidate_ids:
        chunk = chunk_store[cid]
        rel_score = reranker.score(query, chunk)
        if rel_score >= min_score:
            scored.append((chunk, rel_score))

    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]


def expand_to_unique_parents(
    reranked_children: list[tuple[ChildChunk, float]],
    parent_store: dict[str, str],
) -> list[tuple[str, str]]:
    """
    第三關 B（Parent-Child 還原去重）：
    用命中的 Child 查回對應 Parent 段落，並依序去重，避免同一大段重複餵進 LLM。
    """
    seen_parents: set[str] = set()
    parents: list[tuple[str, str]] = []
    for child, _ in reranked_children:
        pid = child.parent_id
        if pid not in seen_parents:
            seen_parents.add(pid)
            parents.append((pid, parent_store[pid]))
    return parents


if __name__ == "__main__":
    parent_store = {
        "p_infra": (
            "【雲端維運手冊】所有生產環境資料庫必須啟用自動備份與跨區複寫。"
            "若發生 ERR_502_TIMEOUT，請先檢查 Cloud NAT 連線數上限與連線池設定，並於 15 分鐘內通報。"
        ),
        "p_hr": "【人資規章】員工到職滿一年享有 7 天特別休假，請假需於系統提前三天送出申請。",
    }

    sample_chunks = [
        ChildChunk("c1", "p_infra", "公司雲端規範：生產資料庫必須啟用自動備份。"),
        ChildChunk("c2", "p_infra", "公司規範：發生 ERR_502_TIMEOUT 時請檢查 Cloud NAT 連線池。"),
        ChildChunk("c3", "p_hr", "公司請假辦法：滿一年享有 7 天特別休假。"),
    ]
    chunk_store = {c.chunk_id: c for c in sample_chunks}

    bm25 = BM25(sample_chunks)
    query = "ERR_502_TIMEOUT 怎麼處理"

    # 第一關：BM25 + 向量雙路各自撈候選
    bm25_ranks = [cid for cid, _ in bm25.search(query, top_k=3)]
    vector_ranks = ["c1", "c2", "c3"]  # 模擬向量路：c1（同屬 p_infra）排第一、c2 第二

    # 第二關：RRF 融合
    fused = reciprocal_rank_fusion([bm25_ranks, vector_ranks], k=60)
    candidate_ids = [cid for cid, _ in fused]
    print("1+2關 (RRF 候選排序):", fused)

    # 第三關：Reranker 精排設門檻（min_score=0.5 踢掉無關的 c3）+ Parent 還原去重
    reranker = MockCrossEncoderReranker({
        (query, "c2"): 0.94,
        (query, "c1"): 0.62,  # 同屬 p_infra，但講的是備份，分數較低但仍過門檻
        (query, "c3"): 0.08,  # 人資規章，被門檻踢掉
    })
    reranked = rerank_and_filter(query, candidate_ids, chunk_store, reranker, min_score=0.5, top_k=3)
    print("3A關 (Reranker 過濾後):", [(c.chunk_id, s) for c, s in reranked])

    final_parents = expand_to_unique_parents(reranked, parent_store)
    print("3B關 (Parent 去重後準備餵給 LLM 的資料):", final_parents)

