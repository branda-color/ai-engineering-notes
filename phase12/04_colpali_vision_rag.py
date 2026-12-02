import numpy as np


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, eps)


def single_vector_score(query_tokens: np.ndarray, doc_patches: np.ndarray) -> float:
    """
    對照組（類似 CLIP / 單向量做法）：
    把整頁的所有拼圖向量直接平均壓成「唯一 1 條向量」，再跟 Query 平均向量算 Cosine 相似度。
    缺點：如果整頁只有角落 2 格是重點、其他 62 格是無關數字，重點訊號會被嚴重稀釋。
    """
    q_mean = l2_normalize(np.mean(query_tokens, axis=0, keepdims=True))
    d_mean = l2_normalize(np.mean(doc_patches, axis=0, keepdims=True))
    return float((q_mean @ d_mean.T)[0, 0])


def colpali_maxsim_score(query_tokens: np.ndarray, doc_patches: np.ndarray) -> float:
    """
    ColPali 核心（Late Interaction / MaxSim）：
    1. 不把整頁壓成 1 條向量，保留全部 N 個 Patch 向量。
    2. 計算 (num_query_tokens, num_patches) 的相似度矩陣。
    3. 對「每個 Query 詞」，找出整頁裡最像的那 1 個 Patch（取 max），最後全部加總。
    """
    q_norm = l2_normalize(query_tokens)   # (Q, D)
    d_norm = l2_normalize(doc_patches)    # (P, D)

    sim_matrix = q_norm @ d_norm.T        # (Q, P)
    max_per_token = np.max(sim_matrix, axis=1)  # 每個詞各自在整頁拿最高分
    return float(np.sum(max_per_token))


if __name__ == "__main__":
    np.random.seed(42)
    D, n_patches = 64, 64

    # 定義兩個關鍵語意方向：axis 0 = "Q3", axis 1 = "毛利率"
    vec_q3 = np.eye(1, D, k=0)[0]
    vec_margin = np.eye(1, D, k=1)[0]
    query_tokens = np.stack([vec_q3, vec_margin], axis=0)  # (2, D)

    # 模擬 3 頁 PDF：
    # Page 1：完全無關的公司簡介頁
    page1 = np.random.randn(n_patches, D) * 0.2

    # Page 2：目標財報頁！全頁 64 格裡有 62 格是雜訊背景，只有 patch[10] 是 Q3、patch[25] 是毛利率
    page2 = np.random.randn(n_patches, D) * 0.2
    page2[10] = vec_q3 + np.random.randn(D) * 0.05
    page2[25] = vec_margin + np.random.randn(D) * 0.05

    # Page 3：帶有一點微弱相關詞但沒有精確命中數字的架構圖頁
    page3 = np.random.randn(n_patches, D) * 0.1 + 0.12 * (vec_q3 + vec_margin)

    pages = [
        ("Page 1 (公司簡介)", page1),
        ("Page 2 (Q3 財報頁 - 角落藏重點)", page2),
        ("Page 3 (架構圖 - 整頁微弱相關)", page3),
    ]

    print("[對照組：整頁壓成單一向量平均] -> 角落重點被 62 格背景稀釋：")
    sv_ranked = sorted([(name, single_vector_score(query_tokens, p)) for name, p in pages], key=lambda x: x[1], reverse=True)
    for name, s in sv_ranked:
        print(f"  {name:<32} score = {s:.4f}")

    print("\n[ColPali MaxSim：逐詞找整頁最高分拼圖] -> 精準撈出目標頁：")
    cp_ranked = sorted([(name, colpali_maxsim_score(query_tokens, p)) for name, p in pages], key=lambda x: x[1], reverse=True)
    for name, s in cp_ranked:
        print(f"  {name:<32} score = {s:.4f}")
