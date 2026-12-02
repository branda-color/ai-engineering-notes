import numpy as np


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """將向量壓成單位長度，讓後續內積直接等價於 Cosine Similarity。"""
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, eps)


def cross_entropy_loss(logits: np.ndarray, targets: np.ndarray) -> float:
    """數值穩定的 Cross-Entropy Loss，targets 為每列正確答案的索引。"""
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_logits = np.exp(shifted)
    probs = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)
    correct_probs = probs[np.arange(len(targets)), targets]
    return float(-np.mean(np.log(np.maximum(correct_probs, 1e-12))))


def clip_contrastive_loss(
    image_emb: np.ndarray,
    text_emb: np.ndarray,
    temperature: float = 0.07,
) -> tuple[float, np.ndarray]:
    """
    對稱 InfoNCE Contrastive Loss：
    1. 雙塔向量各自 L2 Normalize
    2. 算 N x N 配對相似度矩陣並除以溫度係數
    3. 同時算「以圖找文 (axis=1)」與「以文找圖 (axis=0)」的 Cross-Entropy，取平均
    """
    img_norm = l2_normalize(image_emb)
    txt_norm = l2_normalize(text_emb)

    # N x N 配對矩陣：對角線是正確配對，非對角線是錯誤配對
    logits = (img_norm @ txt_norm.T) / temperature
    targets = np.arange(len(image_emb))

    loss_i2t = cross_entropy_loss(logits, targets)    # 以圖找文
    loss_t2i = cross_entropy_loss(logits.T, targets)  # 以文找圖
    return 0.5 * (loss_i2t + loss_t2i), logits * temperature  # 回傳未縮放的 Cosine 矩陣方便觀察


if __name__ == "__main__":
    np.random.seed(42)
    N, D = 4, 64

    # 1. 剛初始化（還沒對齊）的雙塔輸出：4 組圖文彼此不相關
    raw_img = np.random.randn(N, D)
    raw_txt = np.random.randn(N, D)
    loss_unaligned, sim_unaligned = clip_contrastive_loss(raw_img, raw_txt, temperature=0.07)

    # 2. 模擬訓練後對齊的雙塔輸出：每張圖的向量與對應文字向量方向一致（只帶微幅雜訊）
    aligned_img = np.eye(N, D)
    aligned_txt = aligned_img + np.random.randn(N, D) * 0.05
    loss_aligned, sim_aligned = clip_contrastive_loss(aligned_img, aligned_txt, temperature=0.07)

    print(f"理論上 4 選 1 亂猜基準線 ln(4) = {np.log(N):.4f}\n")
    print(f"[未對齊] InfoNCE Loss = {loss_unaligned:.4f}")
    print("Cosine 配對矩陣:\n", np.round(sim_unaligned, 2))
    print(f"\n[對齊後] InfoNCE Loss = {loss_aligned:.4f}")
    print("Cosine 配對矩陣:\n", np.round(sim_aligned, 2))
