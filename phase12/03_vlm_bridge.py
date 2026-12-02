import numpy as np


def gelu(x: np.ndarray) -> np.ndarray:
    """LLaVA MLP Projector 常用的非線性激活函數。"""
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * np.power(x, 3))))


def llava_mlp_projector(
    vision_tokens: np.ndarray,
    W1: np.ndarray,
    b1: np.ndarray,
    W2: np.ndarray,
    b2: np.ndarray,
) -> np.ndarray:
    """
    LLaVA 路線（逐字翻譯機）：
    用兩層 MLP 將 ViT 吐出的所有 Patch Token 直接投影到 LLM 的 d_llm 維度空間。
    Token 數量完全不壓縮（N_vis 個進去，N_vis 個出來）。
    """
    hidden = gelu(vision_tokens @ W1 + b1)
    return hidden @ W2 + b2  # (N_vis, d_llm)


def softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - np.max(x, axis=-1, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)


def qformer_cross_attention(
    learnable_queries: np.ndarray,
    vision_tokens: np.ndarray,
    W_q: np.ndarray,
    W_k: np.ndarray,
    W_v: np.ndarray,
    W_out: np.ndarray,
) -> np.ndarray:
    """
    BLIP-2 / Q-Former 路線（秘書摘要機）：
    - Query 來自固定數量的可學習便條紙（例如 32 個），shape: (num_queries, d_q)
    - Key 與 Value 來自 ViT 吐出的全部視覺 Patch，shape: (N_vis, d_vision)
    無論圖片原本切出多少個 Patch，Cross-Attention 永遠只輸出固定 num_queries 個摘要 Token。
    """
    Q = learnable_queries @ W_q  # (32, d_k)
    K = vision_tokens @ W_k      # (N_vis, d_k)
    V = vision_tokens @ W_v      # (N_vis, d_k)

    d_k = Q.shape[-1]
    attn_weights = softmax((Q @ K.T) / np.sqrt(d_k))  # (32, N_vis)
    summary = attn_weights @ V                        # (32, d_k)
    return summary @ W_out                            # (32, d_llm)


def assemble_multimodal_prompt(
    projected_vision: np.ndarray,
    text_prompt_tokens: np.ndarray,
) -> np.ndarray:
    """
    模擬送進 LLM 之前的輸入序列組裝：
    [視覺假文字 Token] + [使用者文字 Token] 拼在同一條序列上，
    之後進 LLM 就跟一般純文字 Self-Attention 完全一樣。
    """
    return np.concatenate([projected_vision, text_prompt_tokens], axis=0)


if __name__ == "__main__":
    np.random.seed(42)
    d_vision, d_llm, d_k = 128, 256, 64
    n_text, num_queries = 12, 32

    text_tokens = np.random.randn(n_text, d_llm)

    # LLaVA 2-layer MLP Projector 權重
    W1 = np.random.randn(d_vision, d_llm) * 0.02
    b1 = np.zeros(d_llm)
    W2 = np.random.randn(d_llm, d_llm) * 0.02
    b2 = np.zeros(d_llm)

    # Q-Former Cross-Attention 權重（固定 32 張便條紙）
    queries = np.random.randn(num_queries, d_k) * 0.02
    W_q = np.random.randn(d_k, d_k) * 0.02
    W_k = np.random.randn(d_vision, d_k) * 0.02
    W_v = np.random.randn(d_vision, d_k) * 0.02
    W_out = np.random.randn(d_k, d_llm) * 0.02

    for label, n_patches in [("標準解析度 (196 patches)", 196), ("高解析 Any-Res (1024 patches)", 1024)]:
        vis = np.random.randn(n_patches, d_vision)

        llava_in = assemble_multimodal_prompt(llava_mlp_projector(vis, W1, b1, W2, b2), text_tokens)
        qformer_in = assemble_multimodal_prompt(qformer_cross_attention(queries, vis, W_q, W_k, W_v, W_out), text_tokens)

        print(f"[{label}]")
        print(f"  LLaVA   送進 LLM: {llava_in.shape} -> Attention 成本 O(N^2) = {llava_in.shape[0]**2:,}")
        print(f"  Q-Former送進 LLM: {qformer_in.shape} -> Attention 成本 O(N^2) = {qformer_in.shape[0]**2:,}")
