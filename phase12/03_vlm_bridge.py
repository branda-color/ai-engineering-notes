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
    n_patches, d_vision = 196, 128   # ViT 吐出的 196 個 Patch (14x14)
    n_text, d_llm = 12, 256          # 使用者文字問題「這張發票金額多少？」(12 tokens)

    vision_tokens = np.random.randn(n_patches, d_vision)
    text_tokens = np.random.randn(n_text, d_llm)

    # LLaVA 2-layer MLP Projector 權重
    W1 = np.random.randn(d_vision, d_llm) * 0.02
    b1 = np.zeros(d_llm)
    W2 = np.random.randn(d_llm, d_llm) * 0.02
    b2 = np.zeros(d_llm)

    llava_vis = llava_mlp_projector(vision_tokens, W1, b1, W2, b2)
    llm_input = assemble_multimodal_prompt(llava_vis, text_tokens)

    print(f"ViT 原始輸出: {vision_tokens.shape}")
    print(f"經 LLaVA MLP 翻譯後: {llava_vis.shape}")
    print(f"拼接 {n_text} 個文字 Token 送進 LLM: {llm_input.shape} (總長度 {llm_input.shape[0]} tokens)")
