import numpy as np


def patchify(image: np.ndarray, patch_size: int) -> np.ndarray:
    """
    將單張影像切分為不重疊的 Patch 序列。
    image shape: (H, W, C)
    回傳: (num_patches, patch_size * patch_size * C)
    """
    H, W, C = image.shape
    assert H % patch_size == 0 and W % patch_size == 0, "影像長寬必須能被 patch_size 整除"

    grid_h = H // patch_size
    grid_w = W // patch_size

    # 先將空間維度拆成 (grid_h, patch_size, grid_w, patch_size, C)
    # 再透過 transpose 把 grid 維度拉到前面，確保每個 Patch 內部的像素保持連續
    patches = image.reshape(grid_h, patch_size, grid_w, patch_size, C)
    patches = patches.transpose(0, 2, 1, 3, 4)  # (grid_h, grid_w, patch_size, patch_size, C)
    return patches.reshape(grid_h * grid_w, patch_size * patch_size * C)


def build_2d_pos_embedding(grid_h: int, grid_w: int, d_model: int) -> np.ndarray:
    """
    產生簡易 2D Sinusoidal Positional Embedding（前半維度編碼 Y 軸，後半維度編碼 X 軸）。
    回傳 shape: (grid_h * grid_w, d_model)
    """
    assert d_model % 4 == 0, "d_model 須為 4 的倍數以拆給 Y/X 的 sin/cos"
    half_d = d_model // 2
    y_pos = np.arange(grid_h)[:, None]  # (grid_h, 1)
    x_pos = np.arange(grid_w)[:, None]  # (grid_w, 1)

    div_term = np.exp(np.arange(0, half_d, 2) * -(np.log(10000.0) / half_d))

    pe_y = np.zeros((grid_h, half_d))
    pe_y[:, 0::2] = np.sin(y_pos * div_term)
    pe_y[:, 1::2] = np.cos(y_pos * div_term)

    pe_x = np.zeros((grid_w, half_d))
    pe_x[:, 0::2] = np.sin(x_pos * div_term)
    pe_x[:, 1::2] = np.cos(x_pos * div_term)

    # Broadcast 拼成 (grid_h, grid_w, d_model) 再攤平為序列
    pe_2d = np.concatenate(
        [
            np.repeat(pe_y[:, None, :], grid_w, axis=1),
            np.repeat(pe_x[None, :, :], grid_h, axis=0),
        ],
        axis=-1,
    )
    return pe_2d.reshape(grid_h * grid_w, d_model)


def vit_patch_embed(
    image: np.ndarray,
    patch_size: int,
    W_proj: np.ndarray,
    cls_token: np.ndarray,
) -> np.ndarray:
    """
    完整 ViT Patch Embedding 流程：Patchify -> Linear Projection -> 2D Pos Embed -> 拼接 [CLS]
    """
    H, W, _ = image.shape
    grid_h, grid_w = H // patch_size, W // patch_size
    d_model = W_proj.shape[1]

    patches = patchify(image, patch_size)            # (N, P*P*C)
    patch_tokens = patches @ W_proj                  # (N, d_model)
    pos_embed = build_2d_pos_embedding(grid_h, grid_w, d_model)
    patch_tokens = patch_tokens + pos_embed          # 注入 2D 空間座標

    # [CLS] 放序列最前端，總長度為 1 + N
    return np.concatenate([cls_token, patch_tokens], axis=0)


if __name__ == "__main__":
    np.random.seed(42)
    H, W, C = 224, 224, 3
    patch_size = 16
    d_model = 128

    image = np.random.randn(H, W, C)
    patch_dim = patch_size * patch_size * C  # 768
    W_proj = np.random.randn(patch_dim, d_model) * 0.02
    cls_token = np.random.randn(1, d_model) * 0.02

    tokens = vit_patch_embed(image, patch_size, W_proj, cls_token)
    print(f"輸入影像 shape: {image.shape} -> 總像素數: {H * W}")
    print(f"Patch 維度 (P*P*C): {patch_dim} -> 投影至 d_model: {d_model}")
    print(f"輸出 Token 序列 shape: {tokens.shape} (1 [CLS] + {(H // patch_size) * (W // patch_size)} patches)")
