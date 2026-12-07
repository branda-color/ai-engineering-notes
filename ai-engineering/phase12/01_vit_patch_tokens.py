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


def pixel_shuffle_merge(
    patch_tokens: np.ndarray,
    grid_h: int,
    grid_w: int,
    W_merge: np.ndarray,
    scale: int = 2,
) -> np.ndarray:
    """
    現代 VLM 常用的視覺 Token 壓縮（Pixel Shuffle / Token Merging）：
    將相鄰 scale x scale 個空間 Patch 折疊進 Channel 維度，再線性投影回 d_model。
    Token 數量直接降為 1 / (scale^2)，同時保留局部空間紋理（不直接做 AvgPool 糊掉）。
    """
    assert grid_h % scale == 0 and grid_w % scale == 0, "grid 長寬須能被 scale 整除"
    d_model = patch_tokens.shape[1]

    # 還原為 2D 空間網格 -> 折疊鄰近 scale x scale 格子 -> 壓回序列
    grid = patch_tokens.reshape(grid_h, grid_w, d_model)
    merged = grid.reshape(grid_h // scale, scale, grid_w // scale, scale, d_model)
    merged = merged.transpose(0, 2, 1, 3, 4)  # (H/s, W/s, s, s, d_model)
    merged = merged.reshape((grid_h // scale) * (grid_w // scale), d_model * scale * scale)
    return merged @ W_merge  # (N / s^2, d_model)


def any_resolution_tiling(
    image: np.ndarray,
    tile_size: int,
    patch_size: int,
    W_proj: np.ndarray,
    cls_token: np.ndarray,
    W_merge: np.ndarray,
) -> dict[str, int | tuple[int, int]]:
    """
    模擬 Any-Resolution（動態切塊）：
    1 張全域縮圖（Global Thumbnail） + N 張高解析局部子圖（Local Tiles），
    並於送入 LLM 前透過 Pixel Shuffle (2x2) 壓縮 Token 預算。
    """
    H, W, C = image.shape
    assert H % tile_size == 0 and W % tile_size == 0

    tiles_h, tiles_w = H // tile_size, W // tile_size
    num_tiles = tiles_h * tiles_w
    grid = tile_size // patch_size  # 單張 tile 的 grid 邊長（例如 224/16 = 14）

    # 模擬 Global Thumbnail（最簡單步長取樣代表縮圖）+ Local Tiles
    thumbnail = image[::tiles_h, ::tiles_w, :][:tile_size, :tile_size, :]
    all_views = [thumbnail] + [
        image[r * tile_size : (r + 1) * tile_size, c * tile_size : (c + 1) * tile_size, :]
        for r in range(tiles_h)
        for c in range(tiles_w)
    ]

    raw_patch_tokens = 0
    compressed_tokens = []
    for view in all_views:
        # 去掉 [CLS]，只對空間 Patch 做 2x2 壓縮
        tokens = vit_patch_embed(view, patch_size, W_proj, cls_token)[1:]
        raw_patch_tokens += tokens.shape[0]
        compressed_tokens.append(pixel_shuffle_merge(tokens, grid, grid, W_merge, scale=2))

    final_seq = np.concatenate(compressed_tokens, axis=0)
    return {
        "views": len(all_views),
        "raw_tokens": raw_patch_tokens,
        "compressed_shape": final_seq.shape,
        "num_tiles": num_tiles,
    }


if __name__ == "__main__":
    np.random.seed(42)
    H, W, C = 224, 224, 3
    patch_size = 16
    d_model = 128

    image = np.random.randn(H, W, C)
    patch_dim = patch_size * patch_size * C  # 768
    W_proj = np.random.randn(patch_dim, d_model) * 0.02
    cls_token = np.random.randn(1, d_model) * 0.02
    W_merge = np.random.randn(d_model * 4, d_model) * 0.02

    tokens = vit_patch_embed(image, patch_size, W_proj, cls_token)
    print(f"[單張標準圖] 輸入: {image.shape} -> 輸出序列: {tokens.shape} (1 [CLS] + 196 patches)")

    # 測試 Any-Resolution + Pixel Shuffle（模擬 448 x 896 寬螢幕文件截圖）
    wide_doc = np.random.randn(448, 896, 3)
    naive_tokens = (448 // patch_size) * (896 // patch_size)
    stats = any_resolution_tiling(wide_doc, tile_size=224, patch_size=16, W_proj=W_proj, cls_token=cls_token, W_merge=W_merge)

    print(f"\n[寬螢幕文件 {wide_doc.shape}]")
    print(f"1. 若不壓縮直接送進 LLM: {naive_tokens} tokens (Attention O(N^2) = {naive_tokens**2:,})")
    print(f"2. Any-Res 切塊 (1 縮圖 + {stats['num_tiles']} 局部圖) 原始總數: {stats['raw_tokens']} tokens")
    print(f"3. 經 2x2 Pixel Shuffle 壓縮後送入 LLM: {stats['compressed_shape']} (Attention 降至 {stats['compressed_shape'][0]**2:,})")
