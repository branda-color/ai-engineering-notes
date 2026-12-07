from pathlib import Path


class RootScopeError(PermissionError):
    """目標路徑超出 Client 授權的 Roots 白名單範圍。"""


class RootsGuard:
    """
    MCP Roots 權限邊界守衛：
    Client 啟動時宣告允許存取的根目錄（Roots），Server 在執行任何檔案操作前必須先通過檢查。
    """

    def __init__(self, allowed_roots: list[str]) -> None:
        # 預先將所有 Root 解析為絕對真實路徑（resolve 會解開 '..' 與 symlink）
        self._roots = [Path(r).resolve() for r in allowed_roots]

    def resolve_safe_path(self, requested_path: str) -> Path:
        target = Path(requested_path).resolve()
        for root in self._roots:
            # Python 3.9+ is_relative_to 可正確判斷目錄階層關係（避免 /app_secret 誤匹配 /app）
            if target.is_relative_to(root):
                return target
        raise RootScopeError(f"拒絕存取：'{requested_path}'（解析後為 '{target}'）不在授權 Roots 範圍內")


if __name__ == "__main__":
    guard = RootsGuard(allowed_roots=["/home/antigravity/branda-color/ai-engineering-notes/phase13"])

    test_cases = [
        "/home/antigravity/branda-color/ai-engineering-notes/phase13/01_tool_interface.py",
        "/home/antigravity/branda-color/ai-engineering-notes/phase13/../../.git/config",  # 嘗試 ../ 穿越
        "/etc/passwd",  # 完全不相關的敏感路徑
    ]

    for path in test_cases:
        try:
            safe = guard.resolve_safe_path(path)
            print(f"[ALLOW] {path}\n     -> {safe}")
        except RootScopeError as e:
            print(f"[BLOCK] {e}")
