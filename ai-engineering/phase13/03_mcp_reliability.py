from dataclasses import dataclass
from enum import Enum
from pathlib import Path
import threading
import time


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


class TaskStatus(str, Enum):
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    CANCELLED = "CANCELLED"


@dataclass
class TaskRecord:
    task_id: str
    status: TaskStatus = TaskStatus.RUNNING
    result: str | None = None
    winner_note: str = ""


class AsyncTaskManager:
    """
    非同步長任務管理器：
    透過 Lock 確保終態（COMPLETED / CANCELLED）轉換的原子性，解決 Cancellation Race。
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._tasks: dict[str, TaskRecord] = {}

    def submit(self, task_id: str) -> TaskRecord:
        with self._lock:
            record = TaskRecord(task_id=task_id)
            self._tasks[task_id] = record
            return record

    def try_complete(self, task_id: str, result: str) -> bool:
        """背景工作跑完時嘗試寫入結果；若已被取消則放棄提交副作用。"""
        with self._lock:
            task = self._tasks[task_id]
            if task.status != TaskStatus.RUNNING:
                return False  # 已經先被取消了，不可覆寫終態
            task.status = TaskStatus.COMPLETED
            task.result = result
            task.winner_note = "worker 先搶到鎖 -> 成功完成"
            return True

    def try_cancel(self, task_id: str) -> TaskRecord:
        """Client 要求取消；若任務剛剛好已經完成，必須誠實回報 COMPLETED 而非假裝取消成功。"""
        with self._lock:
            task = self._tasks[task_id]
            if task.status == TaskStatus.RUNNING:
                task.status = TaskStatus.CANCELLED
                task.winner_note = "cancel 先搶到鎖 -> 成功取消"
            return task


if __name__ == "__main__":
    print("=== Part 1: Roots 路徑沙箱邊界 ===")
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

    print("\n=== Part 2: Async Task Cancellation Race（同時完成 vs 同時取消） ===")
    mgr = AsyncTaskManager()
    for round_idx in range(1, 4):
        tid = f"job-{round_idx}"
        mgr.submit(tid)
        barrier = threading.Barrier(2)  # 讓兩條執行緒在同一個起跑點同時衝線

        def worker() -> None:
            barrier.wait()
            mgr.try_complete(tid, result="report_ok")

        def client_cancel() -> None:
            barrier.wait()
            mgr.try_cancel(tid)

        t1 = threading.Thread(target=worker)
        t2 = threading.Thread(target=client_cancel)
        t1.start()
        t2.start()
        t1.join()
        t2.join()

        final = mgr._tasks[tid]
        print(f"  Round {round_idx} [{tid}] 最終一致狀態: {final.status.value} ({final.winner_note})")

