import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Callable


class AgentStatus(str, Enum):
    """Agent 執行狀態機：明確區分執行中、等待外部輸入與終態。"""

    RUNNING = "RUNNING"
    WAITING_APPROVAL = "WAITING_APPROVAL"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


@dataclass
class AgentState:
    """
    可 JSON 序列化的純資料快照（不可夾帶 DB Connection 或 Function Reference）。
    """

    thread_id: str
    status: AgentStatus = AgentStatus.RUNNING
    step_count: int = 0
    messages: list[dict[str, Any]] = field(default_factory=list)
    pending_tool_call: dict[str, Any] | None = None
    final_answer: str | None = None


class InMemoryCheckpointer:
    """
    模擬 Redis / Postgres Checkpointer：
    刻意透過 json.dumps / json.loads 強制做序列化與深拷貝隔離，
    避免開發期偷塞不可序列化的物件，或不小心共用記憶體參考。
    """

    def __init__(self) -> None:
        self._store: dict[str, str] = {}

    def save(self, state: AgentState) -> None:
        payload = asdict(state)
        payload["status"] = state.status.value
        self._store[state.thread_id] = json.dumps(payload, ensure_ascii=False)

    def load(self, thread_id: str) -> AgentState:
        if thread_id not in self._store:
            raise KeyError(f"找不到 thread_id='{thread_id}' 的 Checkpoint")
        raw = json.loads(self._store[thread_id])
        raw["status"] = AgentStatus(raw["status"])
        return AgentState(**raw)


@dataclass(frozen=True)
class ToolSpec:
    name: str
    handler: Callable[[dict[str, Any]], dict[str, Any]]
    requires_approval: bool = False  # Policy Gate：高風險寫入操作設為 True


class StatefulAgentRuntime:
    """支援 Interrupt（中斷存檔）與 Resume（讀檔續跑）的單體 Agent 狀態機。"""

    def __init__(
        self,
        checkpointer: InMemoryCheckpointer,
        tools: dict[str, ToolSpec],
        llm_decide: Callable[[list[dict[str, Any]]], dict[str, Any]],
        max_turns: int = 5,
    ) -> None:
        self._checkpointer = checkpointer
        self._tools = tools
        self._llm_decide = llm_decide
        self._max_turns = max_turns

    def run(self, thread_id: str, user_query: str) -> AgentState:
        """啟動新對話，推進直到完成或遇到需要人工審批的攔截點。"""
        state = AgentState(
            thread_id=thread_id,
            messages=[{"role": "user", "content": user_query}],
        )
        self._checkpointer.save(state)
        return self._drive(state)

    def resume(self, thread_id: str, approved: bool, reason: str = "") -> AgentState:
        """從 Checkpoint 喚醒暫停中的對話，注入審核結果後繼續推進。"""
        state = self._checkpointer.load(thread_id)
        if state.status != AgentStatus.WAITING_APPROVAL or state.pending_tool_call is None:
            raise ValueError(f"thread_id='{thread_id}' 並非等待審批狀態（目前為 {state.status.value}）")

        tc = state.pending_tool_call
        state.pending_tool_call = None

        if approved:
            result = self._execute_tool(tc["name"], tc["arguments"])
        else:
            # 拒絕時不直接拋錯，而是補回成對的 tool 失敗訊息讓模型妥善收尾
            result = {
                "ok": False,
                "error_type": "USER_REJECTED",
                "message": reason or "此操作已被審核人員拒絕",
            }

        state.messages.append({"role": "tool", "name": tc["name"], "content": result})
        state.status = AgentStatus.RUNNING
        self._checkpointer.save(state)
        return self._drive(state)

    def _drive(self, state: AgentState) -> AgentState:
        while state.step_count < self._max_turns:
            state.step_count += 1
            decision = self._llm_decide(state.messages)

            if "tool_call" not in decision:
                state.status = AgentStatus.COMPLETED
                state.final_answer = decision["content"]
                self._checkpointer.save(state)
                return state

            tc = decision["tool_call"]
            state.messages.append({"role": "assistant", "tool_call": tc})

            spec = self._tools.get(tc["name"])
            if spec and spec.requires_approval:
                # 攔截高風險工具：保留現場並存檔，立刻結束本次執行
                state.status = AgentStatus.WAITING_APPROVAL
                state.pending_tool_call = tc
                self._checkpointer.save(state)
                return state

            result = self._execute_tool(tc["name"], tc["arguments"])
            state.messages.append({"role": "tool", "name": tc["name"], "content": result})
            self._checkpointer.save(state)

        state.status = AgentStatus.FAILED
        self._checkpointer.save(state)
        return state

    def _execute_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        spec = self._tools.get(name)
        if not spec:
            return {"ok": False, "error_type": "UNKNOWN_TOOL", "message": f"Tool '{name}' 不存在"}
        return {"ok": True, "data": spec.handler(arguments)}


def mock_llm_decide(messages: list[dict[str, Any]]) -> dict[str, Any]:
    """模擬無狀態 LLM：只依據傳入的 messages 決定下一步。"""
    last = messages[-1]

    if last["role"] == "user":
        return {"tool_call": {"name": "get_order", "arguments": {"order_id": "ORD-101"}}}

    if last["role"] == "tool" and last["name"] == "get_order":
        amount = last["content"]["data"]["amount"]
        return {"tool_call": {"name": "refund_order", "arguments": {"order_id": "ORD-101", "amount": amount}}}

    if last["role"] == "tool" and last["name"] == "refund_order":
        if last["content"]["ok"]:
            data = last["content"]["data"]
            return {"content": f"已完成訂單 {data['order_id']} 退款（金額 {data['refunded_amount']} 元）。"}
        return {"content": f"無法完成退款，原因：{last['content']['message']}"}

    return {"content": "無法處理的對話狀態。"}


if __name__ == "__main__":
    FAKE_ORDERS = {
        "ORD-101": {"order_id": "ORD-101", "status": "PAID", "amount": 1280},
    }
    refund_ledger: list[dict[str, Any]] = []

    tools = {
        "get_order": ToolSpec(
            name="get_order",
            handler=lambda args: FAKE_ORDERS[args["order_id"]],
            requires_approval=False,
        ),
        "refund_order": ToolSpec(
            name="refund_order",
            handler=lambda args: (
                refund_ledger.append(args)
                or {"order_id": args["order_id"], "refunded_amount": args["amount"]}
            ),
            requires_approval=True,
        ),
    }

    checkpointer = InMemoryCheckpointer()
    runtime = StatefulAgentRuntime(checkpointer, tools, mock_llm_decide, max_turns=5)

    print("=== Scenario 1: 查詢自動放行 -> 退款攔截暫停 -> 人工核准續跑 ===")
    s1 = runtime.run("thread-001", "幫我查 ORD-101 並辦理全額退款")
    print(f"[Request 1 結束] status={s1.status.value}, step={s1.step_count}, pending={s1.pending_tool_call}")

    s1_done = runtime.resume("thread-001", approved=True)
    print(f"[Request 2 結束] status={s1_done.status.value}, step={s1_done.step_count}, answer={s1_done.final_answer}")
    print(f"帳本紀錄筆數: {len(refund_ledger)}\n")

    print("=== Scenario 2: 退款攔截暫停 -> 人工拒絕 -> 模型妥善收尾 ===")
    s2 = runtime.run("thread-002", "幫我查 ORD-101 並辦理全額退款")
    print(f"[Request 1 結束] status={s2.status.value}, step={s2.step_count}, pending={s2.pending_tool_call}")

    s2_done = runtime.resume("thread-002", approved=False, reason="超過 7 天鑑賞期，不予退刷")
    print(f"[Request 2 結束] status={s2_done.status.value}, step={s2_done.step_count}, answer={s2_done.final_answer}")
    print(f"帳本紀錄筆數（應維持 1 筆）: {len(refund_ledger)}")


