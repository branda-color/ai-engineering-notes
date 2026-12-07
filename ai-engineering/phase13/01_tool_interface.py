from dataclasses import dataclass
from typing import Any, Callable


class SystemFatalError(RuntimeError):
    """系統層不可恢復錯誤（如 DB 斷線、權限拒絕），應直接熔斷，不交給模型重試。"""


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters_schema: dict[str, Any]
    handler: Callable[[dict[str, Any]], dict[str, Any]]


class ToolRegistry:
    """後端角度的 Tool Gateway：負責契約描述、參數驗證與安全執行。"""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def describe_all(self) -> list[dict[str, Any]]:
        """Step 1 (Describe)：產生給 LLM 看的 Tool Schema 清單。"""
        return [
            {
                "name": spec.name,
                "description": spec.description,
                "parameters": spec.parameters_schema,
            }
            for spec in self._tools.values()
        ]

    def execute(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Step 3 (Execute)：執行前做型別與必填檢查，區分「可自癒錯誤」與「系統熔斷」。"""
        if name not in self._tools:
            # 模型幻覺出不存在的工具名稱 -> 回傳結構化錯誤讓模型自己修正
            return {"ok": False, "error_type": "UNKNOWN_TOOL", "message": f"Tool '{name}' 不存在"}

        spec = self._tools[name]
        required = spec.parameters_schema.get("required", [])
        properties = spec.parameters_schema.get("properties", {})

        for field in required:
            if field not in arguments or arguments[field] is None:
                return {
                    "ok": False,
                    "error_type": "INVALID_ARGUMENT",
                    "message": f"缺少必填參數 '{field}'",
                }

        for key, value in arguments.items():
            if key not in properties:
                return {
                    "ok": False,
                    "error_type": "UNKNOWN_ARGUMENT",
                    "message": f"不允許的額外參數 '{key}'",
                }
            expected_type = properties[key].get("type")
            if expected_type == "string" and not isinstance(value, str):
                return {
                    "ok": False,
                    "error_type": "TYPE_MISMATCH",
                    "message": f"參數 '{key}' 必須為 string，收到 {type(value).__name__}",
                }

        # 通過契約檢查，才真正呼叫後端函式（SystemFatalError 會直接往外拋）
        result = spec.handler(arguments)
        return {"ok": True, "data": result}


def run_agent_loop(
    user_query: str,
    registry: ToolRegistry,
    llm_decide: Callable[[list[dict[str, Any]], list[dict[str, Any]]], dict[str, Any]],
    max_turns: int = 5,
) -> str:
    """後端 Orchestrator 主迴圈：控制權永遠在後端，並強制設有 max_turns 上限。"""
    tools_spec = registry.describe_all()  # Step 1: Describe
    messages: list[dict[str, Any]] = [{"role": "user", "content": user_query}]

    for turn in range(1, max_turns + 1):
        print(f"  [Turn {turn}] 呼叫 LLM (messages={len(messages)} 條)...")
        response = llm_decide(messages, tools_spec)  # Step 2: Decide

        if "tool_call" not in response:
            print(f"  [Turn {turn}] 模型決定不再呼叫工具，產出最終回答。")
            return response["content"]

        tc = response["tool_call"]
        print(f"  [Turn {turn}] Decide -> 請求執行 `{tc['name']}` args={tc['arguments']}")

        # Step 3: Execute（若拋出 SystemFatalError 會直接穿透中斷迴圈）
        tool_result = registry.execute(tc["name"], tc["arguments"])
        print(f"  [Turn {turn}] Execute -> 結果: {tool_result}")

        # Step 4: Observe（把結果塞回對話歷史，下一輪再送給 LLM）
        messages.append({"role": "assistant", "tool_call": tc})
        messages.append({"role": "tool", "name": tc["name"], "content": tool_result})

    raise RuntimeError(f"超過 max_turns={max_turns} 上限，強制終止防止無窮迴圈")


class MockLLM:
    """模擬無狀態 LLM：只根據傳入的 messages 歷史決定下一步。"""

    def __init__(self, mode: str) -> None:
        self.mode = mode

    def __call__(self, messages: list[dict[str, Any]], tools_spec: list[dict[str, Any]]) -> dict[str, Any]:
        last_msg = messages[-1]

        if self.mode == "self_correct":
            if last_msg["role"] == "user":
                # 第 1 輪：故意漏傳必填參數 order_id
                return {"tool_call": {"name": "get_order", "arguments": {}}}
            if last_msg["role"] == "tool" and not last_msg["content"]["ok"]:
                # 第 2 輪：看到錯誤訊息後，自己補上 order_id 重試
                return {"tool_call": {"name": "get_order", "arguments": {"order_id": "ORD-101"}}}
            # 第 3 輪：拿到資料，組織自然語言回覆
            data = last_msg["content"]["data"]
            return {"content": f"訂單 {data['order_id']} 目前狀態為：{data['status']}（金額 {data['amount']}）。"}

        # mode == "fatal"
        return {"tool_call": {"name": "get_order", "arguments": {"order_id": "ORD-500"}}}


if __name__ == "__main__":
    FAKE_DB = {
        "ORD-101": {"order_id": "ORD-101", "status": "SHIPPED", "amount": 1280},
    }

    def get_order_handler(args: dict[str, Any]) -> dict[str, Any]:
        order_id = args["order_id"]
        if order_id == "ORD-500":
            raise SystemFatalError("PostgreSQL connection pool exhausted")
        if order_id not in FAKE_DB:
            return {"found": False, "order_id": order_id}
        return FAKE_DB[order_id]

    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="get_order",
            description="查詢訂單狀態與金額，必須提供 order_id",
            parameters_schema={
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"],
            },
            handler=get_order_handler,
        )
    )

    print("=== Scenario 1: 模型參數漏傳 -> 防線攔截 -> 下一輪自我修正 ===")
    answer = run_agent_loop("幫我查 ORD-101 的狀態", registry, MockLLM("self_correct"))
    print(f"最終回覆: {answer}\n")

    print("=== Scenario 2: 系統底層故障 -> 觸發 SystemFatalError 直接熔斷 ===")
    try:
        run_agent_loop("幫我查 ORD-500 的狀態", registry, MockLLM("fatal"))
    except SystemFatalError as e:
        print(f"系統熔斷攔截成功（未浪費下一輪 Token）: {e}")

