import json
from typing import Any, Callable


class MCPServer:
    """
    極簡 MCP Server（不依賴任何 SDK，純 JSON-RPC 2.0 路由）。
    你可以把它看成「網路版 / 跨進程版的 ToolRegistry」。
    """

    def __init__(self, server_name: str) -> None:
        self.server_name = server_name
        self._tools: dict[str, dict[str, Any]] = {}
        self._handlers: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {}
        self._resources: dict[str, dict[str, Any]] = {}
        self._resource_readers: dict[str, Callable[[], str]] = {}
        self._prompts: dict[str, dict[str, Any]] = {}
        self._prompt_builders: dict[str, Callable[[dict[str, Any]], list[dict[str, Any]]]] = {}

    def register_tool(
        self,
        name: str,
        description: str,
        input_schema: dict[str, Any],
        handler: Callable[[dict[str, Any]], dict[str, Any]],
    ) -> None:
        self._tools[name] = {
            "name": name,
            "description": description,
            "inputSchema": input_schema,  # MCP 規範固定命名為 inputSchema
        }
        self._handlers[name] = handler

    def register_resource(self, uri: str, name: str, description: str, reader: Callable[[], str]) -> None:
        self._resources[uri] = {"uri": uri, "name": name, "description": description, "mimeType": "text/plain"}
        self._resource_readers[uri] = reader

    def register_prompt(
        self,
        name: str,
        description: str,
        arguments: list[dict[str, Any]],
        builder: Callable[[dict[str, Any]], list[dict[str, Any]]],
    ) -> None:
        self._prompts[name] = {"name": name, "description": description, "arguments": arguments}
        self._prompt_builders[name] = builder

    def handle_jsonrpc(self, raw_request: str) -> str:
        """接收一行 JSON-RPC 2.0 請求字串，回傳一行 JSON-RPC 2.0 回應字串。"""
        req = json.loads(raw_request)
        req_id = req.get("id")
        method = req.get("method")
        params = req.get("params", {})

        # 1. Tools（Model-controlled）：對標上一課的 describe_all / execute
        if method == "tools/list":
            return self._ok(req_id, {"tools": list(self._tools.values())})

        if method == "tools/call":
            tool_name = params.get("name")
            arguments = params.get("arguments", {})
            if tool_name not in self._handlers:
                return self._error(req_id, code=-32601, message=f"Tool not found: {tool_name}")

            data = self._handlers[tool_name](arguments)
            return self._ok(
                req_id,
                {
                    "content": [{"type": "text", "text": json.dumps(data, ensure_ascii=False)}],
                    "isError": False,
                },
            )

        # 2. Resources（App-controlled）：唯讀上下文資料（依 URI 讀取）
        if method == "resources/list":
            return self._ok(req_id, {"resources": list(self._resources.values())})

        if method == "resources/read":
            uri = params.get("uri")
            if uri not in self._resource_readers:
                return self._error(req_id, code=-32002, message=f"Resource not found: {uri}")
            text = self._resource_readers[uri]()
            return self._ok(req_id, {"contents": [{"uri": uri, "mimeType": "text/plain", "text": text}]})

        # 3. Prompts（User-controlled）：預製互動模板
        if method == "prompts/list":
            return self._ok(req_id, {"prompts": list(self._prompts.values())})

        if method == "prompts/get":
            prompt_name = params.get("name")
            args = params.get("arguments", {})
            if prompt_name not in self._prompt_builders:
                return self._error(req_id, code=-32601, message=f"Prompt not found: {prompt_name}")
            return self._ok(req_id, {"messages": self._prompt_builders[prompt_name](args)})

        return self._error(req_id, code=-32601, message=f"Method not found: {method}")

    @staticmethod
    def _ok(req_id: Any, result: dict[str, Any]) -> str:
        return json.dumps({"jsonrpc": "2.0", "id": req_id, "result": result}, ensure_ascii=False)

    @staticmethod
    def _error(req_id: Any, code: int, message: str) -> str:
        return json.dumps(
            {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}},
            ensure_ascii=False,
        )


class MCPClient:
    """極簡 MCP Client：管理流水號 id，透過 Transport 函式發送 JSON-RPC 請求。"""

    def __init__(self, transport_send: Callable[[str], str]) -> None:
        self._send = transport_send
        self._next_id = 0

    def request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self._next_id += 1
        payload = {"jsonrpc": "2.0", "id": self._next_id, "method": method, "params": params or {}}
        raw_resp = self._send(json.dumps(payload, ensure_ascii=False))
        resp = json.loads(raw_resp)
        if "error" in resp:
            raise RuntimeError(f"MCP Error {resp['error']['code']}: {resp['error']['message']}")
        return resp["result"]


if __name__ == "__main__":
    server = MCPServer("order-ops-mcp")

    # 註冊 1 個 Tool（有副作用或主動查詢）
    server.register_tool(
        name="get_order",
        description="查詢訂單狀態",
        input_schema={"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]},
        handler=lambda args: {"order_id": args["order_id"], "status": "SHIPPED"},
    )

    # 註冊 1 個 Resource（唯讀上下文，無副作用）
    server.register_resource(
        uri="db://schema/orders",
        name="Orders Table Schema",
        description="訂單資料表欄位定義",
        reader=lambda: "CREATE TABLE orders (order_id TEXT PRIMARY KEY, status TEXT, amount INT);",
    )

    # 註冊 1 個 Prompt（給使用者點的模板）
    server.register_prompt(
        name="investigate_order",
        description="排查異常訂單的標準 SOP 提示詞",
        arguments=[{"name": "order_id", "required": True}],
        builder=lambda args: [
            {"role": "user", "content": f"請先讀取 db://schema/orders，再用 get_order 檢查 {args['order_id']}。"}
        ],
    )

    # 這裡直接把 server.handle_jsonrpc 當成 transport（實務上可換成 stdio pipe 或 HTTP POST）
    client = MCPClient(transport_send=server.handle_jsonrpc)

    print("1. [Tools] tools/list ->", [t["name"] for t in client.request("tools/list")["tools"]])
    print("2. [Tools] tools/call ->", client.request("tools/call", {"name": "get_order", "arguments": {"order_id": "ORD-101"}}))
    print("3. [Resources] resources/read ->", client.request("resources/read", {"uri": "db://schema/orders"})["contents"][0]["text"])
    print("4. [Prompts] prompts/get ->", client.request("prompts/get", {"name": "investigate_order", "arguments": {"order_id": "ORD-101"}}))

