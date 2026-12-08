# AI Agent 學習紀錄

- **教材來源**：[Agent2Agent (A2A)](https://github.com/a2aproject/A2A)、[ai-engineering-from-scratch (Phase 14–16)](https://github.com/rohitg00/ai-engineering-from-scratch)
- **學習策略**：先打穩單體 Agent 內部的狀態機、編排模式與 Context 記憶控管（Stage 01），再切入 A2A v1.0 跨 Agent 通訊協議、非同步長時任務與企業資安（Stage 02–04），最後結合 Phase 11–13 的 RAG 與 MCP 資產完成雙協議整合實戰（Stage 05）。
- **練習環境**：雲端 Linux VM（Python 3.12 + `uv`，純 CPU 驗證最小實作）。

---

## 進度總覽

| 日期 | Stage | 主題 | 狀態 | 練習檔案 | 核心備註 |
|---|---|---|---|---|---|
| 2026-12-07 | Stage 01 | Lesson 01: 可中斷狀態機與 Checkpointing | ✅ 完成 | `stage01_runtime_state/01_stateful_checkpoint_runtime.py` | `AgentState` 純 JSON 快照、Policy Gate 攔截、`WAITING_APPROVAL` 暫停釋放 Worker、`resume()` 核准／拒絕雙路徑 |
| 待續 | Stage 01 | Lesson 02: 編排模式選型（Workflow DAG vs. Agent Loop） | 🚧 待開始 | - | Chaining / Routing / Parallelization / Evaluator-Optimizer 與動態迴圈決策邊界 |
| 待續 | Stage 01 | Lesson 03: Context 預算與分層記憶 | 🚧 待開始 | - | Working Context 滾動壓縮（防塞爆視窗）與長期 Episodic / Semantic Memory 讀寫隔離 |
| 待續 | Stage 02 | A2A v1.0 核心規格與服務發現 | 🚧 待開始 | - | A2A vs. MCP 邊界、`/.well-known/agent-card.json`、`SendMessage`（`Message` vs. `Task` vs. `Artifact`） |
| 待續 | Stage 03 | Task 生命週期、SSE 串流與長時非同步 | 🚧 待開始 | - | `SUBMITTED → WORKING → INPUT_REQUIRED → COMPLETED` 多輪補件、`SendStreamingMessage`、Webhook 冪等重試 |
| 待續 | Stage 04 | 企業級資安、權限委派與可觀測性 | 🚧 待開始 | - | Agent Card JWS 驗簽（RFC 7515 / 8785）、OAuth 2.0 + PKCE / `AUTH_REQUIRED`、Hop/Cost 熔斷與 OTel Trace |
| 待續 | Stage 05 | MCP × A2A 雙協議整合實戰 | 🚧 待開始 | - | Orchestrator（A2A Client）+ RAG 專家（A2A Server + MCP Client）+ 審核執行 Agent |

---

## 詳細筆記

### 2026-12-07 — Stage 01 Lesson 01: 單體 Agent 可中斷狀態機與 Checkpointing
- **定位對照（單體微服務 vs. 跨服務協作）**：
  - **Agent Runtime**（單一服務內部狀態機與編排）→ **MCP**（往下接 DB / 工具的標準 Driver）→ **A2A**（水平跨黑盒 Agent 的通訊協議）。
  - 在與外部 Agent 連線之前，單一 Agent 本身必須先是可控、可持久化、可重入的狀態機，而非綁死在函式 Call Stack 裡的同步 `for` 迴圈。
- **可序列化快照與儲存策略（`AgentState` + `Checkpointer`）**：
  - **純資料邊界**：將 `thread_id`、`status`、`step_count`、`messages`、`pending_tool_call` 攤平為純 JSON 結構（禁放 DB Connection / Function Reference），`InMemoryCheckpointer` 刻意透過 `json.dumps / json.loads` 強制驗證可序列化與深拷貝隔離。
  - **外層覆蓋（Upsert）vs. 內層累加（Append）**：以 `thread_id` 為 Key 每次覆蓋最新快照（上線後接 Redis TTL 或 Postgres `JSONB`，就像一張存在 DB 裡的 Ticket），而 `messages` 陣列則隨輪次累加。若產線需要 Time Travel 除錯或稽核，才改用 `(thread_id, step_count)` 的 Append-only 歷史快照。
- **Interrupt 與 Resume 控制流**：
  - **Policy Gate 寫在後端**：高風險工具標記 `requires_approval=True`（不交給模型決定）。執行前先把 `assistant (tool_call)` 寫入 `messages`，攔截後切為 `WAITING_APPROVAL` 並存檔，立刻 `return` 釋放 Worker 執行緒（這也是後續 A2A `TASK_STATE_INPUT_REQUIRED` 的底層基礎）。
  - **喚醒與拒絕配對**：`resume()` 讀檔後先驗證狀態防重入（冪等），清空 `pending_tool_call`；若遭人工拒絕，不可直接拋 Exception 破壞對話歷史，必須補寫一筆 `{"ok": False, "error_type": "USER_REJECTED"}` 的 `role: "tool"` 訊息維持成對，讓模型產出合理收尾。