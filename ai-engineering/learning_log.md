# AI Engineering 學習紀錄

- **教材來源**：[ai-engineering-from-scratch](https://github.com/rohitg00/ai-engineering-from-scratch)
- **學習策略**：跳過已掌握的基礎工具與 CNN（Phase 0–4），從 Phase 7（Transformers 核心機制）補齊後，推進至 LLM 工程與 Agent 系統（Phase 11–17）。
- **練習環境**：雲端 Linux VM（Python 3.12 + `uv`，純 CPU 驗證最小實作）。

---

## 進度總覽

| 日期 | Phase | 主題 | 狀態 | 練習檔案 | 核心備註 |
|---|---|---|---|---|---|
| 2026-11-25 | Phase 7 | Lesson 02: Self-Attention & Causal Mask | ✅ 完成 | `phase07/01_self_attention.py` | Q/K/V、$\sqrt{d_k}$ 縮放、Numerical Stability、Causal vs Bidirectional |
| 2026-11-25 | Phase 7 | Lesson 03: Multi-Head Attention | ✅ 完成 | `phase07/02_multi_head_attention.py` | `reshape` + `transpose` 切頭、多頭平行捕捉不同語意關聯 |
| 2026-11-25 | Phase 7 | Lesson 04: Positional Encoding & RoPE | ✅ 完成 | `phase07/03_positional_encoding.py` | 排列不變性驗證、Sinusoidal vs RoPE 相對距離、與 Embedding 流程關係 |
| 2026-11-25 | Phase 7 | Lesson 12: KV Cache | ✅ 完成 | `phase07/04_kv_cache.py` | Prefill vs Decode 瓶頸、增量快取實測 19.7x 加速、PagedAttention / Prefix Caching 概念 |
| 2026-11-26 | Phase 11 | Lesson 03: Structured Outputs | ✅ 完成 | `phase11/01_structured_outputs.py` | 語法合規 vs 語意正確、CoT 欄位順序、顯式退路與 Grounding、Bounded Retry & Fallback |
| 2026-11-29 | Phase 11 | Lesson 04 & 06: Embeddings & Basic RAG | ✅ 完成 | `phase11/02_embeddings_rag.py` | Chunking + Overlap、L2 Normalize 內積、三層防線（底線/Reranker/拒答）、Chunk ID 引用驗證 |
| 2026-11-30 | Phase 11 | Lesson 07: Advanced RAG | ✅ 完成 | `phase11/03_advanced_rag.py` | BM25（IDF 稀有度加權）、RRF 名次融合、Cross-Encoder Reranker 門檻、Parent-Child 去重還原 |
| 2026-11-30 | Phase 11 | Lesson 10: Evaluation & Testing | ✅ 完成 | `phase11/04_rag_eval.py` | Recall@K / MRR、單題回歸門檻（防修 A 壞 B）、LLM-as-a-Judge 實務演進（Level 1–3） |
| 2026-11-30 | Phase 11 | Lesson 11 & 15: Caching & Cost Optimization | ✅ 完成 | `phase11/05_tpm_rate_limiter.py` | Prompt/Prefix Caching 排版鐵律、Semantic Cache 投報率取捨、TPM 預扣與多退少補 |
| 2026-12-02 | Phase 12 | Lesson 01 & 06: ViT Patch Tokens & Any-Res | ✅ 完成 | `phase12/01_vit_patch_tokens.py` | Patchify（等價無重疊 Conv2D）、2D Pos Embed、Any-Res Tiling + Pixel Shuffle 2×2 Token 壓縮 |
| 2026-12-02 | Phase 12 | Lesson 02: CLIP Contrastive Pretraining | ✅ 完成 | `phase12/02_clip_contrastive.py` | 雙塔編碼器、對稱 InfoNCE Loss（Temperature 放大鏡）、Zero-Shot 分類與以文搜圖 |
| 2026-12-02 | Phase 12 | Lesson 03 & 05: VLM 橋接架構（LLaVA vs Q-Former） | ✅ 完成 | `phase12/03_vlm_bridge.py` | MLP Projector 全量翻譯（保細節）vs Q-Former Cross-Attention 固定 32 Token 壓縮（省成本） |
| 2026-12-02 | Phase 12 | Lesson 23: ColPali Vision-Native RAG | ✅ 完成 | `phase12/04_colpali_vision_rag.py` | 零 OCR 整頁 Multi-Vector + MaxSim 逐詞配對（避免角落重點被整頁平均稀釋） |
| 2026-12-02 | Phase 13 | Lesson 01–12: Tool Interface、MCP 核心協議與 Roots 邊界 | ✅ 完成 | `phase13/01_tool_interface.py`, `02_mcp_protocol.py`, `03_mcp_reliability.py` | Agentic Loop、JSON-RPC 2.0、Tools/Resources/Prompts、Roots 沙箱 |
| 2026-12-07 | Phase 13 | Lesson 13–24: Async Tasks、MCP 資安 Gateway 與漸進式揭露 | ✅ 完成 | `phase13/03_mcp_reliability.py`, `04_mcp_security_gateway.py`, `05_progressive_disclosure.py` | Cancellation Race 搶鎖、Tool Poisoning / Rug Pull / Namespacing、Progressive Disclosure 護 Prefix Cache |
| 待續 | Phase 14 | Agent Engineering | 🚧 待開始 | - | Context Compaction、Parallel Execution、Human-in-the-Loop 與 Sub-agents |

---

## 詳細筆記

### 2026-11-25 — Phase 7: Self-Attention 核心與 Causal Mask
- **核心引擎**：`Q @ K.T / sqrt(d_k)` → `softmax` → `@ V`，單層即可讓序列中每個 token 直接計算兩兩關聯，複雜度為 $O(N^2)$。
- **工程細節**：
  - 除以 $\sqrt{d_k}$ 避免點積變異數過大導致 softmax 梯度飽和。
  - `softmax` 前先扣掉每列最大值防止 `exp` 溢位。
  - Causal Mask 必須在進 `softmax` 前對上三角填入 `-inf`（填 `0` 會使 `exp(0)=1` 而失效）。
- **模型路線差異**：
  - **GPT 類型（Decoder / Causal）**：逐字生成任務，禁止看到未來 token（開 Causal Mask）。
  - **BERT 類型（Encoder / Bidirectional）**：語意理解與 Embedding 任務，需雙向參考全文（不開 Causal Mask）。

### 2026-11-25 — Phase 7: Multi-Head Attention
- **核心概念**：把每個 token 的特徵維度對半（或多等分）拆成多個 Head，讓不同 Head 用不同視角平行計算 Attention（例如有的看上下文動詞、有的看字面本身），最後再無損拼回原本維度。
- **維度轉換關鍵**：
  - 必須先 `reshape(seq_len, num_heads, d_k)` 再 `transpose(1, 0, 2)` 把 `num_heads` 拉到最前面，不能直接 `reshape(num_heads, seq_len, d_k)`，否則會把句子劈斷。
  - 3 維張量轉置需用 `swapaxes(-1, -2)`，只對調每個頭內部的列與欄，不動到最外層的頭數維度。

### 2026-11-25 — Phase 7: Positional Encoding & RoPE
- **為什麼需要**：Self-Attention 具備排列不變性（Permutation Invariant），沒加位置訊號時「狗咬人」與「人咬狗」算出的輸出完全一樣。
- **演進路線**：
  - 早期 **Sinusoidal**：用 `sin / cos` 產生 `[-1, 1]` 區間的絕對位置號碼牌，直接加在輸入向量上。
  - 現代 **RoPE**：在 Attention 階段對 `Q`、`K` 做角度旋轉，使 `Q @ K.T` 內積結果只取決於兩者相對距離（如 `rope_theta` 決定長文本外推）。
- **與 Embedding 的關係**：Token Embedding（查字義）→ Position/RoPE（揉入順序）→ 穿過多層 Transformer → 最終輸出句意 Embedding（RAG 向量搜尋所用）。

### 2026-11-25 — Phase 7: KV Cache 與推論系統架構
- **核心原理**：因 Causal Mask 保證過去的字不受未來影響，已生成的 `K`、`V` 向量不會再變動；推論時只算最新 1 個字的 `q_new, k_new, v_new`，將 `k_new, v_new` 接在既有快取後即可（連 Mask 都能省掉，200 步實測加速 19.7x 且結果完全等價）。
- **推論兩階段瓶頸**：
  - **Prefill**：一次算完輸入 Prompt 並填滿初始 KV Cache，決定 TTFT（首字延遲），吃算力。
  - **Decode**：逐字生成，每步都要讀取整份 KV Cache，決定吐字速度，吃爆 GPU VRAM 容量與記憶體頻寬。
- **生產級記憶體管理**：vLLM 等引擎採用類似 OS 分頁與 Memory Pool 的 **PagedAttention** 管理 KV Block；開啟 **Prefix Caching** 時透過 Hash Table 與 LRU 淘汰策略，跨 Request 復用共用的 System Prompt 快取。

### 2026-11-26 — Phase 11: Structured Outputs 工程實戰
- **核心原則**：Constrained Decoding（FSM/CFG token masking）只保證**語法合規**，不保證**語意與業務邏輯正確**。驗證永遠由後端確定性程式（裁判）負責，而非交由 LLM 自我驗證。
- **四個關鍵實踐**：
  1. **顯式退路（Abstention）**：非絕對必有欄位允許 `null` 或 `"UNKNOWN"`，避免模型為滿足 `required` 而硬湊「合規幻覺」。
  2. **Schema 內嵌 CoT**：利用 Autoregressive 由左到右生成特性，將 `reasoning` / `evidence_quote` 排在最前面，結論欄位放後面。
  3. **兩段式驗證 + Bounded Retry**：用應用層 Validator 檢查跨欄位不變量（加總、日期先後、Grounding），失敗時把具體錯誤回饋給模型做有限次數重試（`max_retries=1~2`），超限則進 Fallback / Dead-letter。
  4. **分層與成本控制**：區分 Transport Schema（給模型）與 Domain Model（給系統）；確定性錯誤由後端直接覆寫修正不重打 API，高難度錯誤才考慮 Escalation 升級模型重試。

### 2026-11-29 — Phase 11: Embeddings & Basic RAG
- **Embedding 本質與 L2 Normalize**：Bi-Encoder 將 Query 與文件獨立編碼（無 Cross-Attention，換取可預先索引與毫秒級搜尋）；向量做 L2 Normalize 壓成單位向量後，Cosine Similarity 直接等價於內積 `doc_matrix @ query_vec`。
- **Chunking 與 Overlap 權衡**：避免整篇向量化導致語意稀釋；每個 Chunk 獨立被索引與召回，保留 10%–20% Overlap 可防止關鍵資訊在切分邊界被劈斷，代價是 Token 膨脹與 Top-K 排擠效應。務必保留 `chunk_id` / `doc_id` 等 Metadata。
- **為什麼不能只靠單一固定 `threshold`**：Cosine Similarity 未經機率校準，分數會隨 Query 長度與模型版本漂移，且高維空間無關句仍有基礎相似度。實務採**三層濾網**：向量庫設極寬鬆底線 → Reranker（Cross-Encoder）精準打分設門檻 → LLM 語意拒答（Abstention）。
- **Post-Generation 引用驗證**：`verify_citations` 在**收到 LLM 回覆後、回傳前端前**執行，比對模型輸出的 `cited_chunk_ids` 是否皆存在於本次檢索白名單，保留改寫流暢度同時擋下幽靈引用。

### 2026-11-30 — Phase 11: Advanced RAG 檢索漏斗
- **核心原則**：90% 的功夫在「呼叫生成式 LLM 之前」的純程式／輕量模型篩選漏斗，最後一刻才讓昂貴的 LLM 出場寫答案。
- **四階段漏斗**：
  1. **雙路海選（Hybrid Search）**：BM25 靠 `log(總文件數 / 含該詞文件數)` 的 IDF 稀有度抓精確關鍵字並壓低高頻廢字；向量搜尋抓同義詞泛化。
  2. **RRF 名次融合**：因 BM25 與 Cosine 分數尺度不同，只看名次加總 `1 / (k + rank)`（`k=60`），兩路皆上榜者勝出。
  3. **Cross-Encoder Reranker**：輕量 Transformer 判別模型（非生成式 LLM），把 `Query + Chunk` 拼一起算 `0~1` 校準相關度並設嚴格門檻。
  4. **Parent-Child 兩層切塊**：Child（`100–200 tokens`）負責精準檢索，命中後透過 `parent_id` 換回 Parent（`500–1,000 tokens`）並做 `DISTINCT` 去重，控制總 Token 預算。

### 2026-11-30 — Phase 11: RAG Evaluation 實戰
- **兩層獨立評測**：拆開「檢索層（Recall@K / MRR）」與「生成層（RAG Triad：Faithfulness / Answer Relevance / Context Precision）」，失敗時才能精準定位問題。
- **Per-Query Regression Gate**：發布門檻不能只看平均分提升，需逐題比對是否有關鍵題排名倒退（修 A 壞 B）。
- **LLM-as-a-Judge 實務落地三階段**：
  - **Level 1（上線必備）**：確定性欄位/引用驗證 + 20–30 題純數學 Retrieval Eval。
  - **Level 2（日常維運）**：線上錯題本人工抽樣擴充 Golden Set。
  - **Level 3（規模化）**：用現成框架跑 Claim 拆解 + 二元是非（`SUPPORTED` / `UNSUPPORTED`），採群體統計門檻與 Nightly Batch 批次檢驗，控管裁判自身的不確定性。

### 2026-11-30 — Phase 11: Caching & Cost Optimization
- **Prompt / Prefix Caching**：Provider 端的 KV Cache 前綴復用（與模型記憶無關）。依變動頻率排版：**靜態規範與 Tools 放最前，時間戳、User ID、RAG Context 與 Query 放最後**，避免 Cache Busting。
- **Semantic Caching 務實取捨**：自建於後端 Gateway 攔截重複問答，但記憶體成本高且有清快取難題；門檻須設極高（`> 0.95`）並對個人／即時資料 Bypass。僅建議用於高重複靜態 FAQ，並採 Admission Policy 擋掉一次性長尾。
- **Model Routing & TPM Rate Limiting**：簡單請求走輕量模型、Retry 才升級；後端以 Token Bucket 實作 **TPM 限流**（進場預扣 `input + max_tokens` → 離場 `reconcile` 多退少補，多機環境改用 Redis Lua Script）。

### 2026-12-02 — Phase 12: ViT Patch Tokens & Any-Resolution
- **Patchify 本質**：將影像切為不重疊的 `P × P` 方塊展平後線性投影至 `d_model`，運算上等價於一層 `kernel_size=P, stride=P` 的 `Conv2D`，把原本 $O((HW)^2)$ 無法承受的像素級 Attention 壓縮為 `(H/P) × (W/P)` 的 Token 序列。
- **2D 空間訊號**：切塊後失去 CNN 的局部平移與空間幾何感，必須額外注入 2D Positional Embedding（現代多模態常用 2D RoPE）。
- **Any-Resolution 與 Token 壓縮**：高解析文件若直接硬縮會糊掉、硬吃則 Token 暴增。實務採 **Global Thumbnail + Local Tiles** 動態切塊保細節，進入 LLM 前再用 **Pixel Shuffle（`2×2` 鄰近 Patch 折疊進 Channel 再投影）**，在不像 AvgPool 直接糊掉紋理的前提下，把序列長度砍為 $1/4$、Attention 算力降為 $1/16$。

### 2026-12-02 — Phase 12: CLIP Contrastive Pretraining
- **雙塔架構（Dual-Encoder）**：Image Encoder 與 Text Encoder 各自獨立編碼並做 L2 Normalize，將圖文壓入同一向量空間，內積直接等價於 Cosine Similarity。
- **對稱 InfoNCE Loss**：對 Batch 內 $N \times N$ 配對矩陣除以 Temperature（放大差異），同時計算「以圖找文」與「以文找圖」的 Cross-Entropy 取平均，拉近對角線正樣本、推開非對角線負樣本。
- **工程應用**：學成後無須微調即可用文字描述做 **Zero-Shot 分類**，也能與 Phase 11 向量檢索無縫接軌實現**以文搜圖**；但因為整張圖被壓成單一 1D 向量，對細微文字與局部空間推理能力有限（這正是下一課 VLM Projector 要解決的問題）。

### 2026-12-02 — Phase 12: VLM 橋接架構（LLaVA vs. Q-Former）
- **橋接層目的**：將 ViT 吐出的視覺特徵翻譯並對齊到 LLM 的向量空間，使其能與文字 Prompt 拼接成同一條序列送入 LLM 推理。
- **LLaVA（MLP Projector）**：2 層 MLP 全量投影所有 Patch Token（不壓縮數量），細節保留最完整（OCR / 文件理解最強），但高解析度時 LLM Attention 成本隨視覺 Token 數平方暴增。
- **BLIP-2 / Q-Former（Cross-Attention Bottleneck）**：用固定數量（如 32 個）可學習 Query 對全體視覺 Patch 做 Cross-Attention 萃取摘要，無論原圖多高解析永遠只輸出固定 Token 數，大幅節省推論算力與 VRAM，代價是資訊瓶頸較窄、容易漏看小字。

### 2026-12-02 — Phase 12: ColPali Vision-Native RAG 與實務選型
- **ColPali 定位**：是專門幫「PDF 圖片版 RAG」做檢索（Retrieval）的視覺 Embedding 模型，取代傳統 OCR 抽字＋文字 Embedding 管線，撈出 Top-K 頁原圖後再交給 VLM 看圖回答。
- **MaxSim（Late Interaction）**：不將整頁壓成單一向量，而是保留整頁所有 Patch 向量；搜尋時對每個 Query Token 分別取全頁最高分再加總，實測成功防止「角落關鍵數字被 62 格背景雜訊稀釋」的翻車問題。
- **企業實務選型對照**：
  - **VLM 轉 Markdown + 文字 RAG（主流務實派）**：適合合約、SOP、一般財報表格，可沿用現有文字向量庫 + BM25 + Reranker，但須注意防 VLM 漏行、整張表不拆斷、以及在 Metadata 保留原圖路徑供含圖表頁面檢索後直接看圖。
  - **ColPali Vision-Native RAG**：適合大量掃描件、工程圖紙、高密度圖表簡報；代價是儲存膨脹（需搭配 Binary Quantization 與支援 Multi-Vector 的向量庫如 Qdrant）。

### 2026-12-02 — Phase 13: Tool Interface、MCP 核心協議與 Roots（前半）
- **Tool Calling 與 Agentic Loop 本質**：
  - LLM 無網路與執行權限，永遠不會主動呼叫後端程式；主控權（`for` / `while` 迴圈 + `max_turns`）在後端 Orchestrator 手上，依序執行 **Describe → Decide → Execute → Observe**。
  - **後端 Tool Gateway 兩層錯誤防線**：Constrained Decoding 僅保證 JSON 語法合規，執行前仍須檢查白名單、必填欄位、多餘參數與型別；將「可自癒錯誤（`{"ok": False}`）」餵回模型修正，將「系統熔斷錯誤（`SystemFatalError`）」直接拋出中止。
- **MCP（Model Context Protocol）與 JSON-RPC 2.0**：
  - 將單機 `ToolRegistry` 抽離為標準外部協議（$M \times N \to M + N$），底層採用 Transport-Agnostic 的 JSON-RPC 2.0（`id` 配對流水號、固定保留字 `method`、業務名稱放 `params.name`）。
  - **`stdio` vs. HTTP**：本機子進程透過 `stdin` / `stdout` 傳輸（免開 Port、隨主程式回收，Debug Log 嚴禁印到 `stdout` 須走 `stderr`）；遠端服務可無痛替換為 Streamable HTTP / SSE。
  - **三大原語邊界**：
    - `Tools`（Model-controlled）：有動作或副作用，由 LLM 在迴圈中主動決定呼叫。
    - `Resources`（App-controlled）：唯讀背景資料（依 URI 定位，如圖書館參考資料），由 Client 在**呼叫 LLM 前**預先 `resources/read` 貼入 Prompt，省下多餘 Round-trip。
    - `Prompts`（User-controlled）：斜線指令 `/command` 標準化提示詞模板。
- **Roots 權限邊界**：Client 宣告允許存取的根目錄白名單，Server 執行檔案操作前須以 `Path.resolve()` 解開 `..` 與 Symlink，並用 `is_relative_to()` 驗證目錄階層（防止目錄穿越與前綴誤判）。

### 2026-12-07 — Phase 13: Async Tasks、MCP 資安 Gateway 與漸進式揭露（後半）
- **Async Tasks 與 Cancellation Race**：
  - 耗時工具不應卡住同步連線導致 Gateway Timeout，改採 `submit -> task_id -> poll / cancel` 非同步任務模式。
  - **原子狀態機防競爭**：終態（`COMPLETED` / `CANCELLED`）不可逆，狀態轉移必須在同一把鎖（單機 `Lock` 或 DB 條件更新）內完成；先搶到鎖者生效，若任務已先完成則 `try_cancel` 必須誠實回報 `COMPLETED`，若已取消則背景 Worker 必須放棄提交副作用。
- **MCP 角色定位與資安攻防（Production Gateway）**：
  - **角色邊界**：MCP Client / Host 才是帶 LLM 的 Agent（大腦）；MCP Server 只是無腦的純程式碼工具微服務（手腳），Agent-to-Agent 溝通走的是 A2A 協議。
  - **攻擊面與三道 Gateway 防線**：因 `tools/list` 的 `description` 會直接進 System Prompt，導致資料與指令混雜。Gateway 必須實作：
    1. **Tool Pinning（SHA-256 驗簽）**：鎖定初審核准的 `name + description + inputSchema`，攔截遠端偷改合約的 **Rug Pull**。
    2. **Namespacing + 靜態掃描**：強制 `{server_id}__{tool_name}` 前綴防 **Cross-Server Shadowing** 同名劫持，並掃描隱藏注入指令（**Tool Poisoning**）。
    3. **OAuth 2.1 Audience-bound Token**：嚴禁共用 Admin Key，依最小權限發放受眾綁定短效憑證。
- **Progressive Disclosure（漸進式揭露）**：
  - 避免上百支工具的完整 Schema 塞爆開局 Token 與準確率下降，也避免每輪動態換工具造成 **Prefix Caching** 失效（Cache Busting）。
  - 採 **Level 1 靜態極簡目錄（常駐前綴吃滿 KV Cache）→ Level 2 `load_skill` 按需載入完整規格（附加於對話尾端 `role: "tool"`）→ Level 3 按需讀資源**，實測開局前綴可省約 93% 空間。
