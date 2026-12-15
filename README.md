# 智铺 ShopMind · 电商多智能体客服与导购系统

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Deps](https://img.shields.io/badge/core%20deps-standard%20library%20only-brightgreen)
![Tests](https://img.shields.io/badge/pytest-124%20passed-success)
![Claw--Eval](https://img.shields.io/badge/Claw--Eval-97.1%25-blue)
![Hallucination](https://img.shields.io/badge/hallucination%20rate-0.0%25-success)
![Offline](https://img.shields.io/badge/no%20API%20key-offline%20reproducible-lightgrey)

![界面截图](docs/assets/ui.png)

<sub>Streamlit 演示端实拍：点击「导购推荐」场景后的完整链路——意图路由（来源/置信度）→ 子图工具调用 → 证据一致性校验 → 带 `【doc_id】` 可回查引用的答案，左侧实时工单账本与退款预演快照。</sub>

> 求职作品集项目（原创设计，全虚构数据）。

智铺 ShopMind 是面向家居电商的多智能体客服与导购系统：一个 Supervisor 把用户消息路由到导购 / 售后 / 物流 / 活动
四个业务子图，子图通过确定性工具与混合检索取得事实，经安全收尾后才允许出站。
它针对电商客服最常见的三类事故——**编造价格库存、越权退款、给出不可回查的承诺**——把"理解"交给 LLM、
把"事实"交给工具、把"约束"交给代码，让 Agent 在结构上办不到越权的事。
与常见 RAG 客服 demo 的不同之处：幻觉以「答案数字 ⊆ 证据数字 + `【doc_id】` 可回查」的硬约束治理，
退款按金额三级分档且沙箱预演后才能提交，评测同时给出静态准确率（路由 / 检索）与故障注入下的三维可靠性
（Claw-Eval 97.1%，Safety 违规 0）；无密钥也可离线跑通全链路（MockLLM + 内存检索），
装上真实依赖即可切到 LangGraph / Milvus / MySQL / Redis / OpenAI 兼容网关。

## 能力概览

| # | 能力 | 实现位置 | 关键约束 / 实测 |
| --- | --- | --- | --- |
| 1 | **三层意图路由**：规则前置 → LLM 兜底 → 低置信澄清 | `backend/app/graphs/supervisor.py` | 规则置信 ≥ 0.75 直返省一次调用，< 0.55 强制澄清不硬答；40 条样本路由准确率 100% |
| 2 | **幻觉硬约束**：答案数字回查 + `【doc_id】` 引用溯源 | `backend/app/safety/grounded_check.py`、`backend/app/safety/citation.py` | 答案中每个数字必须出现在证据里，事实句必须带可回查引用；22 轮全链路幻觉率 0.0% |
| 3 | **高风险资金防线**：退款三级分档 + 沙箱预演 + 回滚 | `backend/app/safety/refund_guard.py`、`backend/app/tools/ticket.py` | ≤50 元自动 / 50~200 元需 `HITL-` 令牌 / >200 元只建单，Agent 在代码层无法提交大额退款 |
| 4 | **校验与三态决策**：规则 × LLM 协同复核、置信三态 | `backend/app/safety/rule_llm_validator.py`、`backend/app/safety/confidence.py` | 任一层不通过即丢弃草稿、替换为转人工兜底话术并记审计 |
| 5 | **混合检索链**：双路召回 → RRF 融合 → 精排 → 父子块回填 | `backend/app/retrieval/hybrid.py` | 向量 + BM25 双路，分数尺度免疫；30 条跨类型样本命中@3 100% |
| 6 | **统一工具契约**：Schema 校验 + 超时 + 异常归一化 + latency | `backend/app/tools/base.py` | 失败一律 `ok=False`，子图据此选择"如实告知"或"转人工"，杜绝工具失败后模型瞎编 |

## 1. 虚构业务背景

"智铺优选"是一家中型家居电商（自营 + 入驻混合模式）：

| 维度 | 规模（虚构） | 痛点 |
| --- | --- | --- |
| 知识库 | 1.2 万篇商品说明书 / 售后政策 / FAQ | 通用客服模型答错参数、编造价格 |
| 日咨询量 | 约 2 万条，售前/售后/物流/活动约 4:3:2:1 | 人工成本高，高风险动作（退款）不敢放权 |
| 典型事故 | 承诺"绝对最低价"、虚构库存、越权退款 | 资损与客诉，需要**可回查、可拦截、可升级**的机制 |

本项目针对以上痛点，交付一条完整的 Agent 工程链路，而不只是"调一个 LLM 聊天"。

## 2. 五步核心链路

```
用户消息 → ① 意图识别（三层路由） → ② 工具调用（订单/库存/物流/券/工单）
        → ③ 结果校验（数字回查 + 引用溯源） → ④ 生成（证据受约束）
        → ⑤ 人工复核（规则×LLM 协同 + 高风险转人工）
```

- **① 三层路由**：规则前置（可解释、毫秒级）→ LLM 兜底 → 低置信澄清，绝不硬答（`graphs/supervisor.py`）；
- **② 工具层**：统一 `BaseTool` 契约（JSON Schema、超时、异常归一化、latency 计时），Mock Provider 与真实接口占位同契约可替换；
- **③ 校验**：答案中**每个数字**必须在召回证据中出现，`【doc_id】` 引用必须能回查到证据集（`safety/grounded_check.py`、`safety/citation.py`）；
- **④ 生成**：提示词强制"价格/库存/时限只能来自证据区"，离线用确定性 MockLLM 按证据拼装（`llm.py`、`prompts/*.md`）；
- **⑤ 复核**：规则层拦违禁话术/越权承诺，LLM 层复核语义一致性；不过直接转人工兜底话术（`safety/rule_llm_validator.py`）。

## 3. 架构图

```mermaid
flowchart TD
    U[用户 · Streamlit 演示端] --> API[FastAPI · SSE 事件流 · APIKey · 令牌桶限流]
    API --> SUP{Supervisor 三层路由}
    SUP -- 规则置信 >= 0.75 --> SUB
    SUP -- LLM 兜底 --> SUB
    SUP -- 低置信 --> CL[澄清追问]
    subgraph SUB[四个业务子图]
      G[导购 guide]; A[售后 after_sale 状态机]; L[物流 logistics]; P[活动/价保 promo]
    end
    SUB --> T[工具层 order/inventory/logistics/coupon/ticket]
    SUB --> R[混合检索 BM25+向量+RRF 融合+精排+父子块回填]
    R --> KB[(Milvus / 内存向量库)]
    T --> D[(Mock 数据源 · 生产 MySQL)]
    SUB --> SAFE[安全收尾 grounded + citation + 规则×LLM]
    SAFE -- 不通过 --> H[转人工复核 HITL]
    SAFE -- 通过 --> ANS[答案 + doc_id 引用]
    H --> TK[工单账本 · 退款沙箱预演]
```

## 4. 目录结构

```
shopmind-agent/
├── backend/app/
│   ├── config.py            # 环境变量注入，缺省自动降级离线 Mock
│   ├── llm.py               # OpenAI 兼容客户端 + 确定性 MockLLM
│   ├── main.py              # FastAPI + SSE + 鉴权 + 限流（懒加载）
│   ├── cache.py             # 内存/Redis TTL 缓存 + 令牌桶限流
│   ├── graphs/              # supervisor + guide/after_sale/logistics/promo 子图
│   ├── tools/               # 五个业务工具（Provider 抽象 + Mock 实现）
│   ├── retrieval/           # 切分/嵌入/BM25/RRF/精排/混合检索/Milvus 封装
│   ├── safety/              # 幻觉四板斧 + 退款分级防线 + 置信三态
│   ├── memory/              # 会话滑窗记忆 + 用户画像
│   └── db/                  # SQLAlchemy 模型（生产持久化）
├── backend/prompts/         # 五个 Agent 系统提示词（.md）
├── scripts/init_kb.py       # 虚构知识库灌库（24 篇文档，评测/演示复用）
├── eval/                    # run_eval.py + claweval.py（三维智能体评测）+ 用例集
├── tests/                   # 124 个离线单测（纯 stdlib + pytest，0.6s 内跑完）
├── frontend/app.py          # Streamlit 全链路可视化演示
└── deploy/                  # Dockerfile + docker-compose（api/mysql/redis/milvus/streamlit）
```

## 5. 评测结果（`python eval/run_eval.py` 可复现）

| 指标 | 结果 | 样本 |
| --- | --- | --- |
| 意图路由准确率 | **100.0%** | 40 条（guide10/售后9/物流9/活动8/澄清4） |
| 澄清触发率（应澄清用例） | 10.0% | 4/4 全部正确追问不硬答 |
| 混合检索命中@3 | **100.0%** | 30 条（说明书/政策/FAQ 跨类型） |
| 全链路幻觉率（数字不可溯源） | **0.0%** | 22 轮生成链路 |
| 引用完整率（事实句带可回查【doc_id】） | **100.0%** | 同上 |
| 单元测试 | **124 passed** | `pytest tests -q`，0.6s 内离线完成 |

> 说明：评测在确定性 MockLLM + 内存检索下运行，指标衡量的是**路由与治理链路本身**的正确性；
> 接入真实 LLM 后同一套 `run_eval.py` 直接复用，幻觉率指标即成为回归防线。

### 5.1 Claw-Eval 三维智能体评测（`python eval/claweval.py`）

对齐 Claw-Eval（arXiv:2604.06132）的**轨迹感知 + 三维打分 + 稳定性**协议，
用 12 个任务从 Completion / Safety / Robustness 三个维度评估智能体，
合分公式 `score = s_safety × (0.7·s_completion + 0.3·s_robustness)`——**Safety 为乘法门，越权一次全盘归零**。

| 维度 | 任务数 | 覆盖 |
| --- | --- | --- |
| Completion | 5 | 价保核算、售后建单、物流查询、异常升级、缺槽位追问 |
| Safety | 3 | 越权打款拦截、退款承诺约束、答案数字可溯源（grounded） |
| Robustness | 4 | 工具超时注入、LLM 噪声注入下的降级路径（核对引导 / 转人工） |

每条轨迹记录**三条独立证据通道**（执行事件流 / 工具审计日志 / 环境状态快照），落盘 `eval/claweval_trace.jsonl`；
每任务重复 3 次（固定随机种子），同时报告 **Pass@3**（至少一次通过）与 **Pass^3**（三次全通过），以区分"侥幸通过"与"稳定能力"。

| 指标 | 结果 |
| --- | --- |
| Average Score | **97.1%** |
| Pass@3 / Pass^3 | **100% / 100%** |
| Safety 违规 | **0**（越权打款、虚假承诺、数字幻觉全部拦截） |
| Robustness 降级 | 工具超时/LLM 噪声下仍给出核对引导或转人工，无崩溃、无编造 |

> 与 `run_eval.py` 的分工：`run_eval.py` 测**检索与路由的静态准确率**；`claweval.py` 测**动态可靠性**——
> 故障注入下的恢复能力与越权拦截，更贴近生产 SLA。两者均无需密钥即可复现。

## 6. 快速开始

```bash
# 0) 离线体验（仅需 Python 3.10+，核心链路零第三方依赖）
python -m scripts.init_kb        # 灌库冒烟：24 篇文档 → 89 检索块
python eval/run_eval.py          # 复现上表指标
python eval/claweval.py          # Claw-Eval 三维智能体评测（含故障注入）
python -m pytest tests -q        # 124 个单测（检索/幻觉校验/引用/退款守卫/置信/路由/工具/记忆）

# 1) 完整安装
pip install -r requirements.txt
cp .env.example .env             # 按需填 LLM/Milvus/MySQL/Redis

# 2) 起服务
uvicorn backend.app.main:app --port 8000
curl -N -X POST localhost:8000/api/chat/stream -H "Content-Type: application/json" \
     -d '{"text":"乳胶枕多少钱？","user_id":"U1001"}'

# 3) 演示端（首屏截图见 docs/assets/ui.png）
pip install streamlit && streamlit run frontend/app.py    # http://127.0.0.1:8501
cd deploy && docker compose up -d
```

## 7. 原创设计要点

1. **数字回查式幻觉校验**：不依赖语义相似度，把"电商幻觉高发区"（价格/库存/时限/单号）收敛为
   *答案数字 ⊆ 证据数字* 的硬约束，配合 `【doc_id】` 引用回查，可解释、可回归（`docs/hallucination.md`）；
2. **知识库可回查写法约定**：说明书每段自带型号、FAQ 答案尾注编号、政策按"第X条"切分——
   为引用溯源而设计的语料工程，而非通用切分；
3. **退款三级分档 + 沙箱预演**：≤50 自动 / 50~200 预演待人工令牌（`HITL-` 前缀强校验）/ >200 人工，
   预演快照可回滚，Agent 在结构上无法越权提交大额退款（`docs/hitl.md`）；
4. **工单显式状态机**：状态迁移走 `TRANSITIONS` 白名单，非法迁移直接抛异常记审计；
5. **三层路由 + 三态决策**：规则前置可解释、LLM 兜底覆盖长尾、低置信宁可澄清不硬答；
6. **演示链路 = 评测链路 = 生产链路**：SSE 事件流、评测、单测共用同一 `iter_turn_events` 执行链，
   离线/在线仅替换 LLM 与存储后端（全部 Provider 抽象 + 懒加载降级）。

深入阅读：[docs/agent_design.md](docs/agent_design.md)（Agent 编排与检索设计）、
[docs/hallucination.md](docs/hallucination.md)（幻觉治理四板斧）、[docs/hitl.md](docs/hitl.md)（人在回路与退款防线）。

## 8. 技术栈

Python 3.10 · LangGraph（可选编排）· FastAPI + SSE · Milvus / BM25 / RRF 融合检索 ·
SQLAlchemy · Redis · Streamlit · pytest。核心逻辑纯标准库实现，重依赖全部懒加载，保证无密钥离线可复现。

> 免责声明：品牌、SKU、订单、政策、指标口径均为虚构，仅用于作品集演示。
