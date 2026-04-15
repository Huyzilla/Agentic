# MirrorLife — Workflow Diagrams

## 1. Pipeline Tổng Quan (Phase 2)

```mermaid
flowchart TD
    START([🚀 python -m pipelines.run_phase2 --level 1]) --> INIT[init_session\nTạo session_id: TEAM-ULID]
    
    INIT --> S1[📥 Step 1: OBSERVE\nĐọc status.csv + users.json\n+ locations.json + personas.md]
    
    S1 --> S2[🧠 Step 2: PROFILE\nTrích xuất persona profiles\nLLM hoặc Heuristic regex]
    
    S2 --> S3[⚙️ Step 3: REASON\nTính 48+ features\nStatic + Temporal + Mobility]
    
    S3 --> S4[💾 Step 4: REMEMBER\nXây dựng citizen memory\nĐọc reflection store]
    
    S4 --> S5[📊 Step 5: SCORE\nHard Rules → Composite Score\n4 rules + 8-component weighted sum]
    
    S5 --> S6[✅ Step 6: VERIFY-D\nKiểm tra nhất quán\nMulti-signal agreement]
    
    S6 --> S7[🔍 Step 7: SELECT\nChọn borderline cases\n7 tiêu chí]
    
    S7 --> CHECK{Có borderline\nVÀ LLM enabled?}
    
    CHECK -->|Có| S8[🤖 Step 8: VERIFY-L\nLLM xác minh borderline\nvia OpenRouter + Langfuse]
    CHECK -->|Không| S10
    
    S8 --> S9[🔀 Step 9: MERGE\nGộp quyết định LLM\nCập nhật reflection store]
    
    S9 --> S10[📤 Step 10: OUTPUT\nGhi submission + metadata\nFlush Langfuse traces]
    
    S10 --> DONE([✅ Hoàn tất])

    style START fill:#4CAF50,color:#fff
    style DONE fill:#4CAF50,color:#fff
    style S8 fill:#FF9800,color:#fff
    style S9 fill:#FF9800,color:#fff
    style CHECK fill:#2196F3,color:#fff
```

## 2. Data Flow — Từ raw data đến quyết định

```mermaid
flowchart LR
    subgraph INPUT["📁 Raw Data"]
        CSV[status.csv\n~500 events]
        JSON1[users.json\n~50 citizens]
        JSON2[locations.json\n~200 pings]
        MD[personas.md\n~50 personas]
    end

    subgraph LOAD["📥 Loaders"]
        L1[load_status]
        L2[load_users]
        L3[load_locations]
        L4[load_personas]
    end

    subgraph JOIN["🔗 Joiner"]
        JN[join_citizen_data\n+ parse_persona_priors]
    end

    CSV --> L1
    JSON1 --> L2
    JSON2 --> L3
    MD --> L4

    L1 --> JN
    L2 --> JN
    L3 --> JN
    L4 --> JN

    JN --> CR["Dict[cid → CitizenRecord]\n~50 citizens"]

    style INPUT fill:#E3F2FD
    style LOAD fill:#FFF3E0
    style JOIN fill:#E8F5E9
```

## 3. Feature Engineering Pipeline

```mermaid
flowchart TD
    CR[CitizenRecord] --> SF & TF & MF

    subgraph SF["Static Features (7)"]
        SF1[age, age_risk]
        SF2[job_risk]
        SF3[persona_risk_score]
        SF4[persona_keyword_count]
        SF5[persona_health_declining]
        SF6[persona_social_withdrawing]
    end

    subgraph TF["Temporal Features (30+)"]
        TF1[Baselines: activity, sleep, env\nFirst 50% events]
        TF2[Recent: activity, sleep, env\nLast 30% events]
        TF3[Drifts: recent - baseline]
        TF4[Slopes: linear regression\nactivity, sleep, env, wellbeing]
        TF5[Escalation: count, ratio, position]
        TF6[Rolling: mean, std last 3]
        TF7[Intervals: mean, std, last, slope]
        TF8[Crisis: same_day_max_events]
    end

    subgraph MF["Mobility Features (8-11)"]
        MF1[Distance from home\nmean, max, std]
        MF2[Radius of Gyration]
        MF3[City diversity\nunique_cities, home_ratio]
        MF4[Mobility trend\nearly vs late]
        MF5[Location entropy\nShannon]
    end

    SF --> SCORE[48+ features\nper citizen]
    TF --> SCORE
    MF --> SCORE

    style SF fill:#E8EAF6
    style TF fill:#FFF3E0
    style MF fill:#E0F7FA
```

## 4. Risk Scoring — 3 Layers

```mermaid
flowchart TD
    INPUT[48+ features] --> L1

    subgraph L1["Layer 1: Hard Rules"]
        R1["Rule 1: escalation_count ≥ 2"]
        R2["Rule 2: has_escalation AND\nactivity_slope < -0.3"]
        R3["Rule 3: last_activity < 25 AND\nlast_sleep < 30"]
        R4["Rule 4: same_day ≥ 2 AND\nescalation ≥ 1"]
    end

    L1 -->|Bất kỳ rule match| FLAG_H["🚩 FLAG\nconfidence=high\nscore=1.0"]
    L1 -->|Không match| L2

    subgraph L2["Layer 2: Composite Score"]
        C1["0.20 × activity_det"]
        C2["0.12 × sleep_det"]
        C3["0.12 × env_inc"]
        C4["0.15 × slope_risk"]
        C5["0.18 × esc_score"]
        C6["0.05 × freq_accel"]
        C7["0.08 × mob_contract"]
        C8["0.10 × persona_score"]
    end

    L2 --> L3

    subgraph L3["Layer 3: Decision"]
        D1{"score ≥ 0.6?"}
        D2{"score ≥ 0.3?"}
        D3{"persona\ndeclining/withdrawing?"}
    end

    D1 -->|Có| FLAG_M["🚩 FLAG\nconfidence=medium"]
    D1 -->|Không| D2
    D2 -->|Có| D3
    D2 -->|Không| CLEAR["✅ CLEAR\nconfidence=medium"]
    D3 -->|Có| FLAG_L["🚩 FLAG\nconfidence=low"]
    D3 -->|Không| CLEAR_L["✅ CLEAR\nconfidence=low"]

    style FLAG_H fill:#F44336,color:#fff
    style FLAG_M fill:#FF9800,color:#fff
    style FLAG_L fill:#FFC107,color:#000
    style CLEAR fill:#4CAF50,color:#fff
    style CLEAR_L fill:#8BC34A,color:#fff
```

## 5. LLM Call Routing

```mermaid
flowchart TD
    CALL["llm/client.py::complete()"] --> CHK1{LLM_ENABLED?}
    
    CHK1 -->|Không| NONE1[return None]
    CHK1 -->|Có| CHK2{API key?}
    
    CHK2 -->|Không| NONE2[return None]
    CHK2 -->|Có| CHK3{Cache hit?}
    
    CHK3 -->|Có| CACHED[return cached\nKhông gọi LLM]
    CHK3 -->|Không| CHK4{TRACING_ENABLED?}
    
    CHK4 -->|Có| LC["LangChain Route\nopenrouter_langchain_client"]
    CHK4 -->|Không| DIRECT

    subgraph LC_DETAIL["LangChain + Langfuse"]
        LC --> CHAT["ChatOpenAI\nmodel=OPENROUTER_MODEL\napi_base=openrouter.ai"]
        CHAT --> CB["CallbackHandler\nsession_id=TEAM-ULID\ntrace_name=..."]
        CB --> INVOKE["model.invoke(\n  messages,\n  config={callbacks, metadata}\n)"]
        INVOKE --> TRACE["──▶ Langfuse Trace"]
    end

    INVOKE -->|Thành công| RESULT[return content\n+ cache + count++]
    INVOKE -->|Thất bại| DIRECT

    subgraph DIRECT["Direct HTTP Fallback"]
        HTTP["POST openrouter.ai/api/v1\nRetry 3x, backoff 2^n\nTimeout 30s"]
    end

    HTTP -->|Thành công| RESULT
    HTTP -->|Thất bại| NONE3[return None\nFallback logic]

    style CACHED fill:#4CAF50,color:#fff
    style RESULT fill:#4CAF50,color:#fff
    style NONE1 fill:#9E9E9E,color:#fff
    style NONE2 fill:#9E9E9E,color:#fff
    style NONE3 fill:#F44336,color:#fff
    style TRACE fill:#7C4DFF,color:#fff
```

## 6. Verification & Merge Flow

```mermaid
flowchart TD
    DET["Deterministic Decisions\n(Step 5-6)"] --> BS["Borderline Selector\n7 tiêu chí"]

    BS --> BL{Có borderline\ncases?}

    BL -->|Không| FINAL

    BL -->|Có| SUMMARY["Build Summaries\nprivacy-safe\nkhông raw data"]

    SUMMARY --> REFL["Load Reflection Context\n3 citizen notes\n5 global heuristics"]

    REFL --> LLM["LLM Verifier\nMax 20 calls\nJSON response"]

    LLM --> PARSE{"Parse response\nhợp lệ?"}

    PARSE -->|Không| FB["Fallback\nGiữ deterministic\nsource=fallback"]
    PARSE -->|Có| MERGE

    subgraph MERGE["Merge Policy"]
        M1{"Hard rule\n+ high conf?"}
        M1 -->|Có| KEEP["KHÔNG ghi đè\nSkip LLM"]
        M1 -->|Không| M2{"LLM says\nflag?"}
        M2 -->|flag + chưa flag| UP["⬆️ UPGRADE\nflag=True"]
        M2 -->|no_flag + đã flag| DOWN["⬇️ DOWNGRADE\nflag=False"]
        M2 -->|Đồng ý| CONFIRM["✓ CONFIRM\nGiữ nguyên"]
    end

    FB --> FINAL
    KEEP --> FINAL
    UP --> FINAL
    DOWN --> FINAL
    CONFIRM --> FINAL

    FINAL["Final Decisions"] --> REFLECT["Add Reflection\nPer-citizen note\n+ Global heuristic"]

    style UP fill:#F44336,color:#fff
    style DOWN fill:#4CAF50,color:#fff
    style CONFIRM fill:#2196F3,color:#fff
    style KEEP fill:#9E9E9E,color:#fff
```

## 7. Langfuse Tracing Lifecycle

```mermaid
sequenceDiagram
    participant CLI as CLI / main()
    participant Tracing as langfuse_tracing.py
    participant Client as llm/client.py
    participant LC as langchain_client.py
    participant LF as Langfuse Cloud

    CLI->>Tracing: init_session()
    Tracing->>Tracing: generate_session_id()
    Note over Tracing: "VNBrain2-01JSHP7K..."

    loop Mỗi level (1, 2, 3)
        loop Mỗi LLM call
            Client->>Tracing: create_callback_handler(session_id, trace_name)
            Tracing-->>Client: CallbackHandler

            Client->>LC: invoke(prompt, system, config={callbacks})
            LC->>LC: ChatOpenAI.invoke(messages)
            LC-->>LF: Trace (session_id, trace_name, input/output)
            LC-->>Client: response.content
        end
    end

    CLI->>Tracing: flush()
    Tracing->>LF: flush() — gửi pending traces
    Note over LF: Traces hiện trên dashboard\n(có thể trễ vài phút)
```

## 8. Memory & Reflection System

```mermaid
flowchart TD
    subgraph RUN_N["Run N"]
        V1["LLM Verifier\nquyết định + reasoning"] --> ADD["add_reflection()"]
        ADD --> CN["Per-citizen note\n{decision, confidence,\nreasoning, level}"]
        ADD --> GH["Global heuristic\n{heuristic, derived_from}"]
    end

    CN --> STORE["reflection_store\noutputs/memory/reflections.json"]
    GH --> STORE

    subgraph RUN_N1["Run N+1"]
        STORE --> CTX["get_citizen_context()\n3 citizen notes\n5 global heuristics"]
        CTX --> PROMPT["Đưa vào LLM prompt\nPRIOR REFLECTION NOTES"]
        PROMPT --> V2["LLM Verifier\nquyết định TỐT HƠN"]
    end

    subgraph CITIZEN_MEM["Citizen Memory"]
        MEM["memory/citizen_memories/\n{ID}.json"]
        MEM --> |Baseline vs Recent| DRIFT["Drift tracking\nqua các runs"]
    end

    style RUN_N fill:#E3F2FD
    style RUN_N1 fill:#E8F5E9
    style CITIZEN_MEM fill:#FFF3E0
```

## 9. Fallback & Graceful Degradation

```mermaid
flowchart TD
    START[Pipeline Start] --> CHK1{LLM_ENABLED?}

    CHK1 -->|false / --no-llm| P1["Phase 1 Mode\nChỉ deterministic\nKhông LLM, không tracing"]

    CHK1 -->|true| CHK2{API Key?}

    CHK2 -->|Thiếu| P1_W["Phase 1 Mode\n+ Warning log"]

    CHK2 -->|Có| CHK3{Langfuse keys?}

    CHK3 -->|Thiếu| NO_TRACE["LLM via Direct HTTP\nKhông tracing\nVẫn hoạt động"]

    CHK3 -->|Có| CHK4{langfuse\ninstalled?}

    CHK4 -->|Không| NO_TRACE

    CHK4 -->|Có| CHK5{langchain\ninstalled?}

    CHK5 -->|Không| NO_TRACE

    CHK5 -->|Có| FULL["✅ Full Mode\nLangChain + Langfuse\nTracing enabled"]

    subgraph RUNTIME["Runtime Fallbacks"]
        LLM_FAIL["LLM timeout\nrate limit\nerror"] --> RETRY["Retry 3x\nbackoff 2^n"]
        RETRY -->|Vẫn fail| DET["Giữ deterministic\ndecision"]
        
        JSON_BAD["LLM trả JSON sai"] --> DET
        
        LF_FAIL["Langfuse flush fail"] --> LOG["Log warning\nContinue"]
    end

    style FULL fill:#4CAF50,color:#fff
    style P1 fill:#9E9E9E,color:#fff
    style P1_W fill:#FF9800,color:#fff
    style NO_TRACE fill:#2196F3,color:#fff
```

## 10. Kiến trúc Module Dependencies

```mermaid
graph TD
    CONFIG["config.py\nEnv + YAML"] --> ALL

    subgraph ALL["Tất cả modules"]
        subgraph DATA["Data Layer"]
            LOADERS["data/loaders.py"]
            JOINER["data/joiner.py"]
            TYPES["schemas/types.py"]
        end

        subgraph FEATURES["Feature Layer"]
            STATIC["features/static_features.py"]
            TEMPORAL["features/temporal_features.py"]
            MOBILITY["features/mobility_features.py"]
        end

        subgraph MEMORY["Memory Layer"]
            CMEM["memory/citizen_memory.py"]
            RSTORE["memory/reflection_store.py"]
        end

        subgraph RISK["Risk Layer"]
            RULES["risk/rule_engine.py"]
            SCORER["risk/scorer.py"]
        end

        subgraph VERIFY["Verification Layer"]
            VERIFIER["verification/verifier.py"]
            BSELECT["verification/borderline_selector.py"]
            SBUILDER["verification/summary_builder.py"]
            LLMV["verification/llm_verifier.py"]
        end

        subgraph LLM["LLM Layer"]
            CLIENT["llm/client.py"]
            CACHE["llm/cache.py"]
            PROMPTS["llm/prompts.py"]
            PERSONA["llm/persona_extractor.py"]
            LCCLIENT["llm/openrouter_langchain_client.py\n⚡ DUY NHẤT import LangChain"]
            LFTRACE["llm/langfuse_tracing.py\n⚡ DUY NHẤT import Langfuse"]
        end

        subgraph PIPE["Pipeline Layer"]
            BASELINE["pipelines/run_baseline.py"]
            PHASE2["pipelines/run_phase2.py"]
        end
    end

    LOADERS --> JOINER
    JOINER --> TYPES

    DATA --> FEATURES
    DATA --> PIPE
    FEATURES --> RISK
    FEATURES --> PIPE
    MEMORY --> PIPE
    RISK --> PIPE
    VERIFY --> PIPE

    LLMV --> CLIENT
    PERSONA --> CLIENT
    CLIENT --> CACHE
    CLIENT --> LCCLIENT
    LCCLIENT --> LFTRACE

    style LCCLIENT fill:#FF9800,color:#fff
    style LFTRACE fill:#7C4DFF,color:#fff
    style PHASE2 fill:#4CAF50,color:#fff
```

## 11. Phase 1 vs Phase 2

```mermaid
flowchart LR
    subgraph P1["Phase 1 — Deterministic"]
        P1S1["OBSERVE"] --> P1S2["REASON"]
        P1S2 --> P1S3["REMEMBER"]
        P1S3 --> P1S4["SCORE"]
        P1S4 --> P1S5["VERIFY"]
        P1S5 --> P1S6["OUTPUT"]
    end

    subgraph P2["Phase 2 — LLM-Assisted"]
        P2S1["OBSERVE"] --> P2S2["PROFILE ⭐"]
        P2S2 --> P2S3["REASON"]
        P2S3 --> P2S4["REMEMBER"]
        P2S4 --> P2S5["SCORE"]
        P2S5 --> P2S6["VERIFY-D"]
        P2S6 --> P2S7["SELECT ⭐"]
        P2S7 --> P2S8["VERIFY-L ⭐"]
        P2S8 --> P2S9["MERGE ⭐"]
        P2S9 --> P2S10["OUTPUT"]
    end

    style P2S2 fill:#FF9800,color:#fff
    style P2S7 fill:#FF9800,color:#fff
    style P2S8 fill:#FF9800,color:#fff
    style P2S9 fill:#FF9800,color:#fff
```

> ⭐ = Bước mới trong Phase 2 (cần LLM)

## 12. Composite Score Breakdown

```mermaid
pie title Composite Score Weights
    "Activity Deterioration" : 20
    "Escalation Score" : 18
    "Slope Risk" : 15
    "Sleep Deterioration" : 12
    "Env Increase" : 12
    "Persona Score" : 10
    "Mobility Contraction" : 8
    "Frequency Acceleration" : 5
```

---

# Agent Flow — Luồng Hoạt Động Agent

Phần này mô tả hệ thống dưới góc nhìn **agent** — cách agent suy luận, hành động,
phản chiếu, và học hỏi qua các lần chạy, lấy cảm hứng từ 5 paper: ReWOO, ReAct,
Reflexion, EHRAgent, Toolformer.

---

## 13. Agent Reasoning Loop — Vòng lặp suy luận tổng thể

```mermaid
flowchart TD
    subgraph AGENT["🤖 MirrorLife Agent"]
        direction TB

        PERCEIVE["👁️ PERCEIVE\nOBSERVE + PROFILE\nThu thập & hiểu dữ liệu"]
        REASON["🧠 REASON\nFeature Engineering\nTính 48+ tín hiệu"]
        REMEMBER["💾 REMEMBER\nCitizen Memory + Reflection Store\nNhớ lại kinh nghiệm"]
        DECIDE["⚖️ DECIDE\nHard Rules → Composite Score\n→ Multi-signal Verify"]
        QUESTION["❓ QUESTION\nChọn borderline cases\nAgent tự biết khi nào không chắc"]
        CONSULT["🤖 CONSULT\nHỏi LLM cho ca khó\nĐưa context + reflection"]
        INTEGRATE["🔀 INTEGRATE\nGộp ý kiến LLM\nvới quyết định ban đầu"]
        REFLECT["📝 REFLECT\nGhi chú kinh nghiệm\nCải thiện cho lần sau"]
        ACT["📤 ACT\nXuất quyết định cuối cùng"]

        PERCEIVE --> REASON
        REASON --> REMEMBER
        REMEMBER --> DECIDE
        DECIDE --> QUESTION
        QUESTION -->|Có ca borderline| CONSULT
        QUESTION -->|Không| ACT
        CONSULT --> INTEGRATE
        INTEGRATE --> REFLECT
        REFLECT --> ACT
    end

    INPUT["📁 Raw Data\nstatus.csv, users.json\nlocations.json, personas.md"] --> PERCEIVE
    ACT --> OUTPUT["📄 Submission\n+ Metadata + Traces"]
    REFLECT -.->|Cross-run learning| REMEMBER

    style AGENT fill:#F3E5F5
    style CONSULT fill:#FF9800,color:#fff
    style REFLECT fill:#7C4DFF,color:#fff
    style QUESTION fill:#2196F3,color:#fff
```

## 14. ReAct Pattern — Thought-Action-Observation Chain

Agent thực hiện chuỗi Thought → Action → Observation cho MỖI citizen:

```mermaid
flowchart TD
    subgraph CITIZEN["Per-Citizen ReAct Loop"]
        T1["💭 Thought 1\nCitizen AXWRAMKB có\nescalation_count = 3"]
        A1["⚡ Action 1\napply_hard_rules()"]
        O1["👁️ Observation 1\nRule 1 match: ≥2 escalations\n→ flag=True, confidence=high"]

        T1 --> A1 --> O1

        O1 --> T2["💭 Thought 2\nHard rule triggered\n→ Skip LLM (Toolformer)"]
        T2 --> A2["⚡ Action 2\nKeep decision, no LLM call"]
        A2 --> O2["👁️ Observation 2\nFinal: FLAG ✅\nconfidence=high, score=1.0"]
    end

    subgraph CITIZEN2["Per-Citizen ReAct Loop (Borderline)"]
        T3["💭 Thought 1\nCitizen BMPOTIFN score=0.55\nTrong vùng borderline [0.3-0.6)"]
        A3["⚡ Action 1\ncheck persona"]
        O3["👁️ Observation 1\nhealth_declining=True\n→ flag=True, confidence=low"]

        T3 --> A3 --> O3

        O3 --> T4["💭 Thought 2\nConfidence thấp → cần LLM\n(Toolformer: gọi tool khi không chắc)"]
        T4 --> A4["⚡ Action 2\nbuild_summary → LLM verify"]
        A4 --> O4["👁️ Observation 2\nLLM: recommendation=flag\nreasoning=consistent decline"]

        O4 --> T5["💭 Thought 3\nLLM đồng ý → merge\nGhi reflection note"]
        T5 --> A5["⚡ Action 3\nmerge + add_reflection"]
        A5 --> O5["👁️ Observation 3\nFinal: FLAG ✅\nconfidence=medium, verified"]
    end

    style T1 fill:#E3F2FD
    style T2 fill:#E3F2FD
    style T3 fill:#E3F2FD
    style T4 fill:#E3F2FD
    style T5 fill:#E3F2FD
    style A1 fill:#FFF3E0
    style A2 fill:#FFF3E0
    style A3 fill:#FFF3E0
    style A4 fill:#FFF3E0
    style A5 fill:#FFF3E0
    style O1 fill:#E8F5E9
    style O2 fill:#E8F5E9
    style O3 fill:#E8F5E9
    style O4 fill:#E8F5E9
    style O5 fill:#E8F5E9
```

## 15. ReWOO Pattern — Plan-Observe-Reason

Agent tách biệt hoàn toàn 3 giai đoạn, không interleave:

```mermaid
flowchart LR
    subgraph PLAN["📋 PLAN Phase\n(Cố định 10 bước, không dùng LLM)"]
        P1["Step 1: OBSERVE"]
        P2["Step 2: PROFILE"]
        P3["Step 3: REASON"]
        P4["Step 4: REMEMBER"]
        P5["Step 5: SCORE"]
        P6["Step 6: VERIFY-D"]
        P7["Step 7: SELECT"]
        P8["Step 8: VERIFY-L"]
        P9["Step 9: MERGE"]
        P10["Step 10: OUTPUT"]
        P1 --> P2 --> P3 --> P4 --> P5 --> P6 --> P7 --> P8 --> P9 --> P10
    end

    subgraph OBSERVE["👁️ OBSERVE Phase\n(Thu thập dữ liệu song song)"]
        O1["load_status()"]
        O2["load_users()"]
        O3["load_locations()"]
        O4["load_personas()"]
        O5["join_citizen_data()"]
        O1 & O2 & O3 & O4 --> O5
    end

    subgraph REASON_PHASE["🧠 REASON Phase\n(Xử lý tuần tự theo plan)"]
        R1["Static Features\n7 feats × 50 citizens"]
        R2["Temporal Features\n30+ feats × 50 citizens"]
        R3["Mobility Features\n8-11 feats × 50 citizens"]
        R4["Scoring → Verification\n→ LLM (nếu cần)"]
        R1 & R2 & R3 --> R4
    end

    PLAN -.->|"Kế hoạch"| OBSERVE
    OBSERVE --> REASON_PHASE

    style PLAN fill:#E8EAF6
    style OBSERVE fill:#FFF3E0
    style REASON_PHASE fill:#E8F5E9
```

## 16. Toolformer Pattern — Agent Tự Quyết Định Khi Nào Gọi LLM

```mermaid
flowchart TD
    CIT["Citizen X\n48+ features đã tính"] --> HR{Hard Rule\nmatch?}

    HR -->|"✅ Match\n(escalation≥2, crisis...)"| NO_LLM1["🚫 KHÔNG gọi LLM\nĐã chắc chắn\nconfidence=high"]

    HR -->|"❌ No match"| COMPOSITE["Tính Composite Score\n8 components × weights"]

    COMPOSITE --> HIGH{"Score ≥ 0.6?"}
    HIGH -->|Có| NO_LLM2["🚫 KHÔNG gọi LLM\nRõ ràng cần flag\nconfidence=medium"]

    HIGH -->|Không| LOW{"Score < 0.3?"}
    LOW -->|Có| NO_LLM3["🚫 KHÔNG gọi LLM\nRõ ràng an toàn\nconfidence=medium"]

    LOW -->|Không| BORDER["⚠️ BORDERLINE\nScore ∈ [0.3, 0.6)"]

    BORDER --> CHECK["Kiểm tra 7 tiêu chí\nborderline_selector.py"]

    CHECK --> MATCH{"Match bất kỳ\ntiêu chí?"}
    MATCH -->|Không| NO_LLM4["🚫 KHÔNG gọi LLM\nDeterministic đủ tốt"]

    MATCH -->|Có| CAP{"Đã đạt\nmax_llm_calls?"}
    CAP -->|Có| FALLBACK["⚙️ Fallback\nGiữ deterministic"]
    CAP -->|Không| CALL_LLM["✅ GỌI LLM\nBorderline verification\nvia OpenRouter"]

    CALL_LLM --> RESULT{"LLM response\nhợp lệ?"}
    RESULT -->|Không| FALLBACK
    RESULT -->|Có| MERGE["Merge LLM opinion\nvới deterministic"]

    NO_LLM1 --> FINAL["Quyết định cuối"]
    NO_LLM2 --> FINAL
    NO_LLM3 --> FINAL
    NO_LLM4 --> FINAL
    FALLBACK --> FINAL
    MERGE --> FINAL

    style NO_LLM1 fill:#4CAF50,color:#fff
    style NO_LLM2 fill:#4CAF50,color:#fff
    style NO_LLM3 fill:#4CAF50,color:#fff
    style NO_LLM4 fill:#4CAF50,color:#fff
    style CALL_LLM fill:#FF9800,color:#fff
    style FALLBACK fill:#9E9E9E,color:#fff
    style BORDER fill:#FFC107,color:#000
```

## 17. Reflexion Pattern — Cross-Run Learning Loop

```mermaid
flowchart TD
    subgraph RUN1["🔄 Run 1 — Level 1"]
        R1_DECIDE["Agent quyết định\nBMPOTIFN → flag (low conf)"]
        R1_LLM["LLM verify:\nflag, reasoning=decline pattern"]
        R1_REFLECT["📝 add_reflection()"]
        R1_NOTE_C["Per-citizen note:\nBMPOTIFN → flag, medium\nconsistent decline"]
        R1_NOTE_G["Global heuristic:\nSenior + 3+ warnings\n→ almost always flag"]

        R1_DECIDE --> R1_LLM --> R1_REFLECT
        R1_REFLECT --> R1_NOTE_C & R1_NOTE_G
    end

    subgraph STORE["💾 Reflection Store\noutputs/memory/reflections.json"]
        S_CITIZEN["Per-citizen notes\n{cid: [note1, note2, ...]}"]
        S_GLOBAL["Global heuristics\n{_global: [h1, h2, ...]}"]
    end

    subgraph RUN2["🔄 Run 2 — Level 2"]
        R2_CTX["get_citizen_context()\nLấy 3 notes gần nhất\n+ 5 global heuristics"]
        R2_PROMPT["Đưa vào LLM prompt:\nPRIOR REFLECTION NOTES\n+ GLOBAL HEURISTICS"]
        R2_LLM["LLM verify:\nQuyết định TỐT HƠN\nnhờ có context trước"]
        R2_REFLECT["📝 add_reflection()\nGhi thêm kinh nghiệm mới"]

        R2_CTX --> R2_PROMPT --> R2_LLM --> R2_REFLECT
    end

    subgraph RUN3["🔄 Run 3 — Level 3"]
        R3_CTX["Càng nhiều reflection\n→ Agent càng thông minh"]
        R3_LLM["LLM có full context\ntừ 2 runs trước"]
    end

    R1_NOTE_C --> STORE
    R1_NOTE_G --> STORE
    STORE --> R2_CTX
    R2_REFLECT --> STORE
    STORE --> R3_CTX --> R3_LLM

    style RUN1 fill:#E3F2FD
    style RUN2 fill:#E8F5E9
    style RUN3 fill:#FFF3E0
    style STORE fill:#F3E5F5
```

## 18. EHRAgent Pattern — Longitudinal Memory per Citizen

```mermaid
flowchart TD
    subgraph TIMELINE["📅 Timeline Citizen AXWRAMKB"]
        E1["Event 1: routine check-up\nActivity: 65, Sleep: 58\nEnv: 32 — 2025-03-15"]
        E2["Event 2: routine check-up\nActivity: 60, Sleep: 55\nEnv: 35 — 2025-05-10"]
        E3["Event 3: routine check-up\nActivity: 58, Sleep: 50\nEnv: 38 — 2025-07-01"]
        E4["..."]
        E5["Event 8: emergency visit\nActivity: 38, Sleep: 35\nEnv: 60 — 2025-12-10"]
        E6["Event 9: specialist consult\nActivity: 35, Sleep: 30\nEnv: 65 — 2026-01-15"]
        E7["Event 10: follow-up\nActivity: 32, Sleep: 28\nEnv: 68 — 2026-02-20"]
        E1 --> E2 --> E3 --> E4 --> E5 --> E6 --> E7
    end

    subgraph SPLIT["⏳ Timeline Split"]
        BL["Baseline (50% đầu)\nActivity: 65→58 avg=60.3\nSleep: 58→50 avg=54.3\nEnv: 32→38 avg=35.0"]
        RC["Recent (30% cuối)\nActivity: 38→32 avg=35.0\nSleep: 35→28 avg=31.0\nEnv: 60→68 avg=64.3"]
    end

    subgraph DRIFT["📉 Drift Detection"]
        AD["Activity drift: -25.3\n🔴 Suy giảm nghiêm trọng"]
        SD["Sleep drift: -23.3\n🔴 Suy giảm nghiêm trọng"]
        ED["Env drift: +29.3\n🔴 Tăng tiếp xúc rủi ro"]
    end

    subgraph MEMORY_FILE["💾 citizen_memories/AXWRAMKB.json"]
        MEM["baseline_activity: 60.3\nrecent_activity: 35.0\nactivity_drift: -25.3\nbaseline_sleep: 54.3\nrecent_sleep: 31.0\nsleep_drift: -23.3\npersona_risk: high\nescalation_count: 3"]
    end

    TIMELINE --> SPLIT
    SPLIT --> DRIFT
    BL --> AD & SD & ED
    RC --> AD & SD & ED
    DRIFT --> MEMORY_FILE

    MEMORY_FILE -.->|"Persist qua\ncác runs"| NEXT_RUN["Run tiếp theo\nso sánh với baseline cũ"]

    style AD fill:#F44336,color:#fff
    style SD fill:#F44336,color:#fff
    style ED fill:#FF9800,color:#fff
    style BL fill:#4CAF50,color:#fff
    style RC fill:#FF5722,color:#fff
```

## 19. Agent Decision Tree — Cho 1 Citizen

```mermaid
flowchart TD
    START["Citizen X\nĐã có 48+ features"] --> HR{"4 Hard Rules\nrule_engine.py"}

    HR -->|"Rule 1: escalation ≥ 2"| FLAG_HARD["🚩 FLAG\nhigh confidence\nscore = 1.0\nKhông qua LLM"]
    HR -->|"Rule 2: escalation +\nactivity_slope < -0.3"| FLAG_HARD
    HR -->|"Rule 3: activity < 25\nAND sleep < 30"| FLAG_HARD
    HR -->|"Rule 4: same_day ≥ 2\nAND escalation ≥ 1"| FLAG_HARD

    HR -->|"Không match"| CS["Composite Score\n8 thành phần × weights\nscorer.py"]

    CS --> CS_HIGH{"score ≥ 0.6?"}
    CS_HIGH -->|Có| FLAG_MED["🚩 FLAG\nmedium confidence"]

    CS_HIGH -->|Không| CS_MID{"score ≥ 0.3?"}
    CS_MID -->|Có| PERSONA{"Persona\ndeclining/withdrawing?"}
    PERSONA -->|Có| FLAG_LOW["🚩 FLAG\nlow confidence"]
    PERSONA -->|Không| CLEAR_LOW["✅ CLEAR\nlow confidence"]

    CS_MID -->|Không| CLEAR_MED["✅ CLEAR\nmedium confidence"]

    FLAG_MED --> BOOST
    FLAG_LOW --> BOOST
    CLEAR_LOW --> BOOST
    CLEAR_MED --> BOOST

    BOOST{"Edge case boost?\nslope<-0.5 + env_slope>0.5\n+ last_activity<35"} -->|Có| FLAG_BOOST["🚩 FLAG\nlow confidence\nscore boosted ≥ 0.6"]
    BOOST -->|Không| VERIFY

    FLAG_HARD --> VERIFY_D
    FLAG_BOOST --> VERIFY_D

    VERIFY["Giữ nguyên"] --> VERIFY_D

    VERIFY_D["VERIFY-D\nĐếm multi-signal agreement\nverifier.py"] --> SIG{"Signals ≥ 3?"}

    SIG -->|"≥ 3 và đã flag"| CONF_UP["Confidence ↑\nmedium"]
    SIG -->|"≤ 1 và không hard rule\nvà đã flag"| REMOVE["❌ BỎ FLAG\nnoise detected"]
    SIG -->|"Khác"| KEEP["Giữ nguyên"]

    CONF_UP --> BORDER
    REMOVE --> BORDER
    KEEP --> BORDER

    BORDER{"Borderline?\n7 tiêu chí"} -->|Có + LLM on| LLM_V["🤖 LLM Verify"]
    BORDER -->|Không| DONE["✅ Quyết định cuối"]

    LLM_V --> LLM_REC{"LLM nói gì?"}
    LLM_REC -->|"flag + chưa flag"| UPGRADE["⬆️ UPGRADE"]
    LLM_REC -->|"no_flag + đã flag"| DOWNGRADE["⬇️ DOWNGRADE"]
    LLM_REC -->|"Đồng ý"| CONFIRM["✓ CONFIRM"]

    UPGRADE --> DONE
    DOWNGRADE --> DONE
    CONFIRM --> DONE

    style FLAG_HARD fill:#F44336,color:#fff
    style FLAG_MED fill:#FF9800,color:#fff
    style FLAG_LOW fill:#FFC107,color:#000
    style FLAG_BOOST fill:#FFC107,color:#000
    style CLEAR_MED fill:#4CAF50,color:#fff
    style CLEAR_LOW fill:#8BC34A,color:#fff
    style REMOVE fill:#9E9E9E,color:#fff
    style LLM_V fill:#7C4DFF,color:#fff
    style UPGRADE fill:#F44336,color:#fff
    style DOWNGRADE fill:#4CAF50,color:#fff
```

## 20. Agent Multi-Level Lifecycle — 3 Levels

```mermaid
sequenceDiagram
    participant CLI as main()
    participant Agent as Pipeline Agent
    participant Det as Deterministic Engine
    participant LLM as LLM (OpenRouter)
    participant Mem as Memory Store
    participant LF as Langfuse

    CLI->>Agent: init_session()
    Agent->>LF: Tạo session: VNBrain2-{ULID}

    rect rgb(227, 242, 253)
        Note over Agent: 🔵 Level 1
        Agent->>Det: OBSERVE + PROFILE + REASON
        Det-->>Agent: 48+ features × 50 citizens

        Agent->>Mem: load_reflections()
        Mem-->>Agent: {} (chưa có)

        Agent->>Det: SCORE + VERIFY-D
        Det-->>Agent: decisions (flag/clear per citizen)

        Agent->>Agent: SELECT borderline (7 criteria)

        loop Mỗi borderline case
            Agent->>LLM: verify(summary + no reflection)
            LLM-->>Agent: {flag/no_flag, reasoning}
            LF-->>LF: trace recorded
        end

        Agent->>Det: MERGE decisions
        Agent->>Mem: add_reflection() per case
        Agent->>Agent: OUTPUT level_1_submission.txt
    end

    rect rgb(232, 245, 233)
        Note over Agent: 🟢 Level 2
        Agent->>Det: OBSERVE + PROFILE + REASON
        Det-->>Agent: 48+ features × 50 citizens

        Agent->>Mem: load_reflections()
        Mem-->>Agent: Notes từ Level 1 ✅

        Agent->>Det: SCORE + VERIFY-D
        Agent->>Agent: SELECT borderline

        loop Mỗi borderline case
            Agent->>Mem: get_citizen_context()
            Mem-->>Agent: 3 notes + 5 heuristics
            Agent->>LLM: verify(summary + reflection context)
            LLM-->>Agent: Quyết định TỐT HƠN
        end

        Agent->>Det: MERGE decisions
        Agent->>Mem: add_reflection()
        Agent->>Agent: OUTPUT level_2_submission.txt
    end

    rect rgb(255, 243, 224)
        Note over Agent: 🟠 Level 3
        Agent->>Mem: load_reflections()
        Mem-->>Agent: Notes từ Level 1 + 2 ✅✅
        Note over Agent: Agent thông minh nhất ở level 3
        Agent->>LLM: verify(summary + rich context)
        Agent->>Agent: OUTPUT level_3_submission.txt
    end

    CLI->>LF: flush_traces()
    Note over LF: Tất cả traces được gửi
```

## 21. Agent State Machine

```mermaid
stateDiagram-v2
    [*] --> IDLE: Khởi tạo

    IDLE --> OBSERVING: receive(data_dir)
    
    OBSERVING --> PROFILING: data loaded
    note right of OBSERVING
        Đọc 4 files
        Join citizen data
        Parse persona priors
    end note

    PROFILING --> REASONING: profiles extracted
    note right of PROFILING
        Cache → LLM → Heuristic
        Fallback chain
    end note

    REASONING --> REMEMBERING: features computed
    note right of REASONING
        48+ features
        per citizen
    end note

    REMEMBERING --> SCORING: memory loaded
    note right of REMEMBERING
        Citizen memory
        Reflection store
    end note

    SCORING --> VERIFYING_DET: scores computed
    note right of SCORING
        Layer 1: Hard Rules
        Layer 2: Composite
        Layer 3: Decision
    end note

    VERIFYING_DET --> SELECTING: verified
    note right of VERIFYING_DET
        Multi-signal check
        Noise removal
    end note

    SELECTING --> VERIFYING_LLM: borderline found
    SELECTING --> OUTPUTTING: no borderline

    VERIFYING_LLM --> MERGING: LLM responded
    note right of VERIFYING_LLM
        Only borderline cases
        Max 20 calls
        Langfuse traced
    end note

    MERGING --> REFLECTING: merged
    note right of MERGING
        Hard rule protected
        Upgrade / Downgrade
    end note

    REFLECTING --> OUTPUTTING: reflected
    note right of REFLECTING
        Per-citizen note
        Global heuristic
        Cross-run learning
    end note

    OUTPUTTING --> IDLE: next level
    OUTPUTTING --> [*]: all levels done

    note right of OUTPUTTING
        submission.txt
        metadata.json
        reflections.json
        flush traces
    end note
```

## 22. Agent Confidence Escalation Path

```mermaid
flowchart LR
    subgraph SOURCES["Nguồn Confidence"]
        HR["Hard Rule\n→ high"]
        CS_H["Score ≥ 0.6\n→ medium"]
        CS_B["Score [0.3-0.6)\n→ low"]
        CS_L["Score < 0.3\n→ medium (clear)"]
    end

    subgraph VERIFY["Verification"]
        MS3["Multi-signal ≥ 3\n→ upgrade to medium"]
        MS1["Multi-signal ≤ 1\n→ remove flag"]
        LLM_C["LLM confirm\n→ giữ/nâng confidence"]
        LLM_D["LLM disagree\n→ flip decision"]
    end

    subgraph FINAL["Quyết Định Cuối"]
        F_HIGH["🔴 FLAG + HIGH\nHard rule, chắc chắn\nKhông LLM ghi đè"]
        F_MED["🟠 FLAG + MEDIUM\nĐủ tín hiệu hoặc LLM xác nhận"]
        F_LOW["🟡 FLAG + LOW\nChỉ persona hoặc LLM upgrade"]
        F_CLEAR["🟢 CLEAR\nKhông đủ rủi ro"]
    end

    HR --> F_HIGH
    CS_H --> MS3 -->|flagged| F_MED
    CS_B --> LLM_C -->|flag| F_MED
    CS_B --> LLM_D -->|no_flag| F_CLEAR
    CS_L --> F_CLEAR
    MS1 --> F_CLEAR

    style F_HIGH fill:#F44336,color:#fff
    style F_MED fill:#FF9800,color:#fff
    style F_LOW fill:#FFC107,color:#000
    style F_CLEAR fill:#4CAF50,color:#fff
```

## 23. Agent Architecture — 5 Paper Mapping

```mermaid
flowchart TD
    subgraph REWOO["📋 ReWOO\nPipeline Decomposition"]
        RW1["Plan 10 bước CỐ ĐỊNH\nKhông dùng LLM để plan"]
        RW2["Observe trước\nReason sau"]
        RW3["Tách biệt hoàn toàn\ncác giai đoạn"]
    end

    subgraph REACT["🔄 ReAct\nThought-Action-Observation"]
        RA1["Rules: Thought=kiểm tra\nAction=flag/skip"]
        RA2["Scorer: Thought=tính score\nAction=classify"]
        RA3["Verifier: Thought=đếm signals\nAction=confirm/remove"]
    end

    subgraph REFLEXION["📝 Reflexion\nSelf-Reflecting"]
        RF1["LLM tạo reasoning\n& memory_note"]
        RF2["Lưu per-citizen +\nglobal heuristic"]
        RF3["Load vào prompt\nở run tiếp theo"]
    end

    subgraph EHRAGENT["🏥 EHRAgent\nLongitudinal Memory"]
        EH1["Timeline splitting\nbaseline vs recent"]
        EH2["Drift detection\nrecent - baseline"]
        EH3["Per-citizen JSON\npersist qua runs"]
    end

    subgraph TOOLFORMER["🛠️ Toolformer\nSelective Tool Use"]
        TF1["Hard rule → NO LLM"]
        TF2["High/Low score → NO LLM"]
        TF3["Borderline → CALL LLM"]
        TF4["Max cap → FALLBACK"]
    end

    subgraph MODULES["🏗️ Modules"]
        M1["pipelines/run_phase2.py"]
        M2["risk/scorer.py\nverification/verifier.py"]
        M3["memory/reflection_store.py"]
        M4["features/temporal_features.py\nmemory/citizen_memory.py"]
        M5["verification/borderline_selector.py\nllm/client.py"]
    end

    REWOO --> M1
    REACT --> M2
    REFLEXION --> M3
    EHRAGENT --> M4
    TOOLFORMER --> M5

    style REWOO fill:#E8EAF6
    style REACT fill:#FFF3E0
    style REFLEXION fill:#F3E5F5
    style EHRAGENT fill:#E0F7FA
    style TOOLFORMER fill:#FBE9E7
```
