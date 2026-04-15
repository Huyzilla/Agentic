# MirrorLife — Hệ Thống Phát Hiện Sớm Nhu Cầu Hỗ Trợ Phòng Ngừa

Một hệ thống AI đa-agent thích ứng giúp nhận diện công dân có thể cần hỗ trợ
y tế phòng ngừa chủ động. Xây dựng cho Reply Mirror Sandbox Challenge.

> Kiến trúc chi tiết: xem [ARCHITECTURE.md](ARCHITECTURE.md)

## Kiến trúc tổng quan

```
OBSERVE → PROFILE → REASON → REMEMBER → SCORE → VERIFY → SELECT → LLM-VERIFY → MERGE → OUTPUT
```

Lấy cảm hứng từ 5 paper nghiên cứu:
- **ReWOO** (Xu et al., 2023) — Phân rã plan → observe → reason → verify
- **ReAct** (Yao et al., 2023) — Suy luận từng bước với tool calls
- **Reflexion** (Shinn et al., 2023) — Tự phê bình và học liên tục qua các lần chạy
- **EHRAgent** (Shi et al., 2024) — Bộ nhớ dọc theo dõi công dân theo thời gian
- **Toolformer** (Schick et al., 2023) — LLM tự quyết khi nào cần gọi tool bên ngoài

### Nguyên tắc thiết kế

1. **Lõi xác định** — Rule-based + composite scoring xử lý mọi ca rõ ràng
2. **LLM chỉ ở biên** — LLM chỉ gọi cho persona extraction và borderline verification
3. **Suy giảm ưu nhã** — Mọi thứ chạy được với `--no-llm`
4. **Bảo mật dữ liệu** — Chỉ gửi dữ liệu tổng hợp cho LLM, không raw data
5. **Kiểm soát chi phí** — Hard cap số LLM calls, file-based caching

## Bắt đầu nhanh

```bash
# Cài đặt
conda activate agent
pip install -r requirements.txt

# Cấu hình API key
cp .env.example .env
# Sửa .env và đặt OPENROUTER_API_KEY=sk-or-v1-your-key

# Chạy Phase 1 (chỉ deterministic)
python -m pipelines.run_baseline              # tất cả levels
python -m pipelines.run_baseline --level 1    # một level

# Chạy Phase 2 (có LLM-assisted verification)
python -m pipelines.run_phase2                # tất cả levels, LLM bật
python -m pipelines.run_phase2 --level 1      # một level
python -m pipelines.run_phase2 --no-llm       # chế độ deterministic
python -m pipelines.run_phase2 --max-llm-calls 5  # giới hạn LLM calls

# Chạy tests
python -m pytest tests/ -v
```

## Phase 1: Baseline Xác Định

**Pipeline**: `pipelines/run_baseline.py`

Luồng 6 bước:
1. **Load** — Đọc dữ liệu CSV/JSON/Markdown
2. **Join** — Ghép hồ sơ theo từng công dân
3. **Features** — Tính đặc trưng static + temporal + mobility (~43 features)
4. **Memory** — Chia baseline/recent, tính drift
5. **Score** — Hard rules → composite score → persona cross-check
6. **Verify** — Kiểm tra tính nhất quán đa tín hiệu

### Tín hiệu rủi ro chính

| Tín hiệu | Khỏe mạnh | Cần hỗ trợ |
|-----------|-----------|------------|
| EventType | routine, preventive, lifestyle | **emergency, specialist, follow-up** |
| Activity | ổn định 40-70 | **giảm < 30** |
| Sleep | ổn định 45-70 | **giảm < 30** |
| Env Exposure | ổn định 25-50 | **tăng > 60** |
| Tần suất sự kiện | cách 3-4 tuần | **dồn dập, cùng ngày** |

## Phase 2: Trí Tuệ Hỗ Trợ LLM

**Pipeline**: `pipelines/run_phase2.py`

Thêm 4 bước so với baseline:
1. **Persona Extraction** — LLM phân tích persona markdown thành hồ sơ rủi ro có cấu trúc
2. **Borderline Selection** — Xác định các ca mơ hồ cần LLM xem xét
3. **LLM Verification** — Gửi tóm tắt có cấu trúc cho LLM quyết định các ca borderline
4. **Reflection Memory** — Lưu ghi chú và heuristics qua các lần chạy

### Chính sách gộp (Merge Policy)

| Kết quả deterministic | Hành động LLM | Kết quả cuối |
|-----------------------|----------------|--------------|
| FLAG độ tin cậy cao (hard rule) | Không thể ghi đè | FLAG |
| NO-FLAG độ tin cậy cao | Không gọi LLM | NO-FLAG |
| Borderline (gần ngưỡng) | Có thể nâng/hạ | Theo LLM |
| Độ tin cậy thấp | Có thể xác nhận/đảo | Theo LLM |

### Quy tắc sử dụng LLM

- **Chỉ gọi cho**: persona extraction (có cache), các ca borderline
- **Hard cap**: cấu hình `MAX_LLM_CALLS_PER_RUN` (mặc định: 20)
- **Cache**: file-based, không gọi lại cho cùng input
- **Fallback**: nếu LLM fail → giữ quyết định deterministic + warning log
- **Bảo mật**: chỉ gửi features tổng hợp, không raw data/tên/tọa độ

## Langfuse Tracing

Mọi LLM call đều được trace qua [Langfuse](https://langfuse.com/) khi có credentials.
Traces được gửi qua LangChain `CallbackHandler` — LangChain được giới hạn trong adapter
layer (`llm/openrouter_langchain_client.py`), không lan vào business logic.

### Cài đặt

1. Copy `.env.example` sang `.env` và điền Langfuse credentials:

```bash
cp .env.example .env
```

```bash
LANGFUSE_PUBLIC_KEY=pk-lf-your-key
LANGFUSE_SECRET_KEY=sk-lf-your-key
LANGFUSE_HOST=https://challenges.reply.com/langfuse
TEAM_NAME=VNBrain2
```

2. Tracing **tự động bật** khi cả `LANGFUSE_PUBLIC_KEY` và `LANGFUSE_SECRET_KEY`
   được đặt **và** `LLM_ENABLED=true`.

3. Khi tracing tắt (thiếu key hoặc `--no-llm`), pipeline chạy bình thường qua
   HTTP requests trực tiếp — không lỗi, không cần Langfuse.

### Cách hoạt động

- Mỗi lần chạy pipeline tạo một **session ID** theo format `{TEAM_NAME}-{ULID}`
  (vd: `VNBrain2-01J5X...`).
- Tất cả LLM calls trong lần chạy đó dùng chung `session_id`, nhóm trên dashboard.
- LLM calls đi qua `ChatOpenAI` (OpenRouter) với `CallbackHandler` gửi traces.
- Cuối mỗi run, `langfuse.flush()` được gọi để đảm bảo gửi hết traces.
- Metadata (session ID, level, số calls, tracing status) lưu tại
  `outputs/runs/run_metadata.json`.

### Xem traces

1. Mở Langfuse dashboard tại `LANGFUSE_HOST` đã cấu hình.
2. Vào **Sessions** và tìm theo session ID hoặc team name.
3. Mỗi session hiển thị tất cả LLM calls với request/response đầy đủ.

> **Lưu ý**: Traces có thể mất vài phút để hiển thị trên dashboard sau khi run xong.

### Chạy với tracing bật/tắt

```bash
# Tracing BẬT (cần LANGFUSE_PUBLIC_KEY + LANGFUSE_SECRET_KEY trong .env)
python -m pipelines.run_phase2 --level 1

# Tracing TẮT (chỉ deterministic, không LLM, không tracing)
python -m pipelines.run_phase2 --level 1 --no-llm

# LLM BẬT nhưng tracing TẮT (bỏ Langfuse keys khỏi .env)
# → fallback về HTTP requests trực tiếp, không tracing
```

### Kiến trúc tracing

```
llm/langfuse_tracing.py            ← Session ID, Langfuse client, CallbackHandler
llm/openrouter_langchain_client.py ← ChatOpenAI adapter (duy nhất import LangChain)
llm/client.py                      ← Route: cache → LangChain+tracing → direct HTTP
pipelines/run_phase2.py            ← init_session() + flush() lifecycle
```

## Cấu hình

### Biến môi trường (`.env`)

```bash
OPENROUTER_API_KEY=sk-or-v1-...  # Bắt buộc cho LLM
LLM_ENABLED=true                  # Bật/tắt LLM tổng
LOG_LEVEL=INFO                    # DEBUG để xem chi tiết
ENABLE_PERSONA_LLM=true           # Ghi đè persona extraction mode
ENABLE_LLM_VERIFIER=true          # Ghi đè LLM verifier mode

# Langfuse tracing (tùy chọn — pipeline chạy được không cần)
LANGFUSE_PUBLIC_KEY=pk-lf-...     # Bật tracing khi có
LANGFUSE_SECRET_KEY=sk-lf-...     # Bật tracing khi có
LANGFUSE_HOST=https://challenges.reply.com/langfuse
TEAM_NAME=VNBrain2                # Dùng trong session ID
OPENROUTER_MODEL=google/gemini-2.5-flash-preview  # Ghi đè model mặc định
```

### Cấu hình YAML (`configs/models.yaml`)

Các tham số chính:

```yaml
thresholds:
  composite_flag_threshold: 0.6   # Score >= ngưỡng → flag
  composite_borderline_low: 0.3   # Score >= ngưỡng → vùng borderline

phase2:
  borderline_margin: 0.15         # |score - threshold| <= margin → borderline
  max_llm_calls_per_run: 20       # Hard cap
  enable_persona_llm: true
  enable_llm_verifier: true
  enable_reflection_memory: true
```

## Cấu trúc dự án

```
agent/
├── config.py                     # Cấu hình trung tâm (env + YAML)
├── configs/models.yaml           # Model + thresholds + feature params
├── schemas/types.py              # Domain dataclasses
├── data/
│   ├── loaders.py                # Đọc CSV/JSON/MD
│   └── joiner.py                 # Ghép → CitizenRecord + persona parsing
├── features/
│   ├── static_features.py        # Tuổi, nghề, persona risk
│   ├── temporal_features.py      # Slopes, rolling stats, escalation
│   └── mobility_features.py      # Haversine, gyration, entropy
├── memory/
│   ├── citizen_memory.py         # Trạng thái dọc per-citizen
│   └── reflection_store.py       # Ghi chú Reflexion-style
├── risk/
│   ├── rule_engine.py            # Hard rules xác định
│   └── scorer.py                 # Composite scoring đa lớp
├── verification/
│   ├── verifier.py               # Kiểm tra tính nhất quán
│   ├── borderline_selector.py    # Xác định ca mơ hồ
│   ├── summary_builder.py        # Tóm tắt an toàn cho LLM
│   └── llm_verifier.py           # LLM verification + merge policy
├── llm/
│   ├── client.py                 # OpenRouter client (retry/cache/fallback)
│   ├── cache.py                  # File-based response cache
│   ├── prompts.py                # Prompt templates
│   ├── persona_extractor.py      # LLM persona → structured JSON
│   ├── langfuse_tracing.py       # Langfuse session/client/callback/flush
│   └── openrouter_langchain_client.py  # ChatOpenAI adapter (LangChain confined)
├── pipelines/
│   ├── run_baseline.py           # Phase 1 entry point
│   └── run_phase2.py             # Phase 2 entry point
├── tests/                        # 28 tests
└── outputs/
    ├── level_*_submission.txt    # File nộp bài
    ├── runs/                     # Run metadata
    ├── cache/                    # Persona profiles, verifier logs
    └── memory/                   # Reflection notes
```

## File đầu ra

Sau khi chạy pipeline:

| File | Mô tả |
|------|-------|
| `outputs/level_N_submission.txt` | File nộp bài (citizen IDs, mỗi dòng một ID) |
| `outputs/cache/persona_profiles.json` | Cache LLM persona extractions |
| `outputs/cache/level_N_verifier_log.json` | Chi tiết scoring per-citizen |
| `outputs/runs/run_metadata.json` | Metadata run (session ID, tracing, số calls) |
| `outputs/memory/reflections.json` | Ghi chú reflection lưu trữ |
| `memory/citizen_memories/*.json` | Trạng thái dọc per-citizen |
| `memory/reflections/level_N.json` | Báo cáo reflection theo level |

## Tests

```bash
python -m pytest tests/ -v       # Tất cả 28 tests
python -m pytest tests/test_rule_engine.py -v    # Risk scoring
python -m pytest tests/test_llm_verifier.py -v   # Merge policy
```

Phạm vi test:
- Đọc và parse dữ liệu
- Tính toán features
- Kích hoạt hard rules
- Composite scoring
- Chọn borderline cases
- Parse response LLM (JSON hợp lệ/không hợp lệ/có fence)
- Merge policy (bảo toàn hard-rule, nâng cấp, hạ cấp)
- Fallback khi LLM tắt
- Cache persona
- CRUD reflection store

## Giả định

1. Dữ liệu training chứa nhãn ngầm: công dân có escalation events
   (emergency visit, specialist consultation, follow-up assessment) kết hợp
   metrics suy giảm → cần hỗ trợ phòng ngừa.
2. Đầu ra ở mức công dân (mỗi dòng một citizen ID), không phải event-level.
3. Dữ liệu đánh giá tuân theo cùng mẫu tín hiệu như training.
4. Tỷ lệ positive ~15-20% quan sát được là đại diện.

## Tài liệu tham khảo

Xem [ARCHITECTURE.md](ARCHITECTURE.md) để biết chi tiết cách mỗi paper
được áp dụng vào từng module cụ thể trong hệ thống.
