# VNBrain2 — Fraud Detection Pipeline

Hệ thống phát hiện giao dịch gian lận dựa trên feature engineering + LLM verification.
Xây dựng cho Reply AI Challenge 2026.

## Kiến trúc tổng quan

Pipeline 8 bước xử lý từ raw data đến quyết định fraud:

```
Load → Parse Messages → Link Users → Build Baselines → Compute Features → Score → LLM Verify → Output
```

### Nguyên tắc thiết kế

1. **Lõi xác định** — Weighted scoring + hard rules xử lý mọi ca rõ ràng
2. **LLM chỉ ở biên** — LLM chỉ gọi cho borderline cases (score gần ngưỡng)
3. **Graceful degradation** — Pipeline chạy đầy đủ với `--no-llm`
4. **Bảo mật dữ liệu** — Chỉ gửi features tổng hợp cho LLM, không raw data
5. **Kiểm soát chi phí** — Hard cap 200 LLM calls/run, Langfuse tracing

## Bắt đầu nhanh

```bash
# Cài đặt
conda activate agent
pip install -r requirements.txt

# Cấu hình
cp .env.example .env
# Đặt OPENROUTER_API_KEY, LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY

# Chạy pipeline
python -m pipelines.run_refactored --data-dir "Deus Ex - train" --output "outputs/result.txt" -v

# Chạy không LLM (chỉ rule-based)
python -m pipelines.run_refactored --data-dir "Deus Ex - train" --output "outputs/result.txt" --no-llm

# Chạy tests
python -m pytest tests/ -v
```

### CLI Options

| Argument | Default | Mô tả |
|----------|---------|-------|
| `--data-dir` | *bắt buộc* | Thư mục chứa dữ liệu (transactions.csv, users.json, sms.json, mails.json, locations.json) |
| `--output` | `outputs/fraud_results.txt` | File output (transaction IDs) |
| `--threshold` | `0.50` | Ngưỡng fraud score |
| `--no-llm` | flag | Tắt LLM verification |
| `-v` | flag | Verbose logging |

### Datasets

| Dataset | Lệnh |
|---------|-------|
| Brave New World | `python -m pipelines.run_refactored --data-dir "Brave New World - train" --output "outputs/bnw.txt" -v` |
| Deus Ex | `python -m pipelines.run_refactored --data-dir "Deus Ex - train" --output "outputs/dx.txt" -v` |
| The Truman Show | `python -m pipelines.run_refactored --data-dir "The Truman Show - train" --output "outputs/tts.txt" -v` |

## Pipeline chi tiết

### Step 1–3: Data Loading & Message Parsing

- Load transactions (CSV), users/sms/mails/locations (JSON)
- Parse SMS/email thành `MessageFeatures`: phishing score, URL analysis, urgency detection, brand impersonation
- Link messages → users qua biotag matching

### Step 4: User Baselines (`features/user_baseline.py`)

Per-user historical profiles:
- Salary-normalized spending bands
- Typical active hours & merchants
- Home city & known recipients
- Payment method patterns

### Step 5: Feature Engineering (~35 features)

5 module tính features per-transaction:

| Module | Features chính |
|--------|---------------|
| `features/text_features.py` | Phishing score, suspicious domains, urgency, brand impersonation, typosquatting |
| `features/temporal_linker.py` | Rolling window (6h/24h/72h/7d) suspicious message counts, legit confirmations, phishing-before-payment |
| `features/geo_features.py` | Distance from home, impossible travel, nearest ping, city mismatch |
| `features/drift_graph.py` | New recipient/merchant/payment method, amount anomaly, graph in/out degree, fan-in/fan-out |
| `features/user_baseline.py` | Salary ratio, hour anomaly, known recipient, frequency anomaly |

### Step 6: Scoring (`features/fraud_scorer.py`)

**Weighted sum → Sigmoid normalization:**

- ~35 features với trọng số khác nhau (strongest: `suspicious_msg_6h` = 0.25)
- Sigmoid: steepness=5.0, midpoint=0.35 → score ∈ [0, 1]
- Threshold mặc định: 0.50

**Hard flags** (tự động fraud bất kể score):
- `impossible_travel` = 1.0
- `unknown_sender_iban` > 0

**Risk reducers** (trọng số âm):
- `legit_confirm_24h` = −0.15
- `possible_trip_context` = −0.06

### Step 7: LLM Borderline Verification (`fraud/llm_verify.py`)

- Chọn borderline cases: `score ∈ [threshold × 0.5, threshold)` và chưa bị flag
- Gửi structured summary → LLM (`qwen/qwen-2.5-72b-instruct` qua OpenRouter)
- LLM trả JSON: `{is_fraud, confidence, reasoning}`
- Nếu LLM xác nhận fraud → promote giao dịch thành `fraud_prediction=True`
- Hard cap: 200 calls/run (cấu hình trong `configs/models.yaml`)

### Step 8: Output

- `outputs/<name>.txt` — Transaction IDs (mỗi dòng một ID)
- `outputs/<name>.detail.json` — Chi tiết đầy đủ mỗi giao dịch (score, features, reasons, LLM verdict)

## Langfuse Tracing

LLM calls được trace qua Langfuse khi có credentials. LangChain được giới hạn
trong adapter layer duy nhất (`llm/openrouter_langchain_client.py`).

### Cấu hình

```bash
# .env
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_HOST=https://challenges.reply.com/langfuse
TEAM_NAME=VNBrain2
```

Tracing tự động bật khi có đủ keys. Khi thiếu key, pipeline vẫn chạy bình thường.

### Session ID

Mỗi run tạo session ID format `VNBrain2-<HEX>`, hiển thị ở dòng đầu output.
Tất cả LLM calls trong run đó được nhóm dưới cùng session trên Langfuse dashboard.

### Kiến trúc tracing

```
llm/langfuse_tracing.py            ← Session ID, Langfuse client, CallbackHandler
llm/openrouter_langchain_client.py ← ChatOpenAI adapter (duy nhất import LangChain)
llm/client.py                      ← Route: cache → LangChain+tracing → direct HTTP
```

## Cấu hình

### Biến môi trường (`.env`)

| Biến | Mô tả |
|------|-------|
| `OPENROUTER_API_KEY` | **Bắt buộc** cho LLM |
| `LLM_ENABLED` | Bật/tắt LLM (default: true) |
| `LANGFUSE_PUBLIC_KEY` | Bật tracing khi có |
| `LANGFUSE_SECRET_KEY` | Bật tracing khi có |
| `LANGFUSE_HOST` | Langfuse server URL |
| `TEAM_NAME` | Prefix session ID (default: VNBrain2) |
| `OPENROUTER_MODEL` | Ghi đè model mặc định |
| `LOG_LEVEL` | INFO / DEBUG |

### Model Config (`configs/models.yaml`)

```yaml
reasoning:
  primary: qwen/qwen-2.5-72b-instruct
  fallback_1: qwen/qwen3.5-397b-a17b
  fallback_2: deepseek/deepseek-chat

phase2:
  max_llm_calls_per_run: 200
```

## Cấu trúc dự án

```
Agentic/
├── config.py                          # Cấu hình trung tâm (env + YAML)
├── configs/models.yaml                # Model + thresholds + params
├── pipelines/
│   └── run_refactored.py              # Pipeline entry point (8 bước)
├── features/
│   ├── text_features.py               # Message/phishing feature extraction
│   ├── temporal_linker.py             # Rolling window message→txn linking
│   ├── user_baseline.py               # Per-user historical profiles
│   ├── geo_features.py                # Geo consistency & impossible travel
│   ├── drift_graph.py                 # Novelty + graph risk features
│   └── fraud_scorer.py                # Weighted scorer + sigmoid + hard flags
├── fraud/
│   ├── llm_verify.py                  # LLM borderline verification
│   ├── loaders.py                     # Typed data loaders (Transaction, Citizen)
│   ├── schemas.py                     # Transaction & Citizen dataclasses
│   └── pipeline.py                    # Legacy pipeline (tiered rules)
├── data/
│   ├── loaders.py                     # Raw CSV/JSON readers
│   ├── joiner.py                      # Data joining utilities
│   └── audio_processor.py             # Audio→text via Gemini (Deus Ex)
├── llm/
│   ├── client.py                      # OpenRouter HTTP client (retry/fallback)
│   ├── openrouter_langchain_client.py # LangChain ChatOpenAI adapter
│   ├── langfuse_tracing.py            # Langfuse session/callback/flush
│   └── cache.py                       # File-based LLM response cache
├── tests/                             # Unit tests
├── data_train/                        # Training datasets
│   ├── Brave New World - train/
│   ├── Deus Ex - train/
│   └── The Truman Show - train/
└── outputs/                           # Pipeline results
    ├── <name>.txt                     # Flagged transaction IDs
    └── <name>.detail.json             # Full decision details
```

## File đầu ra

| File | Mô tả |
|------|-------|
| `outputs/<name>.txt` | Transaction IDs flagged as fraud (mỗi dòng một ID) |
| `outputs/<name>.detail.json` | Chi tiết: score, features, reasons, risk level, LLM verdict |

## Tests

```bash
conda activate agent
python -m pytest tests/ -v
```
