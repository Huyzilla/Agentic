# Kiến Trúc Hệ Thống MirrorLife — Chi Tiết

Tài liệu này giải thích chi tiết kiến trúc hệ thống, từ ý tưởng lấy cảm hứng
từ 5 paper nghiên cứu cho đến cách triển khai cụ thể trong từng module.

---

## 1. Nền tảng lý thuyết — 5 Paper

### 1.1 ReWOO — Reasoning Without Observation (Xu et al., 2023)

**Ý tưởng gốc**: Tách biệt hoàn toàn giai đoạn lập kế hoạch (Plan), thu thập
dữ liệu (Observe), và suy luận (Reason). Thay vì interleave observation–reasoning
như ReAct, ReWOO tạo toàn bộ plan trước, sau đó thực thi song song.

**Áp dụng trong hệ thống**: Pipeline 10 bước được thiết kế theo đúng triết lý này.
Mỗi bước có input/output rõ ràng, không có vòng lặp lồng nhau:

```
OBSERVE → PROFILE → REASON → REMEMBER → SCORE → VERIFY-D → SELECT → VERIFY-L → MERGE → OUTPUT
```

| Bước | ReWOO analogy | Module | Mô tả |
|------|---------------|--------|-------|
| 1. OBSERVE | Plan + Observe | `data/loaders.py`, `data/joiner.py` | Thu thập toàn bộ dữ liệu |
| 2. PROFILE | Observe (enrichment) | `llm/persona_extractor.py` | Phân tích persona |
| 3. REASON | Reason | `features/*.py` | Tính 43+ features |
| 4. REMEMBER | Working memory | `memory/citizen_memory.py` | Lưu trạng thái dọc |
| 5. SCORE | Reason (synthesis) | `risk/scorer.py` | Scoring đa lớp |
| 6. VERIFY-D | Verify | `verification/verifier.py` | Kiểm tra nhất quán |
| 7. SELECT | Selection | `verification/borderline_selector.py` | Chọn ca mơ hồ |
| 8. VERIFY-L | External tool call | `verification/llm_verifier.py` | LLM xác nhận |
| 9. MERGE | Synthesize | `verification/llm_verifier.py` | Gộp quyết định |
| 10. OUTPUT | Output | `pipelines/run_phase2.py` | Ghi kết quả |

**Điểm khác biệt với ReWOO gốc**: Chúng ta không dùng LLM để tạo plan. Plan là
cố định (10 bước) vì bài toán đã được phân tích rõ ràng. LLM chỉ được gọi ở
bước 2 (persona extraction) và bước 8 (borderline verification) — đây là
"external tool calls" trong ngữ cảnh ReWOO.

### 1.2 ReAct — Reasoning and Acting (Yao et al., 2023)

**Ý tưởng gốc**: Xen kẽ suy luận (thought) và hành động (action) trong mỗi bước.
Agent "nghĩ" trước khi "làm", tạo ra chuỗi thought–action–observation.

**Áp dụng trong hệ thống**: Mỗi module thực hiện một vòng reason–act nhỏ:

1. **`risk/rule_engine.py`** — Reason: kiểm tra 4 hard rules → Act: flag ngay
   nếu match. Đây là "fast-path reasoning" — không cần suy nghĩ thêm cho ca
   rõ ràng.

2. **`risk/scorer.py`** — Reason: tính composite score từ 8 thành phần có trọng số →
   Act: phân loại (flag / borderline / clear). Bước "boost" cuối cùng là
   additional reasoning: "nếu chưa flag nhưng nhiều tín hiệu xấu đồng thời,
   flag anyway".

3. **`verification/verifier.py`** — Reason: đếm multi-signal agreement →
   Act: nâng/hạ confidence hoặc đảo flag. Đây chính là self-verification step
   trong ReAct — agent kiểm tra lại quyết định của chính mình.

4. **`verification/llm_verifier.py`** — Reason: LLM phân tích tóm tắt công dân →
   Act: đưa ra recommendation (flag/no\_flag). Đây là "external reasoning" —
   delegate cho LLM khi deterministic logic không đủ.

**Chuỗi ReAct cụ thể trong scoring**:

```
Thought: "Citizen AXWRAMKB có escalation_count=3, vượt ngưỡng 2"
Action:  apply_hard_rules → flag=True, confidence=high
Obs:     hard_rule_triggered

Thought: "Citizen BMPOTIFN có composite_score=0.52, trong vùng borderline"
Action:  check persona → health_declining=True
Obs:     flag=True, confidence=low (cần LLM xác nhận)

Thought: "Gửi summary cho LLM verification"
Action:  llm_verifier.verify → recommendation=flag, reasoning="consistent decline"
Obs:     confirmed, merge vào quyết định cuối
```

### 1.3 Reflexion — Self-Reflecting Agents (Shinn et al., 2023)

**Ý tưởng gốc**: Agent tự đánh giá kết quả, tạo "verbal reflection" (ghi chú
bằng ngôn ngữ tự nhiên), và lưu các reflection này vào bộ nhớ dài hạn để cải
thiện cho lần chạy tiếp theo.

**Áp dụng trong hệ thống**: `memory/reflection_store.py`

**Schema reflection store**:

```json
{
  "CITIZEN_ID": [
    {
      "timestamp": "2026-04-15T10:30:00",
      "level": "level_1",
      "decision": "flag",
      "confidence": "medium",
      "borderline_reason": "score near threshold (0.55 vs 0.60)",
      "reasoning": "Consistent activity decline with persona warning signals",
      "source": "llm_verified"
    }
  ],
  "_global": [
    {
      "timestamp": "2026-04-15T10:30:00",
      "level": "level_1",
      "heuristic": "Citizens with >3 warning signals and declining activity almost always need flagging",
      "derived_from": "CITIZEN_ID"
    }
  ]
}
```

**Luồng Reflexion**:

1. **Generate**: Sau khi LLM verifier đưa ra quyết định cho một ca borderline,
   reasoning và memory_note được tạo ra (bởi LLM).

2. **Store**: `add_reflection()` lưu per-citizen note VÀ extract global heuristic
   (nếu memory_note đủ dài > 10 ký tự) vào key `_global`.

3. **Retrieve**: Ở lần chạy tiếp theo, `get_citizen_context()` lấy 3 notes gần nhất
   của citizen đó + 5 global heuristics gần nhất, format thành context string
   đưa vào prompt LLM.

4. **Apply**: LLM verifier nhận reflection context trong prompt, giúp tránh lặp
   lại sai lầm. Ví dụ: nếu lần trước đã flag sai một công dân có profile
   tương tự, global heuristic sẽ "nhắc" LLM cẩn thận hơn.

**Điểm khác biệt**: Reflexion gốc dùng cho agent "thử đi thử lại" một task.
Ở đây, không có retry — mỗi pipeline run tạo reflection, và run tiếp theo
(level khác hoặc phase khác) tiêu thụ reflection đó. Đây là "cross-run learning".

### 1.4 EHRAgent — Electronic Health Record Agent (Shi et al., 2024)

**Ý tưởng gốc**: Agent chuyên xử lý hồ sơ sức khỏe điện tử, duy trì bộ nhớ
dọc (longitudinal memory) theo dõi bệnh nhân qua thời gian, phát hiện xu hướng
suy giảm dần dần thay vì chỉ snapshot tức thời.

**Áp dụng trong hệ thống**: `memory/citizen_memory.py` + `features/temporal_features.py`

**Citizen Memory** — Mỗi công dân có một file JSON riêng lưu:

```json
{
  "citizen_id": "AXWRAMKB",
  "baseline_activity": 65.3,
  "baseline_sleep": 58.2,
  "baseline_env": 32.1,
  "baseline_event_interval_days": 21.5,
  "recent_activity": 42.1,
  "recent_sleep": 38.5,
  "recent_env": 55.8,
  "recent_event_interval_days": 12.3,
  "activity_drift": -23.2,
  "sleep_drift": -19.7,
  "env_drift": 23.7,
  "persona_risk": "high",
  "verifier_notes": ["LLM confirmed decline pattern at level_1"]
}
```

**Temporal analysis** — Lấy cảm hứng trực tiếp từ cách EHRAgent phân tích
chuỗi thời gian y tế:

| Concept EHRAgent | Triển khai | Module |
|------------------|-----------|--------|
| Longitudinal timeline | Sắp xếp events theo timestamp | `data/joiner.py` |
| Baseline vs Recent | Chia 50% đầu / 30% cuối | `features/temporal_features.py` |
| Trend detection | Linear regression slopes | `features/temporal_features.py` |
| Drift signals | `recent - baseline` differences | `features/temporal_features.py` |
| Escalation tracking | Đếm emergency/specialist/follow-up | `features/temporal_features.py` |
| Per-patient memory | JSON file per citizen | `memory/citizen_memory.py` |
| Crisis detection | Same-day event clustering | `features/temporal_features.py` |

**43+ features được tính** bao gồm:

- **Baselines** (4): `baseline_activity`, `baseline_sleep`, `baseline_env`, `baseline_event_interval_days`
- **Recent** (4): `recent_activity`, `recent_sleep`, `recent_env`, `recent_event_interval_days`
- **Drifts** (3): `activity_drift`, `sleep_drift`, `env_drift`
- **Rolling** (3): `rolling_activity_mean`, `rolling_sleep_mean`, `rolling_activity_std`
- **Deltas** (2): `activity_delta_last`, `sleep_delta_last`
- **Slopes** (5): `activity_slope`, `sleep_slope`, `env_slope`, `wellbeing_slope`, `event_interval_slope`
- **Recent extremes** (5): `recent_activity_min`, `recent_sleep_min`, `last_activity`, `last_sleep`, `last_env`
- **Escalation** (4): `escalation_count`, `has_escalation`, `escalation_ratio`, `first_escalation_pos`
- **Crisis** (1): `same_day_max_events`
- **Intervals** (4): `event_interval_mean`, `event_interval_std`, `event_interval_last`, `event_interval_slope`
- **Meta** (1): `total_events`
- **Static** (7): `age`, `age_risk`, `job_risk`, `persona_risk_score`, `persona_keyword_count`, `persona_health_declining`, `persona_social_withdrawing`
- **Mobility** (8): `mean/max/std_distance_from_home`, `radius_of_gyration`, `unique_cities`, `home_city_ratio`, `mobility_trend`, `location_entropy`

### 1.5 Toolformer — LLM Decides When to Use Tools (Schick et al., 2023)

**Ý tưởng gốc**: LLM tự học được khi nào cần gọi external tool (API, database,
calculator) và khi nào tự xử lý đủ. Giảm thiểu tool calls không cần thiết.

**Áp dụng trong hệ thống**: Hệ thống quyết định khi nào cần gọi LLM dựa trên
confidence level — không gọi LLM cho mọi case:

```
                                ┌──────────────────┐
                                │   Composite Score │
                                └────────┬─────────┘
                                         │
                          ┌──────────────┼──────────────┐
                          │              │              │
                     score ≥ 0.6    0.3 ≤ s < 0.6   score < 0.3
                          │              │              │
                     FLAG (high)    BORDERLINE      CLEAR (med)
                          │              │              │
                    NO LLM needed   LLM CALLED     NO LLM needed
                          │              │              │
                          │         ┌────┴────┐         │
                          │         │ LLM     │         │
                          │         │ Verifier│         │
                          │         └────┬────┘         │
                          │              │              │
                          └──────────────┼──────────────┘
                                         │
                                   FINAL DECISION
```

**Hệ thống "quyết định" gọi LLM khi**:

| Điều kiện | LLM called? | Module quyết định |
|-----------|-------------|-------------------|
| Hard rule triggered (≥2 escalations, crisis cluster) | Không | `risk/rule_engine.py` |
| Composite score ≥ 0.6 (rõ ràng flag) | Không | `risk/scorer.py` |
| Score < 0.3 (rõ ràng clear) | Không | `risk/scorer.py` |
| Score trong [0.3, 0.6) — borderline | **Có** | `verification/borderline_selector.py` |
| Confidence = "low" | **Có** | `verification/borderline_selector.py` |
| Persona vuln cao nhưng chưa flag | **Có** | `verification/borderline_selector.py` |
| Đã flag nhưng persona vuln thấp (possible false positive) | **Có** | `verification/borderline_selector.py` |

**7 tiêu chí chọn borderline** (chi tiết):

1. `|score - 0.6| ≤ 0.15` — Gần ngưỡng flag
2. `confidence == "low"` — Deterministic không tự tin
3. `persona_vuln ∈ {high, critical} AND not flagged` — Persona gợi ý rủi ro
4. `persona_warnings ≥ 3 AND not flagged` — Nhiều warning signals
5. `activity_drift < -8 AND escalation=0 AND not flagged` — Activity giảm mạnh nhưng chưa escalation
6. `sleep_drift < -10 AND escalation=0 AND not flagged` — Sleep giảm mạnh
7. `flagged AND persona_vuln=low AND no warnings` — Có thể false positive

Đây chính là tinh thần Toolformer: không gọi tool (LLM) khi không cần thiết,
chỉ gọi khi deterministic logic "không chắc".

---

## 2. Kiến trúc tổng thể

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           PIPELINE ORCHESTRATOR                             │
│                        pipelines/run_phase2.py                             │
│                                                                             │
│  init_session() ──────────────────────────────────────────── flush_traces() │
│       │                                                          │          │
│  ┌────▼──────────────────────────────────────────────────────────▼────┐     │
│  │                        10-STEP WORKFLOW                           │     │
│  │                                                                    │     │
│  │  ┌──────┐  ┌─────────┐  ┌────────┐  ┌──────────┐  ┌───────┐     │     │
│  │  │OBSERVE│→│ PROFILE  │→│ REASON │→│ REMEMBER │→│ SCORE │     │     │
│  │  └──────┘  └─────────┘  └────────┘  └──────────┘  └───┬───┘     │     │
│  │                                                        │         │     │
│  │  ┌──────────┐  ┌────────┐  ┌─────────┐  ┌───────┐  ┌──▼────┐   │     │
│  │  │  OUTPUT  │←│ MERGE  │←│VERIFY-L │←│SELECT │←│VERIFY-D│   │     │
│  │  └──────────┘  └────────┘  └─────────┘  └───────┘  └───────┘   │     │
│  └────────────────────────────────────────────────────────────────────┘     │
└─────────────────────────────────────────────────────────────────────────────┘

LAYER DEPENDENCIES:

┌──────────────────┐
│   config.py       │ ← Env vars + YAML config
└────────┬─────────┘
         │
  ┌──────▼──────────────────────────────────────────────────┐
  │                    DATA LAYER                           │
  │  data/loaders.py ─── data/joiner.py ─── schemas/types  │
  └────────┬────────────────────────────────────────────────┘
           │
  ┌────────▼────────────────────────────────────────────────┐
  │                  FEATURE LAYER                          │
  │  features/static ─── features/temporal ─── features/mob │
  └────────┬────────────────────────────────────────────────┘
           │
  ┌────────▼────────────────────────────────────────────────┐
  │                  MEMORY LAYER                           │
  │  memory/citizen_memory ────── memory/reflection_store   │
  └────────┬────────────────────────────────────────────────┘
           │
  ┌────────▼────────────────────────────────────────────────┐
  │                  RISK LAYER                             │
  │  risk/rule_engine ─────────── risk/scorer               │
  └────────┬────────────────────────────────────────────────┘
           │
  ┌────────▼────────────────────────────────────────────────┐
  │               VERIFICATION LAYER                        │
  │  verifier ── borderline_selector ── summary_builder     │
  │                      │                                   │
  │               llm_verifier (calls LLM)                  │
  └────────┬─────────────┼──────────────────────────────────┘
           │             │
  ┌────────▼─────────────▼──────────────────────────────────┐
  │                   LLM LAYER                             │
  │  ┌──────────────────────────────────────────────────┐   │
  │  │  llm/client.py (abstraction chung)               │   │
  │  │    ↓ cache hit? → return                         │   │
  │  │    ↓ tracing on? → openrouter_langchain_client   │   │
  │  │    ↓ fallback → direct HTTP requests             │   │
  │  └──────────────────────────────────────────────────┘   │
  │  ┌──────────────────────────────────────────────────┐   │
  │  │  llm/openrouter_langchain_client.py              │   │
  │  │  (DUY NHẤT import LangChain + ChatOpenAI)        │   │
  │  └──────────────────────────────────────────────────┘   │
  │  ┌──────────────────────────────────────────────────┐   │
  │  │  llm/langfuse_tracing.py                         │   │
  │  │  (DUY NHẤT import langfuse SDK)                  │   │
  │  └──────────────────────────────────────────────────┘   │
  │  llm/cache.py ─── llm/prompts.py ─── llm/persona_ext   │
  └─────────────────────────────────────────────────────────┘
```

---

## 3. Chi tiết từng module

### 3.1 Data Layer

#### `schemas/types.py` — Domain Dataclasses

```python
@dataclass
class UserProfile:        # user_id, names, birth_year, job, city, lat/lng
class StatusEvent:        # event_id, citizen_id, type, activity, sleep, env, timestamp
class LocationPing:       # user_id, timestamp, lat/lng, city
class PersonaPriors:      # mobility, health, social, risk_keywords, estimated_risk
class CitizenRecord:      # profile + events[] + locations[] + persona_text + persona_priors
class CitizenMemory:      # baseline/recent + drifts + persona_risk + verifier_notes
class RiskScoreResult:    # citizen_id, hard_rule, composite, flag, confidence, reasons[]
```

#### `data/loaders.py` — Đọc 4 nguồn dữ liệu

| Source | Format | Loader |
|--------|--------|--------|
| `status.csv` | CSV | `load_status()` → `StatusEvent[]` |
| `users.json` | JSON | `load_users()` → `UserProfile[]` |
| `locations.json` | JSON | `load_locations()` → `LocationPing[]` |
| `personas.md` | Markdown | `load_personas()` → `Dict[citizen_id, text]` |

#### `data/joiner.py` — Ghép hồ sơ

**Đầu vào**: 4 danh sách raw data

**Đầu ra**: `Dict[citizen_id, CitizenRecord]`

**Xử lý**: Group events/locations/persona theo citizen_id, parse persona priors
bằng regex (mobility, health, social status, risk keywords). Đếm risk keywords
→ estimated risk (0: low, 1-2: medium, 3+: high).

### 3.2 Feature Layer

#### `features/temporal_features.py` — 30+ features thời gian

Phần lõi của hệ thống. Chia timeline thành:
- **Baseline** (50% đầu) — trạng thái "bình thường" của công dân
- **Recent** (30% cuối) — trạng thái hiện tại

**Linear regression slopes** — Phát hiện xu hướng dài hạn:

```python
def _slope(values):
    """Hồi quy tuyến tính đơn giản, trả về hệ số góc."""
    n = len(values)
    x = range(n)
    x_mean = (n - 1) / 2
    y_mean = sum(values) / n
    num = sum((xi - x_mean) * (yi - y_mean) for xi, yi in zip(x, values))
    den = sum((xi - x_mean) ** 2 for xi in x)
    return num / den if den != 0 else 0.0
```

**Wellbeing slope** — Chỉ số tổng hợp sức khỏe:

$$\text{wellbeing\_slope} = 0.4 \times \text{activity\_slope} + 0.3 \times \text{sleep\_slope} - 0.3 \times \text{env\_slope}$$

Giá trị âm = sức khỏe đang suy giảm.

**Escalation events** — Các sự kiện y tế nghiêm trọng:
- `emergency visit`
- `specialist consultation`
- `follow-up assessment`

#### `features/mobility_features.py` — 8 features di chuyển

**Haversine distance** — Khoảng cách great-circle:

$$d = 2R \arcsin\left(\sqrt{\sin^2\left(\frac{\Delta\phi}{2}\right) + \cos\phi_1 \cos\phi_2 \sin^2\left(\frac{\Delta\lambda}{2}\right)}\right)$$

**Radius of Gyration** — Bán kính hoạt động:

$$R_g = \sqrt{\frac{1}{N}\sum_{i=1}^{N} d_i^2}$$

trong đó $d_i$ là khoảng cách từ điểm $i$ đến tâm trung bình.

**Location entropy** — Đa dạng địa điểm (Shannon):

$$H = -\sum_{i} p_i \log_2(p_i)$$

**Mobility trend** — Xu hướng di chuyển:
- `mobility_early` = khoảng cách trung bình nửa đầu
- `mobility_late` = khoảng cách trung bình nửa sau
- `mobility_trend = late - early` (âm = thu hẹp phạm vi, đáng lo)

#### `features/static_features.py` — 7 features tĩnh

| Feature | Logic |
|---------|-------|
| `age_risk` | 0.0 (<50), 0.1 (50-64), 0.25 (65-79), 0.4 (80+) |
| `job_risk` | retired: 0.3, ride-share: 0.4, delivery: 0.3, restaurant: 0.2, default: 0.1 |
| `persona_risk_score` | low: 0.0, medium: 0.3, high: 0.7 |
| `persona_health_declining` | 1.0 nếu health status = declining |
| `persona_social_withdrawing` | 1.0 nếu social status = withdrawing |

### 3.3 Memory Layer

#### `memory/citizen_memory.py` — Bộ nhớ dọc (EHRAgent-inspired)

Mỗi công dân có file JSON riêng tại `memory/citizen_memories/{ID}.json`.
Lưu: baseline vs recent cho mỗi metric + drifts + persona risk + verifier notes.

Persist qua các lần chạy → hệ thống "nhớ" trạng thái trước đó của công dân.

#### `memory/reflection_store.py` — Bộ nhớ phản chiếu (Reflexion-inspired)

Hai loại ghi chú:
1. **Per-citizen**: Lịch sử quyết định cho từng công dân
2. **Global heuristics** (key `_global`): Kinh nghiệm rút ra, áp dụng chung

**Luồng hoạt động**:

```
Run N:   LLM verifier → decision + reasoning → add_reflection()
                                                    │
                                                    ▼
         Reflection store ← new note (per-citizen + global heuristic)

Run N+1: get_citizen_context() → last 3 citizen notes + last 5 global heuristics
                                    │
                                    ▼
         → Đưa vào prompt LLM verifier → Quyết định tốt hơn
```

### 3.4 Risk Layer

#### `risk/rule_engine.py` — 4 Hard Rules

Rules chạy trước, auto-flag với confidence=high:

| Rule | Điều kiện | Lý do |
|------|-----------|-------|
| 1 | `escalation_count ≥ 2` | Nhiều sự kiện y tế nghiêm trọng |
| 2 | `has_escalation AND activity_slope < -0.3` | Escalation + xu hướng giảm |
| 3 | `last_activity < 25 AND last_sleep < 30` | Mức critical |
| 4 | `same_day_max_events ≥ 2 AND escalation_count ≥ 1` | Dồn dập sự kiện |

Nếu bất kỳ rule nào match → `hard_rule_triggered=True`, `composite_score=1.0`,
hệ thống KHÔNG gọi LLM cho case này.

#### `risk/scorer.py` — Composite Scoring đa lớp

**Layer 1**: Hard rules (nếu match → return ngay)

**Layer 2**: Composite score (0–1):

$$\text{score} = \sum_{i} w_i \cdot c_i$$

| Component $c_i$ | Weight $w_i$ | Tính toán |
|-----------------|--------------|-----------|
| `activity_det` | 0.20 | normalize(-activity_drift, [0, 30]) |
| `sleep_det` | 0.12 | normalize(-sleep_drift, [0, 20]) |
| `env_inc` | 0.12 | normalize(+env_drift, [0, 30]) |
| `slope_risk` | 0.15 | normalize(-activity_slope, [0, 2]) |
| `esc_score` | 0.18 | min(escalation_count / 3, 1.0) |
| `freq_accel` | 0.05 | normalize(-event_interval_slope, [0, 5]) |
| `mob_contract` | 0.08 | normalize(-mobility_trend, [0, 5]) |
| `persona_score` | 0.10 | low: 0 / medium: 0.3 / high: 0.7 |

**Layer 3**: Decision thresholds:

| Score range | Flag | Confidence |
|-------------|------|------------|
| ≥ 0.6 | True | medium |
| [0.3, 0.6) + persona declining/withdrawing | True | low |
| [0.3, 0.6) + persona ok | False | low |
| < 0.3 | False | medium |

**Boost** (edge case): `NOT flagged AND activity_slope < -0.5 AND env_slope > 0.5
AND last_activity < 35` → flag=True, confidence=low.

### 3.5 Verification Layer

#### `verification/verifier.py` — Deterministic Verification

**Cho công dân đã flag**:
- Đếm multi-signal agreement (activity_drift<-5, env_drift>10, escalation≥1,
  activity_slope<-0.3, persona_declining, persona_withdrawing)
- ≥ 3 signals → nâng confidence
- ≤ 1 signal AND không hard rule → bỏ flag (likely noise)

**Cho công dân chưa flag**:
- Nếu persona declining + withdrawing + activity_slope < -0.2 → flag (escalate)

#### `verification/borderline_selector.py` — Chọn ca cho LLM

7 tiêu chí (xem phần Toolformer ở trên). Output: `List[(citizen_id, reasons)]`.

#### `verification/summary_builder.py` — Tóm tắt an toàn

Tạo dict chứa features tổng hợp để gửi cho LLM. **Không chứa**:
- Tên thật
- Tọa độ GPS
- Raw event data
- Thông tin nhận dạng cá nhân

Chỉ chứa: age_group, persona risk level, aggregated baselines/recent,
slopes, escalation count, composite score, reflection context.

#### `verification/llm_verifier.py` — LLM Verification + Merge Policy

**Gọi LLM cho mỗi borderline case** → nhận JSON response:

```json
{
  "recommendation": "flag",
  "confidence": "medium",
  "reasoning": "Consistent activity and sleep decline...",
  "memory_note": "Citizens with gradual decline + retired status..."
}
```

**Merge policy** (bảo toàn quyết định hard rule):
- Hard rule + confidence high → **KHÔNG** cho LLM ghi đè
- Borderline → LLM có thể nâng hoặc hạ flag
- LLM fail → giữ nguyên quyết định deterministic

### 3.6 LLM Layer — Kiến trúc tách biệt

**Nguyên tắc cốt lõi**: Business logic KHÔNG import LangChain. LangChain chỉ tồn
tại trong 1 file adapter duy nhất.

```
   Business logic                LLM Abstraction              Adapters
┌─────────────────┐         ┌────────────────────┐      ┌──────────────────┐
│ persona_extractor│────────▶│   llm/client.py    │──┬──▶│ openrouter_      │
│ llm_verifier     │         │  complete(prompt)  │  │   │ langchain_client │
└─────────────────┘         └────────────────────┘  │   │ (ChatOpenAI)     │
                                                     │   └────────┬─────────┘
                                                     │            │
                                                     │   ┌────────▼─────────┐
                                                     │   │ langfuse_tracing  │
                                                     │   │ (CallbackHandler) │
                                                     │   └──────────────────┘
                                                     │
                                                     └──▶ Direct HTTP (fallback)
```

#### `llm/client.py` — Router thông minh

```python
def complete(prompt, system, ..., trace_name) -> Optional[str]:
    # 1. LLM disabled? → return None
    # 2. Cache hit? → return cached
    # 3. Tracing enabled? → route to LangChain adapter
    # 4. LangChain failed? → fallback to direct HTTP
    # 5. All retries failed? → return None
```

Direct HTTP mode: retry với exponential backoff (2^attempt seconds),
handle rate limiting (HTTP 429), timeout 30s.

#### `llm/openrouter_langchain_client.py` — LangChain Adapter

**File DUY NHẤT import `langchain_openai.ChatOpenAI`**.

```python
def invoke(prompt, system, temperature, max_tokens, trace_name) -> Optional[str]:
    model = ChatOpenAI(
        model=cfg.OPENROUTER_MODEL,
        openai_api_key=cfg.OPENROUTER_API_KEY,
        openai_api_base="https://openrouter.ai/api/v1",
    )

    handler = create_callback_handler(session_id, trace_name)
    config = {"callbacks": [handler], "metadata": {"langfuse_session_id": session_id}}

    response = model.invoke([SystemMessage(...), HumanMessage(...)], config=config)
    return response.content
```

#### `llm/langfuse_tracing.py` — Tracing Singleton

**File DUY NHẤT import `langfuse` SDK**.

| Function | Mô tả |
|----------|-------|
| `generate_session_id()` | `{TEAM_NAME}-{ULID}` |
| `get_langfuse_client()` | Singleton Langfuse instance |
| `create_callback_handler()` | `CallbackHandler` cho LangChain |
| `init_session()` | Tạo session ID mới |
| `get_session_id()` | Lấy session ID hiện tại |
| `flush()` | Gửi hết pending traces |

**Lazy imports**: `langfuse` và `ulid` được import lazy → nếu thiếu package,
hệ thống vẫn chạy được (graceful degradation).

#### `llm/cache.py` — File-based Cache

Key: `SHA256(model + "|" + system + "|" + prompt)[:24]`

Mỗi cached response = 1 file JSON tại `memory/llm_cache/{hash}.json`.
Tránh gọi LLM lặp lại cho cùng input — tiết kiệm chi phí và thời gian.

#### `llm/prompts.py` — 4 Prompt Templates

| Template | Mục đích |
|----------|---------|
| `PERSONA_EXTRACTION` | Parse persona markdown → structured JSON |
| `BORDERLINE_VERIFICATION` | Quyết định flag/no_flag cho borderline case |
| `REFLECTION_NOTE` | Extract heuristic từ reasoning |
| `EXPLANATION` | Giải thích quyết định (reporting) |

### 3.7 Langfuse Tracing — Luồng hoàn chỉnh

```
pipelines/run_phase2.py
    │
    ├── init_session()                      ← Tạo session_id: "VNBrain2-{ULID}"
    │
    ├── run_pipeline(level_1, session_id)
    │       │
    │       ├── persona_extractor.extract()
    │       │       └── client.complete(trace_name="persona-extraction")
    │       │               └── langchain_client.invoke()
    │       │                       └── CallbackHandler(session_id) ──▶ Langfuse
    │       │
    │       ├── llm_verifier.verify()
    │       │       └── client.complete(trace_name="borderline-verification")
    │       │               └── langchain_client.invoke()
    │       │                       └── CallbackHandler(session_id) ──▶ Langfuse
    │       │
    │       └── _save_run_metadata(session_id, ...)
    │
    ├── run_pipeline(level_2, session_id)   ← Cùng session_id
    │       └── ...
    │
    ├── run_pipeline(level_3, session_id)   ← Cùng session_id
    │       └── ...
    │
    └── flush_traces()                      ← Gửi hết traces cho Langfuse
```

**Run metadata** được lưu tại `outputs/runs/run_metadata.json`:

```json
[
  {
    "timestamp": "2026-04-15T10:30:00.123456",
    "session_id": "VNBrain2-01JSHP7K...",
    "level": "level_1",
    "llm_enabled": true,
    "tracing_enabled": true,
    "llm_calls": 8,
    "citizens_total": 50,
    "citizens_flagged": 7,
    "flagged_ids": ["AXWRAMKB", "DBJFADVJ", ...]
  }
]
```

---

## 4. Luồng dữ liệu end-to-end

### 4.1 Phase 1 (Deterministic)

```
status.csv ──┐
users.json ──┤                 ┌─────────────┐      ┌───────────┐
locations.json┤──▶ join_data ──▶│  43+ feats  │──▶──│  scoring  │
personas.md ──┘    (CitizenRec) │  per citizen │     │ hard rules│
                                └──────┬──────┘     │ composite │
                                       │            └─────┬─────┘
                                  build_memory            │
                                       │            ┌─────▼─────┐
                                  save to disk      │  verify   │
                                                    │ consistency│
                                                    └─────┬─────┘
                                                          │
                                                    flagged IDs
                                                          │
                                                  submission.txt
```

### 4.2 Phase 2 (LLM-Assisted)

```
Phase 1 flow
      │
      ▼
┌───────────────┐    ┌──────────────┐    ┌───────────────┐
│ Persona LLM   │    │  Borderline  │    │  LLM Verifier │
│ (or heuristic)│    │  Selector    │    │  (per case)   │
└───────┬───────┘    └──────┬───────┘    └───────┬───────┘
        │                   │                     │
        ▼                   ▼                     ▼
  persona_profiles    borderline_cases     verifier_results
        │                   │                     │
        └───────────────────┴─────────────────────┘
                            │
                      ┌─────▼──────┐
                      │   MERGE    │
                      │ + reflect  │
                      └─────┬──────┘
                            │
                      flagged IDs
                            │
                      submission.txt
                      run_metadata.json
```

---

## 5. Fallback & Graceful Degradation

Hệ thống được thiết kế để KHÔNG BAO GIỜ crash do thiếu LLM:

| Tình huống | Hành vi |
|------------|---------|
| `--no-llm` flag | Phase 1 thuần túy, không gọi LLM |
| `LLM_ENABLED=false` | Tương tự `--no-llm` |
| Thiếu `OPENROUTER_API_KEY` | Log warning, return None, dùng heuristic |
| LLM timeout / rate limit | Retry 3 lần, backoff, rồi fallback |
| LLM trả JSON sai format | Log warning, giữ quyết định deterministic |
| Thiếu Langfuse keys | Tracing tắt, LLM vẫn chạy qua direct HTTP |
| `langfuse` package thiếu | Log warning, chạy không tracing |
| `langchain` package thiếu | Fallback sang direct HTTP requests |

---

## 6. Tài liệu tham khảo (Papers)

1. **ReWOO**: Xu, B., et al. (2023). *"ReWOO: Decoupling Reasoning from Observations for Efficient Augmented Language Models."* arXiv:2305.18323.

2. **ReAct**: Yao, S., et al. (2023). *"ReAct: Synergizing Reasoning and Acting in Language Models."* ICLR 2023. arXiv:2210.03629.

3. **Reflexion**: Shinn, N., et al. (2023). *"Reflexion: Language Agents with Verbal Reinforcement Learning."* NeurIPS 2023. arXiv:2303.11366.

4. **EHRAgent**: Shi, W., et al. (2024). *"EHRAgent: Code Empowers Large Language Models for Few-shot Complex Tabular Reasoning on Electronic Health Records."* arXiv:2401.07128.

5. **Toolformer**: Schick, T., et al. (2023). *"Toolformer: Language Models Can Teach Themselves to Use Tools."* NeurIPS 2023. arXiv:2302.04761.
