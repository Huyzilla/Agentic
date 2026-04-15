# Luồng Code Chi Tiết — MirrorLife Pipeline

Tài liệu này trace qua từng dòng code thực thi, mô tả chính xác input/output
của mỗi bước, các hàm được gọi, và dữ liệu chảy qua pipeline như thế nào.

---

## Mục lục

1. [Entry Point](#1-entry-point)
2. [Step 1: OBSERVE — Đọc dữ liệu](#2-step-1-observe)
3. [Step 2: PROFILE — Trích xuất persona](#3-step-2-profile)
4. [Step 3: REASON — Tính features](#4-step-3-reason)
5. [Step 4: REMEMBER — Xây dựng bộ nhớ](#5-step-4-remember)
6. [Step 5: SCORE — Chấm điểm rủi ro](#6-step-5-score)
7. [Step 6: VERIFY-D — Xác minh deterministic](#7-step-6-verify-d)
8. [Step 7: SELECT — Chọn ca borderline](#8-step-7-select)
9. [Step 8: VERIFY-L — LLM xác minh](#9-step-8-verify-l)
10. [Step 9: MERGE — Gộp quyết định](#10-step-9-merge)
11. [Step 10: OUTPUT — Ghi kết quả](#11-step-10-output)
12. [Phase 1 vs Phase 2](#12-phase-1-vs-phase-2)
13. [Cấu trúc dữ liệu qua từng bước](#13-cấu-trúc-dữ-liệu-qua-từng-bước)

---

## 1. Entry Point

### Command line

```bash
python -m pipelines.run_phase2 --level 1
```

### `pipelines/run_phase2.py::main()`

```
Input:  CLI args (--level, --no-llm, --max-llm-calls, --data-dir, --output)
Output: File submissions tại outputs/level_N_submission.txt
```

**Luồng thực thi**:

```python
def main():
    # 1. Parse CLI arguments
    args = parser.parse_args()
    use_llm = not args.no_llm

    # 2. Khởi tạo tracing session (1 session cho TOÀN BỘ run)
    session_id = init_session()
    #   → Gọi llm/langfuse_tracing.py::init_session()
    #   → Tạo ID: "{TEAM_NAME}-{ULID}" (vd: "VNBrain2-01JSHP7K...")
    #   → Lưu vào biến global _session_id

    # 3. Chạy pipeline cho từng level
    try:
        levels = [args.level] if args.level else [1, 2, 3]
        for lv in levels:
            data_dir = PROJECT_ROOT / f"public_lev_{lv}"
            flagged = run_pipeline(
                data_dir, f"level_{lv}",
                use_llm=use_llm,
                max_llm_calls=args.max_llm_calls,
                session_id=session_id,  # CÙNG session cho mọi level
            )
            write_submission(flagged, OUTPUTS_DIR / f"level_{lv}_submission.txt")
    finally:
        # 4. Flush Langfuse traces (luôn chạy, kể cả khi có exception)
        if cfg.TRACING_ENABLED:
            flush_traces()
```

---

## 2. Step 1: OBSERVE — Đọc dữ liệu

### Hàm gọi

```
run_pipeline() → load_level(data_dir) → join_citizen_data(events, users, locations, personas)
```

### `data/loaders.py::load_level(data_dir)`

```
Input:  Path tới thư mục dữ liệu (vd: public_lev_1/)
Output: Tuple[List[StatusEvent], Dict[str, UserProfile], List[LocationPing], Dict[str, str]]
```

**4 hàm con**:

| Hàm | File đọc | Input format | Output |
|-----|----------|--------------|--------|
| `load_status(path/"status.csv")` | CSV | Cột: EventID, CitizenID, EventType, PhysicalActivityIndex, SleepQualityIndex, EnvironmentalExposureLevel, Timestamp | `List[StatusEvent]` |
| `load_users(path/"users.json")` | JSON | Array of {user_id, first_name, last_name, birth_year, job, residence: {city, lat, lng}} | `Dict[user_id → UserProfile]` |
| `load_locations(path/"locations.json")` | JSON | Array of {user_id, timestamp, lat, lng, city} | `List[LocationPing]` |
| `load_personas(path/"personas.md")` | Markdown | Các section `## CITIZEN_ID` | `Dict[citizen_id → full_text]` |

**Ví dụ status.csv**:
```csv
EventID,CitizenID,EventType,PhysicalActivityIndex,SleepQualityIndex,EnvironmentalExposureLevel,Timestamp
1,AXWRAMKB,routine check-up,65,58,32,2025-03-15
2,AXWRAMKB,emergency visit,42,38,55,2025-08-20
```

**Ví dụ personas.md**:
```markdown
## AXWRAMKB
**Age:** 72
**Mobility:** Low
**Health Behavior:** Declining — reports fatigue, weight loss
**Social Pattern:** Withdrawing — cancelling plans, isolated
```

### `data/joiner.py::join_citizen_data(events, users, locations, personas)`

```
Input:
  events:    List[StatusEvent]        — tất cả events của mọi citizen
  users:     Dict[str, UserProfile]   — user profiles
  locations: List[LocationPing]       — tất cả location pings
  personas:  Dict[str, str]           — persona markdown text

Output: Dict[citizen_id → CitizenRecord]
```

**Logic chi tiết**:

```python
def join_citizen_data(events, users, locations, personas):
    # 1. Group events theo citizen_id
    events_by_cid = defaultdict(list)
    for e in events:
        events_by_cid[e.citizen_id].append(e)

    # 2. Group locations theo user_id
    locs_by_uid = defaultdict(list)
    for l in locations:
        locs_by_uid[l.user_id].append(l)

    # 3. Tạo CitizenRecord per citizen
    citizens = {}
    for cid, user in users.items():
        citizen_events = sorted(events_by_cid.get(cid, []), key=lambda e: e.timestamp)
        citizen_locs = sorted(locs_by_uid.get(cid, []), key=lambda l: l.timestamp)
        persona_text = personas.get(cid, "")

        # 4. Parse persona priors bằng regex (KHÔNG dùng LLM)
        persona_priors = _parse_persona_priors(persona_text)

        citizens[cid] = CitizenRecord(
            citizen_id=cid,
            profile=user,
            events=citizen_events,       # sorted by timestamp
            locations=citizen_locs,      # sorted by timestamp
            persona_text=persona_text,
            persona_priors=persona_priors,
        )
    return citizens
```

**`_parse_persona_priors(text)` — Regex extraction**:

```
Input:  str — raw persona markdown
Output: PersonaPriors dataclass
```

| Field | Regex pattern | Mapping |
|-------|--------------|---------|
| `mobility_level` | `\*\*Mobility:\*\*\s*(.+)` | "very low"→very_low, "low"→low, "moderate"→moderate, "high"→high |
| `health_status` | `\*\*Health Behavior:\*\*\s*(.+)` | chứa "declining"→declining, "stable"→stable, default→healthy |
| `social_status` | `\*\*Social Pattern:\*\*\s*(.+)` | chứa "withdrawing"→withdrawing, "isolated"→isolated, default→stable |
| `risk_keywords` | Scan cả text | 25 keywords: withdrawing, declining, fatigue, pain, sleep issues, skipping, cancelled, isolated, weight loss, avoids, irregular, stopped, erratic, exhausted, run-down, alcohol, trouble sleeping, distracted, chest tightness, appetite loss, energy drinks, back pain, poorly, headaches, tired |
| `estimated_risk` | Dựa trên keyword count | 0→low, 1-2→medium, 3+→high |

**Output Step 1**:

```python
citizens: Dict[str, CitizenRecord]
# vd: {"AXWRAMKB": CitizenRecord(citizen_id="AXWRAMKB", profile=UserProfile(...),
#       events=[StatusEvent(...), ...], locations=[LocationPing(...), ...],
#       persona_text="...", persona_priors=PersonaPriors(...))}

personas: Dict[str, str]
# vd: {"AXWRAMKB": "**Age:** 72\n**Mobility:** Low\n..."}
```

---

## 3. Step 2: PROFILE — Trích xuất persona (LLM hoặc heuristic)

### Hàm gọi

```
run_pipeline() → extract_persona_profiles(personas)
```

### `llm/persona_extractor.py::extract_persona_profiles(personas)`

```
Input:  Dict[citizen_id → persona_text]   (50 citizens × ~200 chars mỗi persona)
Output: Dict[citizen_id → profile_dict]
```

**Luồng cho MỖI citizen**:

```python
for cid, text in personas.items():
    # 1. Check cache file (outputs/cache/persona_profiles.json)
    if cid in cache:
        results[cid] = cache[cid]    # ← Không gọi LLM
        continue

    # 2. Thử LLM (nếu LLM_ENABLED AND ENABLE_PERSONA_LLM)
    if cfg.LLM_ENABLED and cfg.ENABLE_PERSONA_LLM:
        profile = _llm_extract(text)  # ← Gọi LLM
        if profile is not None:
            results[cid] = profile
            cache[cid] = profile      # ← Lưu cache
            continue

    # 3. Fallback: heuristic regex
    profile = _heuristic_extract(text)
    results[cid] = profile
    cache[cid] = profile
```

### `_llm_extract(persona_text)` — Đường LLM

```
Input:  str — persona text
Output: Optional[dict] — parsed profile hoặc None nếu fail
```

```python
def _llm_extract(persona_text):
    # 1. Format prompt từ template PERSONA_EXTRACTION
    prompt = PERSONA_EXTRACTION.format(persona_text=persona_text)

    # 2. Gọi LLM qua abstraction
    response = llm_client.complete(
        prompt,
        system="You are a health-risk analysis assistant. Return only valid JSON.",
        temperature=0.05,
        max_tokens=400,
        trace_name="persona-extraction",   # ← Langfuse trace name
    )

    # 3. Parse JSON response (xử lý markdown fences ```json...```)
    # 4. Validate required keys: expected_mobility_level, health_vulnerability_level,
    #    known_warning_signals
    # 5. Return parsed dict hoặc None nếu invalid
```

**LLM expected output**:

```json
{
  "expected_mobility_level": "low",
  "expected_social_regularity": "low",
  "expected_travel_frequency": "rare",
  "health_vulnerability_level": "high",
  "baseline_risk_hints": ["lives alone", "retired", "elderly (75+)"],
  "known_warning_signals": ["fatigue", "weight loss", "cancelling plans"]
}
```

### `_heuristic_extract(persona_text)` — Đường regex fallback

```
Input:  str — persona text
Output: dict — luôn trả về (không bao giờ fail)
```

Sử dụng regex tương tự `_parse_persona_priors()` nhưng chi tiết hơn:
- Mobility: regex match `**Mobility:**` → map text
- Travel: keyword scanning (multiple international → very_frequent, never → never, etc.)
- Social: keyword scanning (isolated, withdrawing, etc.)
- Warning signals: scan 25 keywords
- Health vulnerability: 0 warnings→low, 1-2→moderate, 3+→high
- Risk hints: "lives alone", "retired", age≥75, "irregular", "chronic"

**Output Step 2**:

```python
persona_profiles: Dict[str, dict]
# vd: {"AXWRAMKB": {
#   "expected_mobility_level": "low",
#   "health_vulnerability_level": "high",
#   "known_warning_signals": ["fatigue", "weight loss"],
#   "baseline_risk_hints": ["retired", "lives alone"],
#   ...
# }}
```

---

## 4. Step 3: REASON — Tính features

### Hàm gọi

```python
for cid, citizen in citizens.items():
    static_feats[cid]   = compute_static_features(citizen)
    temporal_feats[cid]  = compute_temporal_features(citizen)
    mobility_feats[cid]  = compute_mobility_features(citizen)
```

### `features/static_features.py::compute_static_features(citizen)`

```
Input:  CitizenRecord (profile + persona_priors)
Output: Dict[str, float] — 7 features
```

| Key | Tính toán | Ví dụ |
|-----|-----------|-------|
| `age` | `2026 - birth_year` | 72 |
| `age_risk` | 0.0 (<50), 0.1 (50-64), 0.25 (65-79), 0.4 (80+) | 0.25 |
| `job_risk` | Tra bảng: retired=0.3, ride-share=0.4, delivery=0.3, restaurant=0.2, default=0.1 | 0.3 |
| `persona_risk_score` | low=0.0, medium=0.3, high=0.7 | 0.7 |
| `persona_keyword_count` | `float(persona_priors.risk_keyword_count)` | 5.0 |
| `persona_health_declining` | 1.0 nếu health_status=="declining", else 0.0 | 1.0 |
| `persona_social_withdrawing` | 1.0 nếu social_status=="withdrawing", else 0.0 | 1.0 |

### `features/temporal_features.py::compute_temporal_features(citizen)`

```
Input:  CitizenRecord (events sorted by timestamp)
Output: Dict[str, float] — 30+ features
```

**Chia timeline**:

```
Events: [e1, e2, e3, e4, e5, e6, e7, e8, e9, e10]
         ├────── baseline (50%) ──────┤     ├── recent (30%) ──┤
         e1  e2  e3  e4  e5               e8  e9  e10
                                          ├─ rolling (3) ─┤
                                          e8  e9  e10
```

**Danh sách features đầy đủ**:

```python
{
    # Baselines — trung bình 50% events đầu
    "baseline_activity": 65.3,           # mean(activity[0:5])
    "baseline_sleep": 58.2,              # mean(sleep[0:5])
    "baseline_env": 32.1,               # mean(env[0:5])
    "baseline_event_interval_days": 21.5, # mean(intervals giữa 5 events đầu)

    # Recent — trung bình 30% events cuối
    "recent_activity": 42.1,             # mean(activity[-3:])
    "recent_sleep": 38.5,               # mean(sleep[-3:])
    "recent_env": 55.8,                 # mean(env[-3:])
    "recent_event_interval_days": 12.3,  # mean(intervals giữa 3 events cuối)

    # Drifts — recent - baseline
    "activity_drift": -23.2,             # recent_activity - baseline_activity
    "sleep_drift": -19.7,               # recent_sleep - baseline_sleep
    "env_drift": 23.7,                  # recent_env - baseline_env

    # Rolling — 3 events cuối cùng
    "rolling_activity_mean": 40.5,       # mean(activity[-3:])
    "rolling_sleep_mean": 37.2,          # mean(sleep[-3:])
    "rolling_activity_std": 8.3,         # std(activity[-3:])

    # Deltas — thay đổi liên tiếp gần nhất
    "activity_delta_last": -5.2,         # activity[-1] - activity[-2]
    "sleep_delta_last": -3.1,            # sleep[-1] - sleep[-2]

    # Slopes — hệ số góc hồi quy tuyến tính (toàn timeline)
    "activity_slope": -1.85,             # _slope(all activity values)
    "sleep_slope": -1.23,               # _slope(all sleep values)
    "env_slope": 0.95,                  # _slope(all env values)
    "wellbeing_slope": -1.03,           # 0.4*act_slope + 0.3*sleep_slope - 0.3*env_slope
    "event_interval_slope": -0.5,        # _slope(all interval values)

    # Recent extremes
    "recent_activity_min": 35.0,         # min(activity[-3:])
    "recent_sleep_min": 30.0,            # min(sleep[-3:])
    "last_activity": 38.0,              # activity[-1]
    "last_sleep": 35.0,                 # sleep[-1]
    "last_env": 60.0,                   # env[-1]

    # Escalation events (emergency visit, specialist consultation, follow-up assessment)
    "escalation_count": 3,               # đếm events có type trong danh sách
    "has_escalation": 1,                 # 1 nếu escalation_count > 0
    "escalation_ratio": 0.3,            # escalation_count / total_events
    "first_escalation_pos": 0.4,         # vị trí normalized (0=đầu, 1=cuối)

    # Same-day clustering (dấu hiệu khủng hoảng)
    "same_day_max_events": 2,            # max events cùng 1 ngày

    # Event intervals
    "event_interval_mean": 18.5,         # mean(tất cả intervals)
    "event_interval_std": 12.3,          # std(tất cả intervals)
    "event_interval_last": 7.0,          # interval cuối cùng (ngày)
    "event_interval_slope": -0.5,        # slope của intervals

    # Meta
    "total_events": 10,
}
```

### `features/mobility_features.py::compute_mobility_features(citizen)`

```
Input:  CitizenRecord (locations sorted by timestamp + profile home lat/lng)
Output: Dict[str, float] — 8-11 features
```

```python
{
    # Khoảng cách từ nhà (Haversine, km)
    "mean_distance_from_home": 12.5,     # trung bình d(loc, home) cho mọi ping
    "max_distance_from_home": 85.3,      # max d(loc, home)
    "std_distance_from_home": 15.2,      # std d(loc, home)

    # Bán kính hoạt động
    "radius_of_gyration": 18.7,          # sqrt(mean(d(loc, center)^2))

    # Đa dạng địa điểm
    "unique_cities": 5,                  # số cities khác nhau
    "home_city_ratio": 0.65,             # % pings tại home city

    # Xu hướng di chuyển
    "mobility_early": 15.2,              # mean distance nửa đầu pings
    "mobility_late": 8.3,               # mean distance nửa sau pings
    "mobility_trend": -6.9,             # late - early (ÂM = thu hẹp, đáng lo)

    # Entropy địa điểm (Shannon entropy, grid 0.01 degree ≈ 1km)
    "location_entropy": 2.3,             # -Σ(p × log2(p))
}
```

**Output Step 3**:

```python
static_feats:   Dict[str, Dict[str, float]]   # {cid: {7 features}}
temporal_feats: Dict[str, Dict[str, float]]   # {cid: {30+ features}}
mobility_feats: Dict[str, Dict[str, float]]   # {cid: {8-11 features}}
```

---

## 5. Step 4: REMEMBER — Xây dựng bộ nhớ

### Hàm gọi

```python
# 4a. Build citizen memory
for cid in citizens:
    persona_risk = citizens[cid].persona_priors.estimated_risk
    memories[cid] = build_memory(cid, temporal_feats[cid], persona_risk)

# 4b. Load reflection store
reflection_store = load_reflections()
```

### `memory/citizen_memory.py::build_memory(citizen_id, temporal_feats, persona_risk)`

```
Input:
  citizen_id:     str
  temporal_feats: Dict[str, float]  — output từ Step 3
  persona_risk:   str               — "low" | "medium" | "high"

Output: CitizenMemory dataclass
```

```python
def build_memory(citizen_id, temporal_feats, persona_risk):
    return CitizenMemory(
        citizen_id=citizen_id,
        baseline_activity=temporal_feats.get("baseline_activity", 0),
        baseline_sleep=temporal_feats.get("baseline_sleep", 0),
        baseline_env=temporal_feats.get("baseline_env", 0),
        baseline_event_interval_days=temporal_feats.get("baseline_event_interval_days", 0),
        recent_activity=temporal_feats.get("recent_activity", 0),
        recent_sleep=temporal_feats.get("recent_sleep", 0),
        recent_env=temporal_feats.get("recent_env", 0),
        recent_event_interval_days=temporal_feats.get("recent_event_interval_days", 0),
        activity_drift=temporal_feats.get("activity_drift", 0),
        sleep_drift=temporal_feats.get("sleep_drift", 0),
        env_drift=temporal_feats.get("env_drift", 0),
        persona_risk=persona_risk,
    )
```

**Persist**: Mỗi memory được lưu thành file JSON riêng tại `memory/citizen_memories/{ID}.json`.

### `memory/reflection_store.py::load_reflections()`

```
Input:  None (đọc từ predefined path)
Output: Dict[str, List[dict]] — reflection store
```

Đọc file `outputs/memory/reflections.json`. Nếu chưa có → trả `{}`.

**Output Step 4**:

```python
memories: Dict[str, CitizenMemory]       # {cid: CitizenMemory(...)}
reflection_store: Dict[str, List[dict]]  # {"AXWRAMKB": [...], "_global": [...]}
```

---

## 6. Step 5: SCORE — Chấm điểm rủi ro

### Hàm gọi

```python
for cid in citizens:
    decisions[cid] = compute_risk_score(
        cid, temporal_feats[cid], mobility_feats[cid], static_feats[cid]
    )
```

### `risk/scorer.py::compute_risk_score(citizen_id, temporal, mobility, static)`

```
Input:
  citizen_id: str
  temporal:   Dict[str, float]  — 30+ features
  mobility:   Dict[str, float]  — 8-11 features
  static:     Dict[str, float]  — 7 features

Output: RiskScoreResult dataclass
```

**Layer 1 — Hard Rules** (`risk/rule_engine.py::apply_hard_rules`):

```python
def apply_hard_rules(citizen_id, temporal) -> Optional[RiskScoreResult]:
    # Rule 1: ≥2 escalation events
    if temporal["escalation_count"] >= 2:  # HARD_FLAG_ESCALATION_COUNT=2
        return RiskScoreResult(citizen_id, hard_rule_triggered=True,
                               composite_score=1.0, flag=True, confidence="high",
                               reasons=["HARD RULE: Multiple escalation events"])

    # Rule 2: escalation + activity declining
    if temporal["has_escalation"] == 1 and temporal["activity_slope"] < -0.3:
        return RiskScoreResult(...)

    # Rule 3: critical levels
    if temporal["last_activity"] < 25 and temporal["last_sleep"] < 30:
        return RiskScoreResult(...)

    # Rule 4: crisis clustering
    if temporal["same_day_max_events"] >= 2 and temporal["escalation_count"] >= 1:
        return RiskScoreResult(...)

    return None  # Không match → tiếp sang Layer 2
```

**Layer 2 — Composite Score**:

```python
def _normalize(value, min_val, max_val):
    return max(0, min(1, (value - min_val) / (max_val - min_val)))

# 8 thành phần, mỗi cái trong [0, 1]
activity_det = _normalize(-temporal["activity_drift"], 0, 30)     # drift âm → rủi ro
sleep_det    = _normalize(-temporal["sleep_drift"], 0, 20)
env_inc      = _normalize(temporal["env_drift"], 0, 30)           # drift dương → rủi ro
slope_risk   = _normalize(-temporal["activity_slope"], 0, 2)
esc_score    = min(temporal["escalation_count"] / 3, 1.0)
freq_accel   = _normalize(-temporal["event_interval_slope"], 0, 5)
mob_contract = _normalize(-mobility["mobility_trend"], 0, 5)     # trend âm → rủi ro
persona_score = static["persona_risk_score"]                      # 0 / 0.3 / 0.7

composite = (
    0.20 * activity_det +
    0.12 * sleep_det +
    0.12 * env_inc +
    0.15 * slope_risk +
    0.18 * esc_score +
    0.05 * freq_accel +
    0.08 * mob_contract +
    0.10 * persona_score
)
# Tổng weights = 1.00
```

**Layer 3 — Decision**:

```python
if composite >= 0.6:                          # COMPOSITE_FLAG_THRESHOLD
    flag, confidence = True, "medium"
elif composite >= 0.3:                        # COMPOSITE_BORDERLINE_LOW
    # Borderline → persona quyết định
    if static["persona_health_declining"] or static["persona_social_withdrawing"]:
        flag, confidence = True, "low"
    else:
        flag, confidence = False, "low"
else:
    flag, confidence = False, "medium"

# Boost: bắt edge case
if (not flag and
    temporal["activity_slope"] < -0.5 and
    temporal["env_slope"] > 0.5 and
    temporal["last_activity"] < 35):
    flag, confidence = True, "low"
    composite = max(composite, 0.6)
```

**Output Step 5**:

```python
decisions: Dict[str, RiskScoreResult]
# vd: {"AXWRAMKB": RiskScoreResult(
#   citizen_id="AXWRAMKB",
#   hard_rule_triggered=True,
#   composite_score=1.0,
#   flag=True,
#   confidence="high",
#   reasons=["HARD RULE: Multiple escalation events (3)"]
# )}
```

---

## 7. Step 6: VERIFY-D — Xác minh deterministic

### Hàm gọi

```python
decisions = verify_decisions(decisions, memories, temporal_feats, static_feats)
```

### `verification/verifier.py::verify_decisions(decisions, memories, temporal_feats, static_feats)`

```
Input:
  decisions:      Dict[str, RiskScoreResult]
  memories:       Dict[str, CitizenMemory]
  temporal_feats: Dict[str, Dict[str, float]]
  static_feats:   Dict[str, Dict[str, float]]

Output: Dict[str, RiskScoreResult]  — same dict, modified in-place
```

**Cho mỗi citizen đã FLAG**:

```python
# Đếm multi-signal agreement
signal_count = 0
if temporal["activity_drift"] < -5:     signal_count += 1
if temporal["env_drift"] > 10:          signal_count += 1
if temporal["escalation_count"] >= 1:   signal_count += 1
if temporal["activity_slope"] < -0.3:   signal_count += 1
if static["persona_health_declining"]:  signal_count += 1
if static["persona_social_withdrawing"]: signal_count += 1

# Nếu hard rule → giữ nguyên
if decision.confidence == "high":
    pass  # không thay đổi

# Nếu ≥3 signals đồng ý → nâng confidence
elif signal_count >= 3:
    decision.confidence = "medium"
    decision.reasons.append(f"[VERIFY] {signal_count} signals agree → confidence up")

# Nếu ≤1 signal VÀ không phải hard rule → BỎ FLAG (noise)
elif signal_count <= 1 and not decision.hard_rule_triggered:
    decision.flag = False
    decision.reasons.append(f"[VERIFY] Only {signal_count} signal(s) → removed flag")
```

**Cho mỗi citizen CHƯA FLAG**:

```python
# Escalate nếu persona mạnh + data alignment
if (static["persona_health_declining"] == 1 and
    static["persona_social_withdrawing"] == 1 and
    temporal["activity_slope"] < -0.2):
    decision.flag = True
    decision.confidence = "low"
    decision.reasons.append("[VERIFY] Persona declining+withdrawing + slope < -0.2 → escalated")
```

**Output Step 6**: `decisions` được modify in-place.

---

## 8. Step 7: SELECT — Chọn ca borderline

### Hàm gọi

```python
borderline = select_borderline_cases(
    decisions, temporal_feats, static_feats, persona_profiles
)
```

### `verification/borderline_selector.py::select_borderline_cases(...)`

```
Input:
  decisions:        Dict[str, RiskScoreResult]
  temporal_feats:   Dict[str, Dict[str, float]]
  static_feats:     Dict[str, Dict[str, float]]
  persona_profiles: Dict[str, dict]           — output Step 2

Output: List[Tuple[str, str]]  — [(citizen_id, "reason1; reason2"), ...]
```

**7 tiêu chí** (citizen match BẤT KỲ → borderline):

```python
reasons = []

# 1. Score gần ngưỡng
if abs(decision.composite_score - 0.6) <= 0.15:  # BORDERLINE_MARGIN
    reasons.append(f"Score near threshold ({decision.composite_score:.2f} vs {0.6})")

# 2. Confidence thấp
if decision.confidence == "low":
    reasons.append("Low confidence")

# 3. Persona vulnerability cao nhưng CHƯA flag
persona = persona_profiles.get(cid, {})
vuln = persona.get("health_vulnerability_level", "")
if vuln in ("high", "critical") and not decision.flag:
    reasons.append(f"Persona vuln={vuln} but not flagged")

# 4. Nhiều warning signals nhưng CHƯA flag
warnings = persona.get("known_warning_signals", [])
if len(warnings) >= 3 and not decision.flag:
    reasons.append(f"{len(warnings)} persona warnings but not flagged")

# 5. Activity giảm mạnh, chưa escalation, chưa flag
if (temporal["activity_drift"] < -8 and
    temporal["escalation_count"] == 0 and
    not decision.flag):
    reasons.append("Large activity drift without escalation")

# 6. Sleep giảm mạnh, chưa escalation, chưa flag
if (temporal["sleep_drift"] < -10 and
    temporal["escalation_count"] == 0 and
    not decision.flag):
    reasons.append("Large sleep drift without escalation")

# 7. Đã flag nhưng persona không có warning (possible false positive)
if (decision.flag and vuln == "low" and len(warnings) == 0):
    reasons.append("Flagged but persona shows low vulnerability")

if reasons:
    borderline_cases.append((cid, "; ".join(reasons)))
```

**Output Step 7**:

```python
borderline: List[Tuple[str, str]]
# vd: [("BMPOTIFN", "Score near threshold (0.55 vs 0.60); Low confidence"),
#      ("GKXTLRIZ", "Persona vuln=high but not flagged")]
```

---

## 9. Step 8: VERIFY-L — LLM xác minh borderline

### Điều kiện chạy

```python
if borderline and cfg.LLM_ENABLED and cfg.ENABLE_LLM_VERIFIER:
    # Chạy LLM verification
else:
    # Bỏ qua bước 8-9
```

### Xây summary cho LLM

```python
for cid, reason in borderline:
    # Lấy reflection context (từ runs trước)
    context = get_citizen_context(reflection_store, cid)
    #   → "Last 3 notes for {cid}:\n- [level_1] flag (medium): ...\n\n
    #      Recent global heuristics:\n- Elderly retired citizens with..."

    # Build summary (privacy-safe, không raw data)
    summary = build_citizen_summary(
        citizen_id=cid,
        temporal=temporal_feats[cid],
        mobility=mobility_feats[cid],
        static=static_feats[cid],
        persona_profile=persona_profiles.get(cid, {}),
        composite_score=decisions[cid].composite_score,
        borderline_reason=reason,
        reflection_context=context,
    )
    summary["job"] = citizens[cid].profile.job  # thêm job từ profile
    summaries[cid] = summary
```

### `verification/summary_builder.py::build_citizen_summary(...)` — Output

```python
{
    "citizen_id": "BMPOTIFN",
    "age": 68,
    "age_group": "senior (60-74)",
    "job": "retired teacher",           # thêm bởi caller
    "persona_risk": "high",
    "persona_warnings": "fatigue, sleep issues, weight loss",
    "baseline_activity": 62.0,
    "recent_activity": 45.0,
    "activity_slope": -1.2,
    "baseline_sleep": 55.0,
    "recent_sleep": 38.0,
    "sleep_slope": -0.9,
    "baseline_env": 30.0,
    "recent_env": 52.0,
    "env_slope": 0.8,
    "escalation_count": 1,
    "mobility_trend": -3.5,
    "composite_score": 0.55,
    "threshold": 0.6,
    "borderline_reason": "Score near threshold (0.55 vs 0.60); Low confidence",
    "reflection_context": "No prior notes.",
}
```

### `verification/llm_verifier.py::verify_borderline_cases(borderline, decisions, summaries)`

```
Input:
  borderline_cases: List[Tuple[str, str]]
  decisions:        Dict[str, RiskScoreResult]
  summaries:        Dict[str, dict]

Output: Dict[str, dict]  — {citizen_id: verifier_result}
```

**Cho MỖI borderline case**:

```python
# Hard cap check
if calls_made >= MAX_LLM_CALLS_PER_RUN:   # default 20
    results[cid] = fallback_result         # dùng deterministic decision
    continue

# Format prompt từ template BORDERLINE_VERIFICATION
prompt = BORDERLINE_VERIFICATION.format(**summary)

# Gọi LLM
response = llm_client.complete(
    prompt,
    system="You are a clinical decision-support assistant. Return only valid JSON.",
    temperature=0.1,
    max_tokens=300,
    trace_name="borderline-verification",  # ← Langfuse trace name
)
```

**LLM call routing** (bên trong `llm/client.py::complete()`):

```
1. LLM disabled?           → return None
2. No API key?             → return None
3. Cache hit?              → return cached response
4. TRACING_ENABLED?        → gọi openrouter_langchain_client.invoke()
   │                          ├── ChatOpenAI(model, api_key, api_base)
   │                          ├── CallbackHandler(session_id, trace_name)
   │                          ├── config = {callbacks: [handler], metadata: {langfuse_session_id}}
   │                          └── model.invoke([SystemMessage, HumanMessage], config)
   │                               └── ──▶ Langfuse trace
   │
   ├── LangChain failed?   → fallback sang direct HTTP
   │
5. Direct HTTP             → POST https://openrouter.ai/api/v1/chat/completions
   │                          ├── Retry 3 lần, exponential backoff
   │                          ├── Handle 429 rate limit
   │                          └── Timeout 30s
   │
6. Tất cả fail?            → return None
```

**LLM expected response**:

```json
{
  "recommendation": "flag",
  "confidence": "medium",
  "reasoning": "Consistent activity and sleep decline with multiple persona warning signals",
  "memory_note": "Senior citizens with gradual metric decline and 3+ warnings warrant flagging"
}
```

**Parse + normalize**:

```python
parsed = _parse_llm_response(response)  # handle markdown fences
rec = parsed["recommendation"].lower()  # "flag" or "no_flag"
if rec not in ("flag", "no_flag"):
    rec = "flag" if decisions[cid].flag else "no_flag"  # default to deterministic

results[cid] = {
    "recommendation": rec,
    "confidence": parsed.get("confidence", "low"),
    "reasoning": parsed.get("reasoning", ""),
    "memory_note": parsed.get("memory_note", ""),
    "source": "llm_verified",
}
```

**Output Step 8**:

```python
verifier_results: Dict[str, dict]
# vd: {"BMPOTIFN": {
#   "recommendation": "flag",
#   "confidence": "medium",
#   "reasoning": "Consistent decline...",
#   "memory_note": "Senior citizens with...",
#   "source": "llm_verified"
# }}
```

---

## 10. Step 9: MERGE — Gộp quyết định

### Hàm gọi

```python
decisions = merge_verifier_decisions(decisions, verifier_results)
```

### `verification/llm_verifier.py::merge_verifier_decisions(decisions, verifier_results)`

```
Input:
  decisions:        Dict[str, RiskScoreResult]  — từ Step 6
  verifier_results: Dict[str, dict]             — từ Step 8

Output: Dict[str, RiskScoreResult]  — modified in-place
```

**Merge logic cho MỖI verifier result**:

```python
for cid, vr in verifier_results.items():
    d = decisions[cid]

    # RULE: Hard rule + high confidence → KHÔNG cho LLM ghi đè
    if d.hard_rule_triggered and d.confidence == "high":
        d.reasons.append("[LLM-VERIFY] skipped (hard rule override)")
        continue

    rec = vr["recommendation"]

    # LLM nói flag, deterministic nói no_flag → UPGRADE
    if rec == "flag" and not d.flag:
        d.flag = True
        d.confidence = vr["confidence"]
        d.reasons.append(f"[LLM-VERIFY] upgraded to flag: {vr['reasoning']}")

    # LLM nói no_flag, deterministic nói flag → DOWNGRADE
    elif rec == "no_flag" and d.flag:
        d.flag = False
        d.confidence = vr["confidence"]
        d.reasons.append(f"[LLM-VERIFY] downgraded to no_flag: {vr['reasoning']}")

    # LLM confirm → thêm reasoning
    else:
        d.reasons.append(f"[LLM-VERIFY] confirmed {rec}: {vr['reasoning']}")
```

### Cập nhật Reflection Store

```python
for cid, vr in verifier_results.items():
    add_reflection(
        store=reflection_store,
        citizen_id=cid,
        decision=vr["recommendation"],
        confidence=vr["confidence"],
        borderline_reason=dict(borderline).get(cid, ""),
        reasoning=vr["reasoning"],
        memory_note=vr.get("memory_note", ""),
        source=vr["source"],
        level=level_name,
    )
```

**`add_reflection()` bên trong**:

```python
def add_reflection(store, citizen_id, decision, confidence, ...):
    # 1. Thêm note vào per-citizen list
    note = {
        "timestamp": datetime.now().isoformat(),
        "level": level,
        "decision": decision,
        "confidence": confidence,
        "borderline_reason": borderline_reason,
        "reasoning": reasoning,
        "source": source,
    }
    store.setdefault(citizen_id, []).append(note)

    # 2. Extract global heuristic (nếu memory_note đủ dài)
    if memory_note and len(memory_note) > 10:
        store.setdefault("_global", []).append({
            "timestamp": datetime.now().isoformat(),
            "level": level,
            "heuristic": memory_note,
            "derived_from": citizen_id,
        })
```

---

## 11. Step 10: OUTPUT — Ghi kết quả

### Các output

```python
# 1. Danh sách flagged IDs
flagged_ids = sorted([cid for cid, d in decisions.items() if d.flag])

# 2. Lưu citizen memories (JSON per citizen)
save_all_memories(memories)
#   → memory/citizen_memories/AXWRAMKB.json
#   → memory/citizen_memories/BMPOTIFN.json
#   → ...

# 3. Lưu reflection store
save_reflections(reflection_store)
#   → outputs/memory/reflections.json

# 4. Lưu reflection report cho level
level_report = generate_reflection_report(decisions, level_name)
#   → memory/reflections/level_1.json
#   → Output: {level, total_citizens, flagged_count, flag_ratio,
#              confidence_breakdown: {high, medium, low}, flagged_ids}

# 5. Lưu verifier log (debug)
verifier_log = {cid: {flag, confidence, composite_score, hard_rule, reasons} for cid, d in decisions}
#   → outputs/cache/level_1_verifier_log.json

# 6. Lưu run metadata
_save_run_metadata(session_id, level_name, flagged_ids, len(citizens))
#   → outputs/runs/run_metadata.json (append)
#   → Entry: {timestamp, session_id, level, llm_enabled, tracing_enabled,
#             llm_calls, citizens_total, citizens_flagged, flagged_ids}

# 7. Ghi submission file
write_submission(flagged_ids, OUTPUTS_DIR / "level_1_submission.txt")
#   → Mỗi dòng một citizen ID, sorted alphabetically
```

**Ví dụ level_1_submission.txt**:

```
AXWRAMKB
DBJFADVJ
GKXTLRIZ
KRCTQOSM
OSSURNNV
UEAPYAVH
XDSXRGHX
```

---

## 12. Phase 1 vs Phase 2

### Phase 1 (`pipelines/run_baseline.py`)

Chạy 6 bước, không dùng LLM:

```
Step 1: OBSERVE    → load_level + join_citizen_data
Step 2: REASON     → compute all features (static + temporal + mobility)
Step 3: REMEMBER   → build_memory (save to disk)
Step 4: SCORE      → apply_hard_rules + compute_risk_score
Step 5: VERIFY     → verify_decisions (deterministic)
Step 6: OUTPUT     → write_submission
```

**Không có**: persona LLM extraction (chỉ regex), borderline selection, LLM verification, merge, reflection, tracing.

### Phase 2 (`pipelines/run_phase2.py`)

Chạy 10 bước, có LLM:

```
Step 1:  OBSERVE   → load_level + join_citizen_data
Step 2:  PROFILE   → extract_persona_profiles (LLM hoặc heuristic)
Step 3:  REASON    → compute all features
Step 4:  REMEMBER  → build_memory + load_reflections
Step 5:  SCORE     → compute_risk_score (same as Phase 1)
Step 6:  VERIFY-D  → verify_decisions (same as Phase 1)
Step 7:  SELECT    → select_borderline_cases
Step 8:  VERIFY-L  → verify_borderline_cases (LLM)
Step 9:  MERGE     → merge_verifier_decisions + add_reflection
Step 10: OUTPUT    → write_submission + save metadata + flush traces
```

**Với `--no-llm`**: Phase 2 chạy giống hệt Phase 1, bỏ qua Steps 2 (dùng heuristic), 7-9.

---

## 13. Cấu trúc dữ liệu qua từng bước

```
Step 1: OBSERVE
┌─────────────┐     ┌──────────────┐     ┌──────────────┐     ┌─────────────┐
│ status.csv  │     │ users.json   │     │locations.json│     │ personas.md │
│ (events)    │     │ (profiles)   │     │ (pings)      │     │ (text)      │
└──────┬──────┘     └──────┬───────┘     └──────┬───────┘     └──────┬──────┘
       │                   │                    │                     │
       └───────────────────┼────────────────────┼─────────────────────┘
                           │                    │
                    ┌──────▼────────────────────▼──────────────────────┐
                    │ Dict[cid → CitizenRecord]                       │
                    │   .profile: UserProfile                         │
                    │   .events: List[StatusEvent]   (sorted)         │
                    │   .locations: List[LocationPing] (sorted)       │
                    │   .persona_text: str                            │
                    │   .persona_priors: PersonaPriors                │
                    └──────────────────────┬──────────────────────────┘
                                           │
Step 2: PROFILE                            │
                    ┌──────────────────────▼──────────────────────────┐
                    │ Dict[cid → persona_profile_dict]                │
                    │   .expected_mobility_level: str                  │
                    │   .health_vulnerability_level: str               │
                    │   .known_warning_signals: List[str]              │
                    │   .baseline_risk_hints: List[str]                │
                    └──────────────────────┬──────────────────────────┘
                                           │
Step 3: REASON                             │
              ┌────────────┬───────────────┼─────────────┐
              │            │               │             │
      ┌───────▼──────┐ ┌──▼───────────┐ ┌─▼──────────┐  │
      │ static_feats │ │temporal_feats│ │mobility_feats│ │
      │  7 features  │ │ 30+ features │ │ 8-11 feats  │  │
      │  per citizen │ │ per citizen  │ │ per citizen  │  │
      └───────┬──────┘ └──┬───────────┘ └─┬──────────┘  │
              │           │               │              │
Step 4: REMEMBER          │               │              │
              │    ┌──────▼──────┐    ┌───▼───────────┐  │
              │    │ memories    │    │reflection_store│  │
              │    │ per citizen │    │ persistent     │  │
              │    └──────┬──────┘    └───┬───────────┘  │
              │           │              │               │
Step 5: SCORE └───────────┼──────────────┼───────────────┘
                   ┌──────▼──────────────▼───────────────┐
                   │ Dict[cid → RiskScoreResult]          │
                   │   .hard_rule_triggered: bool          │
                   │   .composite_score: float [0-1]       │
                   │   .flag: bool                         │
                   │   .confidence: "high"|"medium"|"low"  │
                   │   .reasons: List[str]                  │
                   └──────────────────┬──────────────────┘
                                      │
Step 6: VERIFY-D                      │ (modified in-place)
                                      │
Step 7: SELECT                        │
                   ┌──────────────────▼──────────────────┐
                   │ List[(cid, reasons_str)]             │
                   │ (only borderline cases)              │
                   └──────────────────┬──────────────────┘
                                      │
Step 8: VERIFY-L                      │
                   ┌──────────────────▼──────────────────┐
                   │ Dict[cid → verifier_result]          │
                   │   .recommendation: "flag"|"no_flag"   │
                   │   .confidence: str                    │
                   │   .reasoning: str                     │
                   │   .memory_note: str                   │
                   │   .source: "llm_verified"|"fallback"  │
                   └──────────────────┬──────────────────┘
                                      │
Step 9: MERGE                         │ (modify decisions in-place)
                                      │
Step 10: OUTPUT                       │
                   ┌──────────────────▼──────────────────┐
                   │ level_N_submission.txt               │
                   │ run_metadata.json                    │
                   │ level_N_verifier_log.json            │
                   │ reflections.json                     │
                   │ citizen_memories/*.json              │
                   └─────────────────────────────────────┘
```

---

## Tổng kết: Số liệu pipeline

| Metric | Giá trị |
|--------|---------|
| Tổng features per citizen | ~48 (7 static + 30+ temporal + 8-11 mobility) |
| Hard rules | 4 |
| Composite score components | 8, weighted sum |
| Borderline criteria | 7 |
| Prompt templates | 4 |
| LLM call types | 2 (persona extraction, borderline verification) |
| Max LLM calls per run | 20 (configurable) |
| Citizens per level | ~50 |
| Output files per run | 6-7 |
