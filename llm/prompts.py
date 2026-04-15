"""
Prompt templates for LLM-assisted reasoning.
Used selectively: persona interpretation, borderline verification, reflection.
"""

# ---------------------------------------------------------------------------
# Persona extraction — parse markdown persona into structured JSON
# ---------------------------------------------------------------------------
PERSONA_EXTRACTION = """\
You are an expert health-risk analyst.  Analyze the citizen persona below and \
extract structured indicators relevant to preventive health monitoring.

PERSONA:
{persona_text}

Return ONLY valid JSON with exactly these fields (no extra text):
{{
  "expected_mobility_level": "very_low|low|moderate|high|very_high",
  "expected_social_regularity": "isolated|low|moderate|high",
  "expected_travel_frequency": "never|rare|occasional|frequent|very_frequent",
  "health_vulnerability_level": "low|moderate|high|critical",
  "baseline_risk_hints": ["hint1", "hint2"],
  "known_warning_signals": ["signal1", "signal2"]
}}

Rules:
- baseline_risk_hints: brief phrases describing structural risk factors \
(e.g. "lives alone", "elderly", "irregular schedule")
- known_warning_signals: phrases from the persona that already indicate \
emerging problems (e.g. "cancelling plans", "sleep issues", "weight loss")
- If the persona describes a healthy/stable citizen with no warning signs, \
set health_vulnerability_level to "low" and leave known_warning_signals empty.
"""

# ---------------------------------------------------------------------------
# Borderline verification — decide flag or not for ambiguous cases
# ---------------------------------------------------------------------------
BORDERLINE_VERIFICATION = """\
You are a clinical-decision support assistant reviewing a BORDERLINE case.
The deterministic system could not decide with high confidence.
Review the evidence and make a recommendation.

CITIZEN SUMMARY:
- ID: {citizen_id}
- Age: {age}, Occupation: {job}
- Persona risk: {persona_risk}
- Activity: baseline {baseline_activity:.0f} → recent {recent_activity:.0f} (slope {activity_slope:+.2f})
- Sleep: baseline {baseline_sleep:.0f} → recent {recent_sleep:.0f} (slope {sleep_slope:+.2f})
- Environment: baseline {baseline_env:.0f} → recent {recent_env:.0f} (slope {env_slope:+.2f})
- Escalation events: {escalation_count}
- Mobility trend: {mobility_trend:+.2f} km (negative = contracting)
- Persona warning signals: {persona_warnings}
- Composite risk score: {composite_score:.3f} (threshold={threshold:.2f})
- Borderline reason: {borderline_reason}

PRIOR REFLECTION NOTES (from earlier runs, if any):
{reflection_context}

Return ONLY valid JSON:
{{
  "recommendation": "flag|no_flag",
  "confidence": "high|medium|low",
  "reasoning": "one-sentence justification",
  "memory_note": "reusable heuristic for similar cases in the future"
}}
"""

# ---------------------------------------------------------------------------
# Reflection note generation (post-verification)
# ---------------------------------------------------------------------------
REFLECTION_NOTE = """\
After processing citizen {citizen_id}, summarize a reusable heuristic note \
that can help future runs handle similar borderline cases.

Context:
- Profile: {age}yo {job}, persona risk={persona_risk}
- Signals: {signals}
- Decision: {decision} (confidence={confidence})
- Reasoning: {reasoning}

Return a single concise sentence (max 30 words) that captures a general \
pattern, NOT specific to this citizen. Example:
"Low-mobility elderly citizens with stable routines should not be flagged \
solely for low travel."
"""

# ---------------------------------------------------------------------------
# Explanation generation (optional, for clinical reporting)
# ---------------------------------------------------------------------------
EXPLANATION = """\
A citizen has been flagged for preventive support activation.
Generate a brief, professional explanation for the clinical team.

CITIZEN ID: {citizen_id}
RISK SCORE: {composite_score:.3f}
KEY SIGNALS:
{reasons}

Write a 2-3 sentence explanation of why this citizen was flagged.
"""
