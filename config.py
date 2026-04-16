"""
Central configuration for the MirrorLife pipeline.
Loads environment variables from .env and YAML config.
"""
import os
import yaml
import logging
from pathlib import Path
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Load .env
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(_PROJECT_ROOT / ".env")

# ---------------------------------------------------------------------------
# Core paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = _PROJECT_ROOT
CONFIGS_DIR = PROJECT_ROOT / "configs"
MEMORY_DIR = PROJECT_ROOT / "memory"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

# Ensure output dirs exist
MEMORY_DIR.mkdir(exist_ok=True)
(MEMORY_DIR / "citizen_memories").mkdir(exist_ok=True)
(MEMORY_DIR / "llm_cache").mkdir(exist_ok=True)
(MEMORY_DIR / "reflections").mkdir(exist_ok=True)
OUTPUTS_DIR.mkdir(exist_ok=True)
(OUTPUTS_DIR / "cache").mkdir(exist_ok=True)
(OUTPUTS_DIR / "memory").mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# YAML config
# ---------------------------------------------------------------------------
def _load_yaml() -> dict:
    cfg_path = CONFIGS_DIR / "models.yaml"
    if cfg_path.exists():
        with open(cfg_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    return {}

YAML_CFG = _load_yaml()

# ---------------------------------------------------------------------------
# LLM settings — reasoning chain (borderline verification)
# ---------------------------------------------------------------------------
_reasoning_cfg = YAML_CFG.get("reasoning", {})
_primary = _reasoning_cfg.get("primary", {}) or {}
_fb1 = _reasoning_cfg.get("fallback_1", {}) or {}
_fb2 = _reasoning_cfg.get("fallback_2", {}) or {}

def _reasoning_models_from_yaml() -> list[str]:
    names = []
    for block in (_primary, _fb1, _fb2):
        m = block.get("model_name")
        if m and m not in names:
            names.append(m)
    return names

# If OPENROUTER_MODEL is set, use only that model for reasoning (backward compat)
_env_override = os.getenv("OPENROUTER_MODEL", "").strip()
REASONING_MODEL_SEQUENCE: list[str] = (
    [_env_override] if _env_override else _reasoning_models_from_yaml()
)
REASONING_MODEL: str = REASONING_MODEL_SEQUENCE[0] if REASONING_MODEL_SEQUENCE else "google/gemini-2.5-flash"
REASONING_MAX_TOKENS: int = int(_primary.get("max_tokens", 500))
REASONING_TEMPERATURE: float = float(_primary.get("temperature", 0.1))

# Persona LLM fallback (cheap model when code parser confidence is low)
_extr = YAML_CFG.get("extraction_fallback", {}) or {}
EXTRACTION_FALLBACK_MODEL: str = os.getenv(
    "OPENROUTER_EXTRACTION_MODEL",
    _extr.get("model_name", "google/gemini-2.5-flash-lite"),
)
EXTRACTION_MAX_TOKENS: int = int(_extr.get("max_tokens", 400))
EXTRACTION_TEMPERATURE: float = float(_extr.get("temperature", 0.05))

# ---------------------------------------------------------------------------
# LLM settings — legacy / generic
# ---------------------------------------------------------------------------
OPENROUTER_API_KEY: str = os.getenv("OPENROUTER_API_KEY", "")
LLM_ENABLED: bool = os.getenv("LLM_ENABLED", str(YAML_CFG.get("settings", {}).get("llm_enabled", True))).lower() in ("true", "1", "yes")

LLM_DEFAULT_MODEL: str = YAML_CFG.get("default_model", {}).get("model_name", "google/gemini-2.5-flash")
LLM_FALLBACK_MODEL: str = YAML_CFG.get("fallback_model", {}).get("model_name", "deepseek/deepseek-chat")
LLM_MAX_RPM: int = YAML_CFG.get("default_model", {}).get("max_rpm", 30)
LLM_MAX_TOKENS: int = YAML_CFG.get("default_model", {}).get("max_tokens", 500)
LLM_TEMPERATURE: float = YAML_CFG.get("default_model", {}).get("temperature", 0.1)
LLM_CACHE_ENABLED: bool = YAML_CFG.get("settings", {}).get("cache_enabled", True)
LLM_CACHE_DIR: Path = PROJECT_ROOT / YAML_CFG.get("settings", {}).get("cache_dir", "memory/llm_cache")

# ---------------------------------------------------------------------------
# Thresholds
# ---------------------------------------------------------------------------
_thresholds = YAML_CFG.get("thresholds", {})
HARD_FLAG_ESCALATION_COUNT: int = _thresholds.get("hard_flag_escalation_count", 2)
COMPOSITE_FLAG_THRESHOLD: float = _thresholds.get("composite_flag_threshold", 0.6)
COMPOSITE_BORDERLINE_LOW: float = _thresholds.get("composite_borderline_low", 0.3)
ACTIVITY_CRITICAL: float = _thresholds.get("activity_critical", 25)
SLEEP_CRITICAL: float = _thresholds.get("sleep_critical", 30)
ENV_EXPOSURE_CRITICAL: float = _thresholds.get("env_exposure_critical", 65)

# ---------------------------------------------------------------------------
# Feature params
# ---------------------------------------------------------------------------
_features = YAML_CFG.get("features", {})
BASELINE_RATIO: float = _features.get("baseline_ratio", 0.5)
RECENT_RATIO: float = _features.get("recent_ratio", 0.3)
ROLLING_WINDOW: int = _features.get("rolling_window", 3)

# ---------------------------------------------------------------------------
# Phase 2 settings
# ---------------------------------------------------------------------------
_phase2 = YAML_CFG.get("phase2", {})
ENABLE_PERSONA_LLM: bool = os.getenv("ENABLE_PERSONA_LLM", str(_phase2.get("enable_persona_llm", True))).lower() in ("true", "1", "yes")
ENABLE_LLM_VERIFIER: bool = os.getenv("ENABLE_LLM_VERIFIER", str(_phase2.get("enable_llm_verifier", True))).lower() in ("true", "1", "yes")
ENABLE_REFLECTION_MEMORY: bool = _phase2.get("enable_reflection_memory", True)
BORDERLINE_MARGIN: float = _phase2.get("borderline_margin", 0.15)
MAX_LLM_CALLS_PER_RUN: int = _phase2.get("max_llm_calls_per_run", 20)
LLM_TIMEOUT_SEC: int = _phase2.get("llm_timeout_sec", 30)
LLM_MAX_RETRIES: int = _phase2.get("llm_max_retries", 3)
PERSONA_CACHE_FILE: Path = PROJECT_ROOT / _phase2.get("persona_cache_file", "outputs/cache/persona_profiles.json")
REFLECTION_FILE: Path = PROJECT_ROOT / _phase2.get("reflection_file", "outputs/memory/reflections.json")

# ---------------------------------------------------------------------------
# Langfuse / tracing
# ---------------------------------------------------------------------------
LANGFUSE_PUBLIC_KEY: str = os.getenv("LANGFUSE_PUBLIC_KEY", "")
LANGFUSE_SECRET_KEY: str = os.getenv("LANGFUSE_SECRET_KEY", "")
LANGFUSE_HOST: str = os.getenv("LANGFUSE_HOST", "https://challenges.reply.com/langfuse")
TEAM_NAME: str = os.getenv("TEAM_NAME", "VNBrain2")
# LangChain tracing adapter uses primary reasoning model (or env override)
OPENROUTER_MODEL: str = os.getenv("OPENROUTER_MODEL", REASONING_MODEL)

TRACING_ENABLED: bool = bool(LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY and LLM_ENABLED)

# Runs metadata directory
RUNS_DIR = OUTPUTS_DIR / "runs"
RUNS_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(
            "%(asctime)s | %(name)-24s | %(levelname)-5s | %(message)s",
            datefmt="%H:%M:%S",
        ))
        logger.addHandler(handler)
    logger.setLevel(getattr(logging, LOG_LEVEL, logging.INFO))
    return logger
