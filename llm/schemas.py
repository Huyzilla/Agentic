"""
JSON Schema definitions for OpenRouter structured outputs (borderline verification).
"""

# OpenRouter / OpenAI-compatible json_schema response_format
VERIFIER_JSON_SCHEMA: dict = {
    "name": "borderline_verifier_response",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "recommendation": {
                "type": "string",
                "enum": ["flag", "no_flag"],
            },
            "confidence": {
                "type": "string",
                "enum": ["high", "medium", "low"],
            },
            "reasoning": {"type": "string"},
            "memory_note": {"type": "string"},
        },
        "required": ["recommendation", "confidence", "reasoning", "memory_note"],
        "additionalProperties": False,
    },
}

# Lighter schema for providers that reject strict mode (optional fallback)
VERIFIER_JSON_SCHEMA_LOOSE: dict = {
    "name": "borderline_verifier_response",
    "strict": False,
    "schema": {
        "type": "object",
        "properties": {
            "recommendation": {"type": "string"},
            "confidence": {"type": "string"},
            "reasoning": {"type": "string"},
            "memory_note": {"type": "string"},
        },
        "required": ["recommendation", "confidence", "reasoning", "memory_note"],
    },
}
