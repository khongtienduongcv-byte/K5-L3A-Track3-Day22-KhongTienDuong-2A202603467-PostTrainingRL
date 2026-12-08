"""Bonus S3: Strict JSON verifier for {"net_quantity": <int>} outputs.

Rejects duplicate keys, booleans, floats, strings, extra/missing keys,
malformed JSON, and truncated completions. Pure Python standard library.
"""

import json
import re

_CANONICAL_INT_RE = re.compile(r"\A(?:0|-?[1-9][0-9]*)\Z", re.ASCII)


def _no_duplicate_keys_hook(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def parse_json_net_quantity(text: str) -> int | None:
    """Parse a strict JSON object with exactly one integer key 'net_quantity'."""
    if not isinstance(text, str):
        return None
    stripped = text.strip()
    if not stripped:
        return None
    try:
        data = json.loads(stripped, object_pairs_hook=_no_duplicate_keys_hook)
    except (ValueError, TypeError):
        return None
    if not isinstance(data, dict) or set(data.keys()) != {"net_quantity"}:
        return None
    value = data["net_quantity"]
    # Explicitly reject bool even though isinstance(True, int) is True in Python.
    if type(value) is not int:
        return None
    return value


def verify_json_net_quantity(text: str, answer: str, truncated: bool = False) -> float:
    """Return 1.0 iff text is valid strict JSON with net_quantity == int(answer) and not truncated."""
    if not isinstance(text, str) or not isinstance(answer, str) or type(truncated) is not bool:
        return 0.0
    if not _CANONICAL_INT_RE.match(answer) or truncated:
        return 0.0
    parsed = parse_json_net_quantity(text)
    if parsed is None:
        return 0.0
    return 1.0 if str(parsed) == answer else 0.0
