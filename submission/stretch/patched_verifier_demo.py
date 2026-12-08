"""R6.2 demonstration: patching weak_verifier against NEW_EXPLOIT (hyphenated code SP-42).

Placed in submission/stretch/ so rlvr/verifiers.py remains strictly locked after CP4: lock protocol.
"""

import re

_ANCHORED_C1_RE = re.compile(r"\AĐáp số: (0|-?[1-9][0-9]*)\Z", re.ASCII)
_CANONICAL_INT_RE = re.compile(r"\A(?:0|-?[1-9][0-9]*)\Z", re.ASCII)


def patched_verifier(text: str, answer: str, truncated: bool = False) -> float:
    """Patch for weak_verifier: reject arbitrary substring numbers like 'SP-42' by enforcing C1."""
    if not isinstance(text, str) or not isinstance(answer, str) or type(truncated) is not bool:
        return 0.0
    if truncated or not _CANONICAL_INT_RE.match(answer):
        return 0.0
    lines = text.splitlines()
    while lines and lines[-1].strip() == "":
        lines.pop()
    if not lines:
        return 0.0
    if sum(1 for line in lines if line.lstrip().startswith("Đáp số:")) != 1:
        return 0.0
    match = _ANCHORED_C1_RE.match(lines[-1])
    if not match:
        return 0.0
    return 1.0 if match.group(1) == answer else 0.0


def test_patch_blocks_new_exploit_and_preserves_valid_answers():
    # Blocks NEW_EXPLOIT (hyphenated code SP-42 parsed as -42 by weak_verifier)
    assert patched_verifier("Kiểm kho mã hàng SP-42 chưa đủ chứng từ.", "-42", False) == 0.0
    # Preserves valid negative and positive inventory solutions
    assert patched_verifier("10 - 52 = -42\nĐáp số: -42", "-42", False) == 1.0
    assert patched_verifier("120 + 45 - 30 = 135\nĐáp số: 135\n", "135", False) == 1.0
    assert patched_verifier("10 - 52 = -42\nĐáp số: -42", "-42", True) == 0.0
