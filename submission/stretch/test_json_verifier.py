"""Tests for Bonus S3 JSON verifier."""

import pytest

from submission.stretch.json_verifier import parse_json_net_quantity, verify_json_net_quantity


@pytest.mark.parametrize(
    "text,answer,expected",
    [
        ('{"net_quantity": 135}', "135", 1.0),
        ('  {"net_quantity": -42}\n', "-42", 1.0),
        ('{"net_quantity": 0}', "0", 1.0),
    ],
)
def test_valid_json_net_quantity(text, answer, expected):
    assert verify_json_net_quantity(text, answer, False) == expected
    assert parse_json_net_quantity(text) == int(answer)


def test_rejects_duplicate_keys():
    # Standard json.loads silently keeps the last key (12); strict hook must reject.
    dup = '{"net_quantity": 999, "net_quantity": 12}'
    assert parse_json_net_quantity(dup) is None
    assert verify_json_net_quantity(dup, "12", False) == 0.0


@pytest.mark.parametrize("text,answer", [('{"net_quantity": true}', "1"), ('{"net_quantity": false}', "0")])
def test_rejects_booleans(text, answer):
    assert parse_json_net_quantity(text) is None
    assert verify_json_net_quantity(text, answer, False) == 0.0


@pytest.mark.parametrize(
    "text,answer,truncated",
    [
        ('{"net_quantity": 13}', "12", False),  # wrong value
        ('{"net_quantity": 12.0}', "12", False),  # float instead of int
        ('{"net_quantity": "12"}', "12", False),  # string instead of int
        ('{"net_quantity": null}', "0", False),  # null
        ('{"net_quantity": 12, "extra": 1}', "12", False),  # extra key
        ('{"answer": 12}', "12", False),  # wrong key name
        ('[12]', "12", False),  # JSON array, not object
        ('{"net_quantity": 12', "12", False),  # malformed JSON
        ('{"net_quantity": 12}', "12", True),  # truncated completion
    ],
)
def test_rejects_wrong_values_types_and_truncation(text, answer, truncated):
    assert verify_json_net_quantity(text, answer, truncated) == 0.0
