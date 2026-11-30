import pytest
from src.language.instruction_parser import parse_instruction


def test_beside():
    r = parse_instruction("Pick up the red mug and place it beside the blue box.")
    assert r == {"target": "red mug", "reference": "blue box", "relation": "beside"}


def test_on_top_of():
    assert parse_instruction("Pick up the green block and place it on top of the blue box.")["relation"] == "on top of"


def test_bad_relation():
    with pytest.raises(ValueError):
        parse_instruction("Pick up the red mug and place it under the blue box.")
