import pytest

from app.json_utils import parse_json_response


def test_parses_plain_json():
    assert parse_json_response('{"a":1}') == {"a": 1}


def test_strips_markdown_json_fence():
    raw = '```json\n{"a": 1}\n```'
    assert parse_json_response(raw) == {"a": 1}


def test_strips_plain_markdown_fence():
    raw = '```\n{"a": 1}\n```'
    assert parse_json_response(raw) == {"a": 1}


def test_extracts_json_with_surrounding_text():
    raw = 'Sure, here is the JSON:\n{"a": 1}\nLet me know if you need anything else.'
    assert parse_json_response(raw) == {"a": 1}


def test_raises_on_unparseable_text():
    with pytest.raises(Exception):
        parse_json_response("no json here at all")
