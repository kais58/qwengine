"""Shared fixtures for the HTTP and constrained-decoding benchmark runs."""

import json
import re
from pathlib import Path


SEMANTIC_CASES = [
    ("Return an object with sum equal to 18 plus 24.", {"sum": 42}),
    ("Sort 8, 2, 5 into an ascending array.", [2, 5, 8]),
    ("Return a JSON boolean: is 29 prime?", True),
    ("Convert the lowercase word lab to uppercase as a JSON string.", "LAB"),
    (
        "Build an object with approved false and reason null.",
        {"approved": False, "reason": None},
    ),
    (
        "List just the vowel letters in home, in order, as an array of strings.",
        ["o", "e"],
    ),
    (
        "Return an object whose nested sensor object has integer id 7.",
        {"sensor": {"id": 7}},
    ),
    ("Return the length in characters of silver as a JSON integer.", 6),
    ("Return the first three positive even integers as an array.", [2, 4, 6]),
    (
        "Group red and blue under the object key colors, in that order, as an array.",
        {"colors": ["red", "blue"]},
    ),
    (
        "Return a JSON string containing one newline between first and second.",
        "first\nsecond",
    ),
    (
        "Return two objects in an array, with id values 1 and 2 respectively and no other keys.",
        [{"id": 1}, {"id": 2}],
    ),
    (
        "Return an object with numerator 3 and denominator 4 as integers.",
        {"numerator": 3, "denominator": 4},
    ),
]

INVALID_SCHEMAS = [
    {"type": "bogus"},
    {"$ref": "#/$defs/missing"},
    {"enum": []},
    {"type": "string", "minLength": 5, "maxLength": 2},
    {"type": "integer", "minimum": 10, "maximum": 5},
]


def format_schemas():
    # Extract the 21 schema literals from the fork's 22-case C++ unit suite.

    source = (
        Path(__file__).resolve().parents[2] / "tests/test_structured_output.cpp"
    ).read_text()
    block = source.split("void test_22_schemas(", 1)[1].split("22 complex schemas", 1)[
        0
    ]
    schemas = [
        json.loads(x)
        for x in re.findall(r'from_json_schema\(R"\((.*?)\)"\)', block, re.S)
    ]
    schemas.extend(
        [
            {"type": "boolean"},
            {"type": "array", "items": {"enum": ["red", "green"]}},
            {
                "type": "object",
                "required": ["result"],
                "properties": {"result": {"const": 42}},
            },
            {"type": "string", "enum": ["complete", "pending"]},
        ]
    )
    assert len(schemas) == 25, len(schemas)
    return schemas
