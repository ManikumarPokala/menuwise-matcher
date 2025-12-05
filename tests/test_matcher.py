import pytest
from matcher import match_one, normalize

MASTER = {
    1: "Tomato",
    2: "Onion",
    3: "Garlic",
    4: "Whole Milk",
    5: "Olive Oil",
    6: "Cumin Seeds",
    7: "Granulated Sugar",
    8: "All-Purpose Flour",
    9: "Unsalted Butter",
    10: "White Rice",
}

@pytest.mark.parametrize("raw,expected", [
    ("TOMATOES 1kg pack", 1),
    ("onion red 500g", 2),
    ("gralic peeled 100 g", 3),
    ("milk full cream 1 L", 4),
    ("extra virgin olive oil 500ml", 5),
    ("jeera seeds 50 g", 6),
    ("white sugar 2kg", 7),
    ("plain flour 1kg", 8),
    ("butter unslt 250 g", 9),
    ("rice long grain 5 kg", 10),
])
def test_matches(raw, expected):
    ing, conf = match_one(raw, MASTER)
    assert ing == expected
    assert 0.0 <= conf <= 1.0

def test_normalize_common_cases():
    # ensure sizes are stripped and synonyms corrected
    assert normalize("TOMATOES 500g") == "tomato"
    assert "garlic" in normalize("gralic peeled")
    assert "cumin" in normalize("jeera seeds 50 g")
    # more edge cases
    assert normalize("Sugar (2x500ml)") == "sugar"
    assert normalize("Extra-Virgin Olive Oil - 1L") == "olive oil"
    assert normalize("Plain Flour 1kg pack") == "all-purpose flour"
