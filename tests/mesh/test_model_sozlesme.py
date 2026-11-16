"""spine_mesh.model sözleşmesi: kart şeması hata türleri."""
import pytest

from spine_mesh.model import CardError, check_card_schema

KART = {"units": "SI", "analysis": "linear_static", "model": "plane_stress",
        "thickness": 0.002, "material": {"E": 70e9, "nu": 0.33},
        "boundary": {"a": {"type": "fixed"}, "b": {"type": "free"}}}


def test_gecerli_kart():
    check_card_schema(KART)


@pytest.mark.parametrize("bozuk", [
    {"units": "mm"},
    {"model": "kabuk"},
    {"thickness": 0.0},
    {"material": {"E": 70e9, "nu": 0.5}},
    {"boundary": {}},
    {"boundary": {"a": "fixed"}},                       # sözlük değil → CardError
    {"boundary": {"a": {"type": "symmetry", "normal": [1, 1, 0]}}},
    {"boundary": {"a": {"type": "displacement", "u": [None, None, None]}}},
])
def test_bozuk_kart_carderror(bozuk):
    with pytest.raises(CardError):
        check_card_schema({**KART, **bozuk})
