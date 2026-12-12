import numpy as np

from sax.utils import hash_dict


def test_hash_dict_accepts_nested_scalar_settings() -> None:
    settings = {"wl": 1.55, "device": {"length": 10, "name": "waveguide", "enabled": True}}
    equivalent = {
        "device": {"enabled": np.bool_(True), "name": "waveguide", "length": np.int64(10)},
        "wl": np.array(1.55),
    }
    assert hash_dict(settings) == hash_dict(equivalent)
    assert hash_dict(settings) != hash_dict({**settings, "wl": 1.56})


def test_hash_dict_accepts_noncontiguous_array_and_preserves_digest() -> None:
    values = np.array([1.0, 0.0, 2.0, 0.0])
    expected = 293994183115557452770945516705999982558
    assert hash_dict({"x": values[::2].copy()}) == expected
    assert hash_dict({"x": values[::2]}) == expected
