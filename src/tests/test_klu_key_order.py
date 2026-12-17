import jax
import jax.numpy as jnp
import numpy as np
import pytest

import sax


def _device(
    gain: sax.FloatArrayLike = 0.9, order: int = 0
) -> sax.SDict:
    terms = {
        ("in0", "out0"): jnp.asarray(gain),
        ("out0", "in0"): jnp.asarray(0.3),
        ("in0", "in0"): jnp.asarray(0.1),
    }
    if order == 2:
        terms["out0", "out0"] = terms.pop(("in0", "in0"))
    elif order == 1:
        terms = dict(reversed(tuple(terms.items())))
    return terms


def _circuit(backend: sax.BackendLike) -> sax.Model:
    circuit, _ = sax.circuit(
        {
            "instances": {"a": "device", "b": "device"},
            "connections": {"a,out0": "b,in0"},
            "ports": {"in": "a,in0", "out": "b,out0"},
        },
        {"device": _device},
        backend=backend,
    )
    return circuit


def test_klu_uses_port_pairs_not_sdict_order() -> None:
    klu = _circuit("klu")
    fg = _circuit("fg")
    gain = jnp.array([0.7, 0.8, 0.9])

    def evaluate(gain: jax.Array) -> sax.SDict:
        return sax.sdict(klu(a={"gain": gain, "order": 1}, b={"gain": 0.8}))

    expected = sax.sdict(fg(a={"gain": gain, "order": 1}, b={"gain": 0.8}))
    for result in (evaluate(gain), jax.jit(evaluate)(gain)):
        for key in (("in", "out"), ("out", "in"), ("in", "in")):
            np.testing.assert_allclose(result[key], expected[key], atol=1e-12)
        np.testing.assert_allclose(result["in", "out"], gain * 0.8, atol=1e-12)
        np.testing.assert_allclose(result["out", "in"], 0.3**2, atol=1e-12)

    derivative = jax.grad(lambda g: jnp.real(evaluate(g)["in", "out"]).sum())(gain)
    np.testing.assert_allclose(derivative, jnp.full_like(gain, 0.8), atol=1e-12)


def test_klu_rejects_changed_sdict_pairs_with_same_entry_count() -> None:
    klu = _circuit("klu")
    with pytest.raises(ValueError, match="KLU instance 'a' changed its S-parameter port pairs"):
        klu(a={"order": 2})
