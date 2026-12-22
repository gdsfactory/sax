"""The klu backend takes the values of an ``SDict`` by port pair."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import sax

NETLIST = {
    "instances": {"a": "dev", "b": "dev"},
    "connections": {"a,out0": "b,in0"},
    "ports": {"in0": "a,in0", "out0": "b,out0"},
}


def _device(
    r: sax.FloatArrayLike = 0.1, *, through_first: bool = True, lossy: bool = True
) -> sax.SDict:
    """A device whose key order, and with ``lossy`` its keys, are settings."""
    t = jnp.sqrt(1 - jnp.asarray(r) ** 2)
    items = [(("in0", "out0"), t), (("in0", "in0"), r), (("out0", "out0"), -r)]
    if not through_first:
        items.reverse()
    if not lossy:
        items = [(k, v) for k, v in items if k == ("in0", "out0")]
    return sax.reciprocal(dict(items))


def _circuit(backend: sax.BackendLike) -> sax.Model:
    return sax.circuit(NETLIST, {"dev": _device}, backend=backend)[0]


@pytest.mark.parametrize("jit", [False, True])
def test_key_order_does_not_change_the_result(*, jit: bool) -> None:
    r = jnp.linspace(0.1, 0.3, 4)

    def evaluate(backend: sax.BackendLike, r: jax.Array, **order: bool) -> sax.SDict:
        s = _circuit(backend)(a={"r": r, **order}, b={"r": r, **order})
        return sax.sdict(s)

    if jit:
        evaluate = jax.jit(evaluate, static_argnames=("backend", "through_first"))
    expected = evaluate("filipsson_gunnar", r, through_first=False)
    for through_first in (True, False):
        result = evaluate("klu", r, through_first=through_first)
        for pair, value in expected.items():
            np.testing.assert_allclose(result[pair], value, atol=1e-12)
    np.testing.assert_allclose(
        expected["in0", "out0"], (1 - r**2) / (1 + r**2), atol=1e-12
    )


def test_other_port_pairs_are_an_error() -> None:
    with pytest.raises(ValueError, match="instance 'b' returns other port pairs"):
        _circuit("klu")(b={"lossy": False})
