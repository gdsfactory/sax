import jax
import jax.numpy as jnp
import numpy as np
import pytest

import sax


def _model(gain: sax.FloatArrayLike = 1.0) -> sax.SDict:
    return sax.reciprocal({("in0", "out0"): jnp.asarray(gain)})


def _circuit(backend: sax.BackendLike) -> sax.Model:
    circuit, _ = sax.circuit(
        {
            "instances": {"a": "wg", "b": "wg"},
            "connections": {"a,out0": "b,in0"},
            "ports": {"in": "a,in0", "out": "b,out0"},
        },
        {"wg": _model},
        backend=backend,
    )
    return circuit


@pytest.mark.parametrize(
    "shapes", [((3, 1), (1, 4)), ((), (2, 3)), ((2, 1, 3), (4, 1)), ((), ())]
)
@pytest.mark.parametrize("backend", ["klu", "fg"])
def test_joint_broadcast(
    shapes: tuple[tuple[int, ...], tuple[int, ...]], backend: sax.BackendLike
) -> None:
    a = jnp.ones(shapes[0]) * 0.8
    b = jnp.ones(shapes[1]) * 0.5
    model = _circuit(backend)
    for evaluate in (model, jax.jit(model)):
        result = sax.sdict(evaluate(a={"gain": a}, b={"gain": b}))["in", "out"]
        assert result.shape == jnp.broadcast_shapes(a.shape, b.shape)
        np.testing.assert_allclose(result, a * b)
    derivative = jax.grad(
        lambda g: jnp.real(
            sax.sdict(model(a={"gain": a * g}, b={"gain": b}))["in", "out"]
        ).sum()
    )(1.0)
    np.testing.assert_allclose(derivative, jnp.sum(a * b))


def test_incompatible_shapes_rejected() -> None:
    model = _circuit("klu")
    with pytest.raises(ValueError, match=r"[Ii]ncompatible shapes"):
        model(a={"gain": jnp.ones((2,))}, b={"gain": jnp.ones((3,))})


def test_klu_matches_dictionary_values_by_port_pair() -> None:
    def device(gain: sax.FloatArrayLike = 0.9, reverse: bool = False) -> sax.SDict:
        entries = [
            (("in0", "out0"), gain),
            (("out0", "in0"), 0.3),
            (("in0", "in0"), 0.1),
        ]
        return dict(reversed(entries) if reverse else entries)

    netlist = {
        "instances": {"a": "dev", "b": "dev"},
        "connections": {"a,out0": "b,in0"},
        "ports": {"in0": "a,in0", "out0": "b,out0"},
    }
    klu, _ = sax.circuit(netlist, {"dev": device}, backend="klu")
    fg, _ = sax.circuit(netlist, {"dev": device}, backend="fg")
    gain = jnp.array([0.7, 0.9])

    def evaluate(model: sax.Model, values: jax.Array) -> jax.Array:
        return sax.sdict(model(a={"gain": values, "reverse": True}))["in0", "out0"]

    expected = 0.9 * gain
    np.testing.assert_allclose(evaluate(fg, gain), expected)
    np.testing.assert_allclose(evaluate(klu, gain), expected)
    np.testing.assert_allclose(jax.jit(lambda g: evaluate(klu, g))(gain), expected)
    derivative = jax.grad(lambda g: jnp.real(evaluate(klu, g)).sum())(gain)
    np.testing.assert_allclose(derivative, jnp.full_like(gain, 0.9))


def test_klu_rejects_replaced_dictionary_port_pair() -> None:
    def device(change: bool = False) -> sax.SDict:
        reflection = ("out0", "out0") if change else ("in0", "in0")
        return {("in0", "out0"): 0.9, reflection: 0.1}

    circuit, _ = sax.circuit(
        {"instances": {"a": "dev"}, "ports": {"in0": "a,in0", "out0": "a,out0"}},
        {"dev": device},
        backend="klu",
    )
    with pytest.raises(ValueError, match="a.*port pairs"):
        circuit(a={"change": True})
