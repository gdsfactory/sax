# pyright: reportTypedDictNotRequiredAccess=false
"""Tests for connection models (interfaces between connected components)."""

from __future__ import annotations

import copy
import inspect
from functools import partial
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

import sax

WL = jnp.array([1.5, 1.55, 1.6])

TA = 0.9 * np.exp(0.3j)  # src: transmission
TB = 0.8 * np.exp(-0.2j)  # dst: transmission
RB = 0.3 - 0.1j  # dst: reflection at its "in" port
T = 0.7 * np.exp(0.5j)  # connection model: transmission
R1 = 0.2 + 0.1j  # connection model: reflection at the first port
R2 = -0.1j  # connection model: reflection at the second port


def two_port(t: complex, r1: complex = 0.0, r2: complex = 0.0) -> sax.Model:
    """Model of a 2-port with ports in/out, reflections r1 (in) and r2 (out)."""

    def model(wl: float = 1.55) -> sax.SDict:
        one = jnp.ones_like(jnp.asarray(wl), dtype=complex)
        return {
            ("in", "out"): t * one,
            ("out", "in"): t * one,
            ("in", "in"): r1 * one,
            ("out", "out"): r2 * one,
        }

    return model


MODELS = {
    "src": two_port(TA),
    "dst": two_port(TB, r1=RB),
    "dst0": two_port(TB),
}

CHAIN = {
    "instances": {"a": "src", "b": "dst"},
    "connections": {"a,out": "b,in"},
    "ports": {"in": "a,in", "out": "b,out"},
}


def _chain_s21(t: complex, r2: complex) -> complex:
    return TA * t * TB / (1 - r2 * RB)


def _chain_s11(t: complex, r1: complex, r2: complex) -> complex:
    return TA**2 * (r1 + t**2 * RB / (1 - r2 * RB))


def _evaluate(
    netlist: dict,
    models: dict | None = None,
    **kwargs: Any,  # noqa: ANN401
) -> sax.SDict:
    model, _ = sax.circuit(netlist, MODELS if models is None else models, **kwargs)
    return model(wl=WL)


def _assert_same(s1: sax.SDict, s2: sax.SDict) -> None:
    assert set(s1) == set(s2)
    for k in s1:
        np.testing.assert_array_equal(np.asarray(s1[k]), np.asarray(s2[k]))


MZI = {
    "instances": {
        "lft": "coupler",
        "top": "waveguide",
        "btm": "waveguide",
        "rgt": "coupler",
    },
    "connections": {
        "lft,out0": "btm,in0",
        "btm,out0": "rgt,in0",
        "lft,out1": "top,in0",
        "top,out0": "rgt,in1",
    },
    "ports": {
        "in0": "lft,in0",
        "in1": "lft,in1",
        "out0": "rgt,out0",
        "out1": "rgt,out1",
    },
}
MZI_MODELS = {"coupler": sax.models.coupler_ideal, "waveguide": sax.models.straight}


def test_no_connection_models_is_unchanged() -> None:
    kwargs = {"wl": WL, "top": {"length": 25.0}}
    reference_model, reference_info = sax.circuit(MZI, MZI_MODELS)
    reference = reference_model(**kwargs)
    unmatched = {("waveguide", "in0", "coupler", "in0"): two_port(0.5)}
    for connection_models in (None, {}, unmatched, lambda *_: None):
        model, info = sax.circuit(MZI, MZI_MODELS, connection_models=connection_models)
        _assert_same(model(**kwargs), reference)
        assert set(info.models) == set(reference_info.models)
        assert set(info.dag.nodes) == set(reference_info.dag.nodes)


def test_identity_connection_model_is_unchanged() -> None:
    def identity(wl: float = 1.55) -> sax.SDict:
        one = jnp.ones_like(jnp.asarray(wl), dtype=complex)
        return {("in", "out"): one, ("out", "in"): one}

    reference = _evaluate(CHAIN)
    connection_models = {("src", "out", "dst", "in"): identity}
    patched = _evaluate(CHAIN, connection_models=connection_models)
    assert set(patched) == set(reference)
    for k in reference:
        np.testing.assert_allclose(patched[k], reference[k], rtol=1e-12, atol=1e-14)


def test_identity_connection_model_on_mzi() -> None:
    kwargs = {"wl": WL, "top": {"length": 25.0}}
    reference = sax.circuit(MZI, MZI_MODELS)[0](**kwargs)
    model, info = sax.circuit(
        MZI,
        MZI_MODELS,
        connection_models=lambda *_: sax.models.connection_mismatch,
    )
    patched = model(**kwargs)
    assert sum(name.startswith("_connection_model_") for name in info.models) == 1
    for k in reference:
        np.testing.assert_allclose(patched[k], reference[k], rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("backend", ["klu", "fg"])
def test_connection_model_matches_hand_cascade(backend: str) -> None:
    s = _evaluate(
        CHAIN,
        connection_models={("src", "out", "dst", "in"): two_port(T, R1, R2)},
        backend=backend,
    )
    np.testing.assert_allclose(s["in", "out"], _chain_s21(T, R2), rtol=1e-6)
    np.testing.assert_allclose(s["out", "in"], _chain_s21(T, R2), rtol=1e-6)
    np.testing.assert_allclose(s["in", "in"], _chain_s11(T, R1, R2), rtol=1e-6)
    # the ideal connection gives something else
    ideal = _evaluate(CHAIN, backend=backend)
    assert not np.allclose(ideal["in", "out"], s["in", "out"])


def test_connection_model_in_nets_form() -> None:
    netlist = {
        "instances": {"a": "src", "b": "dst"},
        "nets": [{"p1": "a,out", "p2": "b,in"}],
        "ports": {"in": "a,in", "out": "b,out"},
    }
    s = _evaluate(
        netlist, connection_models={("src", "out", "dst", "in"): two_port(T, R1, R2)}
    )
    np.testing.assert_allclose(s["in", "out"], _chain_s21(T, R2), rtol=1e-6)
    np.testing.assert_allclose(s["in", "in"], _chain_s11(T, R1, R2), rtol=1e-6)


def test_connection_model_order_insensitive_and_flipped() -> None:
    direct = {("src", "out", "dst", "in"): two_port(T, R1, R2)}
    expected = _evaluate(CHAIN, connection_models=direct)

    # key given in the other order: the 2-port is flipped (r1 now faces dst)
    reverse_key = {("dst", "in", "src", "out"): two_port(T, R2, R1)}
    _assert_close(_evaluate(CHAIN, connection_models=reverse_key), expected)

    # connection written in the other order
    reversed_net = {**CHAIN, "connections": {"b,in": "a,out"}}
    _assert_close(_evaluate(reversed_net, connection_models=direct), expected)
    _assert_close(_evaluate(reversed_net, connection_models=reverse_key), expected)

    # without the flip the same key gives a different (wrong) answer: the flip
    # is real, and this model is not symmetric
    not_flipped = {("dst", "in", "src", "out"): two_port(T, R1, R2)}
    other = _evaluate(CHAIN, connection_models=not_flipped)
    assert not np.allclose(other["in", "out"], expected["in", "out"])
    np.testing.assert_allclose(other["in", "out"], _chain_s21(T, R1), rtol=1e-6)


def test_connection_models_callable() -> None:
    calls: list[tuple] = []

    def fallback(
        inst1: str, port1: str, inst2: str, port2: str, netlist: dict
    ) -> object:
        calls.append((inst1, port1, inst2, port2, sorted(netlist["instances"])))
        return two_port(T, R1, R2) if inst1 == "a" else None

    s = _evaluate(CHAIN, connection_models=fallback)
    assert calls == [("a", "out", "b", "in", ["a", "b"])]
    np.testing.assert_allclose(s["in", "out"], _chain_s21(T, R2), rtol=1e-6)

    s = _evaluate(
        {**CHAIN, "connections": {"b,in": "a,out"}}, connection_models=fallback
    )
    assert len(calls) == 2  # called with the connection as written: no match
    np.testing.assert_allclose(s["in", "out"], TA * TB, rtol=1e-6)


def test_connection_models_recursive_netlist_patched_at_every_level() -> None:
    t1, t2 = 0.9 * np.exp(0.1j), 0.6 * np.exp(-0.4j)
    recnet = {
        "top_level": {
            "instances": {"x": "sub", "y": "dst0"},
            "connections": {"x,out": "y,in"},
            "ports": {"in": "x,in", "out": "y,out"},
        },
        "sub": {
            "instances": {"a": "src", "b": "dst0"},
            "connections": {"a,out": "b,in"},
            "ports": {"in": "a,in", "out": "b,out"},
        },
    }
    connection_models = {
        ("src", "out", "dst0", "in"): two_port(t1),
        ("sub", "out", "dst0", "in"): two_port(t2),
    }

    patched, new_models = sax.netlists.insert_connection_models(
        sax.into[sax.RecursiveNetlist](recnet), connection_models
    )
    assert set(new_models) == {"_connection_model_0", "_connection_model_1"}
    for level in ("top_level", "sub"):
        instances = patched[level]["instances"]
        assert [i for i in instances if i.startswith("_connection")] == [
            "_connection_0"
        ]
        assert len(patched[level]["connections"]) == 2

    s = _evaluate(recnet, connection_models=connection_models)
    np.testing.assert_allclose(s["in", "out"], TA * t1 * TB * t2 * TB, rtol=1e-6)

    # only the lower level
    lower_only = {("src", "out", "dst0", "in"): two_port(t1)}
    s = _evaluate(recnet, connection_models=lower_only)
    np.testing.assert_allclose(s["in", "out"], TA * t1 * TB * TB, rtol=1e-6)


def test_connection_models_do_not_mutate_input() -> None:
    netlist = copy.deepcopy(CHAIN)
    _evaluate(netlist, connection_models={("src", "out", "dst", "in"): two_port(T)})
    assert netlist == CHAIN


def test_connection_model_with_probe() -> None:
    s = _evaluate(
        CHAIN,
        connection_models={("src", "out", "dst", "in"): two_port(T, R1, R2)},
        probes={"mid": "b,in"},
    )
    # the probe sits behind the interface, at the input of b
    np.testing.assert_allclose(s["in", "mid_fwd"], TA * T / (1 - R2 * RB), rtol=1e-6)


def test_connection_model_settings() -> None:
    model, info = sax.circuit(
        CHAIN,
        MODELS,
        connection_models={
            ("src", "out", "dst", "in"): partial(
                sax.models.connection_mismatch, z1=1.0, z2=2.0
            )
        },
    )
    assert "_connection_0" in inspect.signature(model).parameters
    base = model(wl=WL)
    s_11 = (2.0 - 1.0) / (2.0 + 1.0)
    t = np.sqrt(1 - s_11**2)
    np.testing.assert_allclose(base["in", "out"], _chain_s21(t, -s_11), rtol=1e-6)
    changed = model(wl=WL, _connection_0={"z2": 1.0})
    np.testing.assert_allclose(changed["in", "out"], TA * TB, rtol=1e-6)
    assert "_connection_model_0" in info.models


def test_connection_models_array_instances() -> None:
    netlist = {
        "instances": {"a": "src", "b": {"component": "dst0"}},
        "connections": {"a,out": "b<0.0>,in"},
        "ports": {"in": "a,in", "out": "b<0.0>,out"},
    }
    s = _evaluate(
        netlist, connection_models={("src", "out", "dst0", "in"): two_port(T)}
    )
    np.testing.assert_allclose(s["in", "out"], TA * T * TB, rtol=1e-6)


def test_connection_models_invalid() -> None:
    not_a_mapping: Any = [1, 2]
    with pytest.raises(TypeError, match="mapping"):
        _evaluate(CHAIN, connection_models=not_a_mapping)

    short_key: Any = {("src", "out"): two_port(T)}
    with pytest.raises(TypeError, match="tuples of strings"):
        _evaluate(CHAIN, connection_models=short_key)

    not_a_model: Any = {("src", "out", "dst", "in"): 1.0}
    with pytest.raises(TypeError, match="not callable"):
        _evaluate(CHAIN, connection_models=not_a_model)

    def three_port(wl: float = 1.55) -> sax.SDict:
        one = jnp.ones_like(jnp.asarray(wl), dtype=complex)
        return {("a", "b"): one, ("b", "c"): one}

    with pytest.raises(ValueError, match="2-port"):
        _evaluate(CHAIN, connection_models={("src", "out", "dst", "in"): three_port})


def _assert_close(s1: sax.SDict, s2: sax.SDict) -> None:
    assert set(s1) == set(s2)
    for k in s1:
        np.testing.assert_allclose(s1[k], s2[k], rtol=1e-6, atol=1e-10)


# connection_mismatch -----------------------------------------------------------


def _mismatch_matrix(
    z1: sax.ComplexArrayLike,
    z2: sax.ComplexArrayLike,
    wl: sax.FloatArrayLike | None = None,
) -> np.ndarray:
    kwargs = {} if wl is None else {"wl": wl}
    s = sax.models.connection_mismatch(z1, z2, **kwargs)
    p = sax.PortNamer(1, 1)
    a, b = p.in0, p.out0
    # S-dict keys are (input, output); the matrix is indexed (output, input)
    return np.stack(
        [
            np.stack([s[a, a], s[b, a]], -1),
            np.stack([s[a, b], s[b, b]], -1),
        ],
        -2,
    )


def test_connection_mismatch_matched() -> None:
    for z in (1.0, 50.0):
        s = _mismatch_matrix(z, z)
        np.testing.assert_allclose(s, [[0, 1], [1, 0]], atol=1e-14)


def test_connection_mismatch_equal_complex_references_power_waves() -> None:
    # power waves: two equal complex references are not an ideal connection,
    # but the two-port is still lossless
    z = 40 + 10j
    s = _mismatch_matrix(z, z)
    np.testing.assert_allclose(s[0, 0], 1j * z.imag / z)
    np.testing.assert_allclose(s[1, 1], 1j * z.imag / z)
    np.testing.assert_allclose(s.conj().T @ s, np.eye(2), atol=1e-14)


def test_connection_mismatch_real_impedances() -> None:
    z1, z2 = 50.0, 75.0
    s = _mismatch_matrix(z1, z2)
    gamma = (z2 - z1) / (z2 + z1)
    np.testing.assert_allclose(s[0, 0], gamma)
    np.testing.assert_allclose(s[1, 1], -gamma)
    np.testing.assert_allclose(s[0, 1], np.sqrt(1 - gamma**2))
    np.testing.assert_allclose(s[1, 0], np.sqrt(1 - gamma**2))
    # direction: from the low to the high impedance gives a positive reflection
    assert s[0, 0].real > 0


def test_connection_mismatch_effective_index() -> None:
    n1, n2 = 2.4, 2.8
    s = _mismatch_matrix(1 / n1, 1 / n2)
    np.testing.assert_allclose(s[0, 0], (n1 - n2) / (n1 + n2))
    np.testing.assert_allclose(abs(s[0, 1]) ** 2 + abs(s[0, 0]) ** 2, 1.0)


def test_connection_mismatch_is_passive_and_lossless() -> None:
    rng = np.random.default_rng(0)
    n = 50
    z1 = rng.uniform(5, 100, n)
    z2 = rng.uniform(5, 100, n)
    s = _mismatch_matrix(z1, z2)
    assert s.shape == (n, 2, 2)
    singular_values = np.linalg.svd(s, compute_uv=False)
    assert singular_values.max() <= 1 + 1e-12
    np.testing.assert_allclose(singular_values, 1.0, atol=1e-12)  # ideal thru


def test_connection_mismatch_complex_power_flow() -> None:
    """Complex reference on one side: power from port 1 is reflected or passed."""
    z1, z2 = 1.0, 1.0 + 1.0j  # same real part, complex second reference
    s = _mismatch_matrix(z1, z2)
    np.testing.assert_allclose(abs(s[0, 0]) ** 2 + abs(s[1, 0]) ** 2, 1.0)
    np.testing.assert_allclose(s[0, 0], 1j / (2 + 1j))


def test_connection_mismatch_frequency_arrays() -> None:
    z1 = jnp.linspace(40, 60, 3)
    z2 = jnp.linspace(70, 90, 3)
    s = _mismatch_matrix(z1, z2, wl=WL)
    assert s.shape == (3, 2, 2)
    np.testing.assert_allclose(s[:, 0, 0], (z2 - z1) / (z2 + z1), rtol=1e-6)
    # scalar impedances broadcast against the wavelength grid
    assert _mismatch_matrix(50.0, 75.0, wl=WL).shape == (3, 2, 2)


def test_connection_mismatch_matches_skrf() -> None:
    skrf = pytest.importorskip("skrf")
    from skrf.network import impedance_mismatch

    z1 = np.array([50.0, 40.0 + 10j, 20.0 - 5j])
    z2 = np.array([75.0, 60.0 - 20j, 120.0 + 30j])
    ours = _mismatch_matrix(z1, z2)
    reference = impedance_mismatch(z1, z2, s_def="power")
    np.testing.assert_allclose(ours, reference, rtol=1e-6, atol=1e-12)
    # real impedances: identical for every wave definition
    real = np.array([50.0, 25.0, 120.0]), np.array([75.0, 50.0, 30.0])
    for s_def in ("power", "pseudo", "traveling"):
        np.testing.assert_allclose(
            _mismatch_matrix(*real),
            impedance_mismatch(*real, s_def=s_def),
            rtol=1e-6,
            atol=1e-12,
        )

    # real step: renormalising an ideal thru between two port references
    z1_real, z2_real = 50.0, 75.0
    frequency = skrf.Frequency(1, 3, 3, "GHz")
    thru = skrf.Network(
        frequency=frequency,
        s=np.tile(np.array([[0, 1], [1, 0]], dtype=complex), (3, 1, 1)),
        z0=50,
    )
    thru.renormalize(np.array([z1_real, z2_real]))
    np.testing.assert_allclose(
        thru.s, _mismatch_matrix(z1_real, z2_real) * np.ones((3, 1, 1)), atol=1e-3
    )


def test_connection_mismatch_as_connection_model() -> None:
    """A mismatch connection model reproduces the interface by hand."""
    n1, n2 = 2.4, 2.8
    s = _evaluate(
        CHAIN,
        connection_models={
            ("src", "out", "dst", "in"): partial(
                sax.models.connection_mismatch, z1=1 / n1, z2=1 / n2
            )
        },
    )
    gamma = (n1 - n2) / (n1 + n2)
    t = np.sqrt(1 - gamma**2)
    np.testing.assert_allclose(s["in", "out"], _chain_s21(t, -gamma), rtol=1e-6)
    np.testing.assert_allclose(s["in", "in"], _chain_s11(t, gamma, -gamma), rtol=1e-6)


# required_connection_models ----------------------------------------------------


def test_required_connection_models() -> None:
    netlist = {
        "instances": {"b": "bend", "c": "coupler", "s": "straight"},
        "connections": {"b,o2": "c,o1", "c,o3": "s,o1"},
        "ports": {"in": "b,o1", "out": "s,o2"},
    }
    assert sax.required_connection_models(netlist) == [
        ("bend", "o2", "coupler", "o1"),
        ("coupler", "o3", "straight", "o1"),
    ]


def test_required_connection_models_distinct_and_nets() -> None:
    netlist = {
        "instances": {
            "s1": "straight",
            "s2": "straight",
            "s3": {"component": "straight", "settings": {"length": 5}},
            "t": "taper",
        },
        "connections": {"s1,o2": "s2,o1", "s3,o2": "t,o1"},
        "nets": [
            {"p1": "s2,o2", "p2": "s3,o1"},  # same pair as s1,o2 -> s2,o1
            {"p1": "s2,o1", "p2": "s1,o2"},  # same pair, other order
            {"p1": "o,o1", "p2": "t,o2"},  # unknown instance: ignored
            {"p1": "t,o2", "p2": "s1,o1"},  # a new pair
        ],
        "ports": {"in": "s1,o1", "out": "s3,o2"},
    }
    assert sax.required_connection_models(netlist) == [
        ("straight", "o2", "straight", "o1"),
        ("straight", "o2", "taper", "o1"),
        ("taper", "o2", "straight", "o1"),
    ]


def test_required_connection_models_recursive() -> None:
    recnet = {
        "top_level": {
            "instances": {"x": "sub", "y": "straight"},
            "connections": {"x,out": "y,o1"},
            "ports": {"in": "x,in"},
        },
        "sub": {
            "instances": {"a": "bend", "b": "bend"},
            "connections": {"a,o2": "b,o1"},
            "ports": {"in": "a,o1", "out": "b,o2"},
        },
        "unused": {
            "instances": {"a": "coupler", "b": "coupler"},
            "connections": {"a,o2": "b,o1"},
            "ports": {"in": "a,o1"},
        },
    }
    assert sax.required_connection_models(sax.into[sax.RecursiveNetlist](recnet)) == [
        ("sub", "out", "straight", "o1"),
        ("bend", "o2", "bend", "o1"),
    ]


def test_required_connection_models_keys_match_circuit() -> None:
    (key,) = sax.required_connection_models(CHAIN)
    s = _evaluate(CHAIN, connection_models={key: two_port(T, R1, R2)})
    np.testing.assert_allclose(s["in", "out"], _chain_s21(T, R2), rtol=1e-6)
