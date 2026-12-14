"""Tests for the dielectric parameters of the RF transmission-line models.

``ep_r`` and ``ep_eff`` may be complex (``eps' - 1j*eps''``); ``tand`` must be
real; complex permittivity with a nonzero ``tand`` and gain are rejected.
"""

from collections.abc import Callable
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from sax.models import rf

# (model, name of the dielectric argument that is varied)
PERMITTIVITY_MODELS = [
    (partial(rf.cpw_epsilon_eff, 20e-6, 15e-6, 100e-6), "ep_r"),
    (partial(rf.cpw_z0, 20e-6, 15e-6), "ep_eff"),
    (partial(rf.cpw_thickness_correction, 20e-6, 15e-6, 0.2e-6), "ep_eff"),
    (partial(rf.microstrip_epsilon_eff, 20e-6, 100e-6), "ep_r"),
    (partial(rf.microstrip_z0, 20e-6, 100e-6), "ep_eff"),
    (
        # a lossy ep_r needs a lossy ep_eff: a real ep_eff with a lossy ep_r
        # would make the corrected ep_eff gain
        partial(
            rf.microstrip_thickness_correction,
            20e-6,
            100e-6,
            0.2e-6,
            ep_eff=6.0 - 0.06j,
        ),
        "ep_r",
    ),
    (
        partial(rf.microstrip_thickness_correction, 20e-6, 100e-6, 0.2e-6, ep_r=11.9),
        "ep_eff",
    ),
    (partial(rf.propagation_constant, 1e9), "ep_eff"),
    (partial(rf.propagation_constant, 1e9, 6.0), "ep_r"),
    # array-valued ep_r needs a frequency array of the same shape
    (partial(rf.coplanar_waveguide, f=np.array([1e9, 2e9])), "ep_r"),
    (partial(rf.microstrip, f=np.array([1e9, 2e9])), "ep_r"),
]

TAND_MODELS = [
    (partial(rf.propagation_constant, 1e9, 6.0), "tand"),
    (rf.coplanar_waveguide, "tand"),
    (rf.microstrip, "tand"),
]


@pytest.mark.parametrize("disable_jit", [True, False])
@pytest.mark.parametrize(
    "value",
    [
        11.9 - 0.119j,
        11.9 + 0j,
        np.complex128(11.9 - 0.119j),
        np.array([11.9, 11.9 - 0.119j]),
        jnp.array([11.9, 11.9 - 0.119j]),
    ],
    ids=["python", "zero-imaginary", "numpy-scalar", "numpy-array", "jax-array"],
)
@pytest.mark.parametrize(("model", "parameter"), TAND_MODELS)
def test_rejects_complex_loss_tangent(
    model: Callable,
    parameter: str,
    value: complex | np.ndarray | jax.Array,
    *,
    disable_jit: bool,
) -> None:
    with (
        jax.disable_jit(disable_jit),
        pytest.raises(TypeError, match=rf"{parameter} must be real"),
    ):
        model(**{parameter: value})


@pytest.mark.parametrize("disable_jit", [True, False])
@pytest.mark.parametrize(
    "value",
    [
        11.9 - 0.119j,
        11.9 + 0j,
        np.complex128(11.9 - 0.119j),
        np.array([11.9, 11.9 - 0.119j]),
        jnp.array([11.9, 11.9 - 0.119j]),
    ],
    ids=["python", "zero-imaginary", "numpy-scalar", "numpy-array", "jax-array"],
)
@pytest.mark.parametrize(("model", "parameter"), PERMITTIVITY_MODELS)
def test_accepts_complex_permittivity(
    model: Callable,
    parameter: str,
    value: complex | np.ndarray | jax.Array,
    *,
    disable_jit: bool,
) -> None:
    with jax.disable_jit(disable_jit):
        result = model(**{parameter: value})
    for leaf in jax.tree.leaves(result):
        assert np.all(np.isfinite(np.asarray(leaf)))


@pytest.mark.parametrize("disable_jit", [True, False])
@pytest.mark.parametrize(
    "value",
    [
        11.9 + 0.119j,
        np.complex128(11.9 + 1e-9j),
        np.array([11.9 - 0.1j, 11.9 + 0.1j]),
        jnp.array([11.9 - 0.1j, 11.9 + 0.1j]),
    ],
    ids=["python", "numpy-scalar", "numpy-array", "jax-array"],
)
@pytest.mark.parametrize(("model", "parameter"), PERMITTIVITY_MODELS)
def test_rejects_gain(
    model: Callable,
    parameter: str,
    value: complex | np.ndarray | jax.Array,
    *,
    disable_jit: bool,
) -> None:
    with (
        jax.disable_jit(disable_jit),
        pytest.raises(ValueError, match=rf"{parameter} has a positive imaginary part"),
    ):
        model(**{parameter: value})


@pytest.mark.parametrize("disable_jit", [True, False])
@pytest.mark.parametrize("tand", [0.01, np.array([0.0, 0.01]), jnp.array([0.01, 0.0])])
@pytest.mark.parametrize(
    "model",
    [
        partial(rf.propagation_constant, 1e9, 6.0, ep_r=11.9 - 0.1j),
        partial(rf.propagation_constant, 1e9, 6.0 - 0.1j, ep_r=11.9),
        partial(rf.coplanar_waveguide, ep_r=11.9 - 0.1j),
        partial(rf.microstrip, ep_r=11.9 - 0.1j),
        partial(rf.microstrip, ep_r=11.9 + 0j),
    ],
    ids=["gamma-ep_r", "gamma-ep_eff", "cpw", "microstrip", "microstrip-zero-imag"],
)
def test_rejects_complex_permittivity_with_nonzero_tand(
    model: Callable, tand: float | np.ndarray | jax.Array, *, disable_jit: bool
) -> None:
    with (
        jax.disable_jit(disable_jit),
        pytest.raises(ValueError, match=r"counted twice"),
    ):
        model(tand=tand)


@pytest.mark.parametrize("tand", [0.0, np.zeros(3), jnp.zeros(3)])
@pytest.mark.parametrize("model", [rf.coplanar_waveguide, rf.microstrip])
def test_complex_permittivity_with_zero_tand_is_accepted(
    model: Callable, tand: float | np.ndarray | jax.Array
) -> None:
    f = np.array([1e9, 10e9, 100e9])
    result = model(f=f, ep_r=11.9 - 0.1j, tand=tand)
    assert np.all(np.abs(result["o1", "o2"]) < 1.0)


@pytest.mark.parametrize("model", [rf.coplanar_waveguide, rf.microstrip])
def test_value_checks_are_skipped_for_traced_inputs(model: Callable) -> None:
    """Value-dependent checks need concrete values; under jit they are skipped."""

    @jax.jit
    def run(ep_r: jax.Array, tand: jax.Array) -> jax.Array:
        return model(f=jnp.array([1e9]), ep_r=ep_r, tand=tand)["o1", "o2"]

    assert np.all(np.isfinite(run(jnp.asarray(11.9 + 0.1j), jnp.asarray(0.0))))
    assert np.all(np.isfinite(run(jnp.asarray(11.9 - 0.1j), jnp.asarray(0.01))))


@pytest.mark.parametrize("model", [rf.coplanar_waveguide, rf.microstrip])
@pytest.mark.parametrize("disable_jit", [True, False])
@pytest.mark.parametrize("tand", [0.01, np.array([0.001, 0.01, 0.03])])
def test_real_loss_tangent_attenuates(
    model: Callable, tand: float | np.ndarray, *, disable_jit: bool
) -> None:
    f = np.array([1e9, 10e9, 100e9])
    with jax.disable_jit(disable_jit):
        lossless = model(f=f, ep_r=11.9, tand=0.0)
        lossy = model(f=f, ep_r=11.9, tand=tand)
        scalar_results = [
            model(f=frequency, ep_r=11.9, tand=loss)["o1", "o2"]
            for frequency, loss in zip(f, np.broadcast_to(tand, f.shape), strict=True)
        ]

    assert_allclose(np.abs(lossless["o1", "o2"]), 1.0, atol=1e-12)
    assert np.all(np.abs(lossy["o1", "o2"]) < 1.0)
    assert_allclose(lossy["o1", "o2"], scalar_results, rtol=1e-12)
