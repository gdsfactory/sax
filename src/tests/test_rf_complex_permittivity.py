"""Complex permittivity in the CPW and microstrip models.

Convention: ``eps = eps' - 1j*eps''``, so a lossy dielectric has a negative
imaginary part.
"""

from collections.abc import Callable
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import sax
from sax.constants import C_M_S
from sax.models import rf

pytest.importorskip("jaxellip")

Num = float | complex | np.ndarray | jax.Array
Pair = tuple[jax.Array, jax.Array]

TANDS = [1e-4, 1e-3, 1e-2]
LENGTH_UM = 10000.0


# ---------------------------------------------------------------------------
# Reference: the real-only implementation as it was before complex permittivity
# was supported. Real inputs must reproduce it bit for bit.
# ---------------------------------------------------------------------------


@partial(jax.jit, inline=True)
def _ref_cpw_epsilon_eff(w: Num, s: Num, h: Num, ep_r: Num) -> jax.Array:
    w = jnp.asarray(w, dtype=float)
    s = jnp.asarray(s, dtype=float)
    h = jnp.asarray(h, dtype=float)
    ep_r = jnp.asarray(ep_r, dtype=float)
    k0 = w / (w + 2.0 * s)
    k1 = jnp.sinh(jnp.pi * w / (4.0 * h)) / jnp.sinh(jnp.pi * (w + 2.0 * s) / (4.0 * h))
    q1 = rf.ellipk_ratio(k1**2) / rf.ellipk_ratio(k0**2)
    return 1.0 + q1 * (ep_r - 1.0) / 2.0


@partial(jax.jit, inline=True)
def _ref_cpw_z0(w: Num, s: Num, ep_eff: Num) -> jax.Array:
    w = jnp.asarray(w, dtype=float)
    s = jnp.asarray(s, dtype=float)
    ep_eff = jnp.asarray(ep_eff, dtype=float)
    k0 = w / (w + 2.0 * s)
    return 30.0 * jnp.pi / (jnp.sqrt(ep_eff) * rf.ellipk_ratio(k0**2))


@partial(jax.jit, inline=True)
def _ref_cpw_thickness_correction(w: Num, s: Num, t: Num, ep_eff: Num) -> Pair:
    w = jnp.asarray(w, dtype=float)
    s = jnp.asarray(s, dtype=float)
    t = jnp.asarray(t, dtype=float)
    ep_eff = jnp.asarray(ep_eff, dtype=float)

    k0 = w / (w + 2.0 * s)
    q0 = rf.ellipk_ratio(k0**2)

    t_safe = jnp.where(t < 1e-15, 1e-15, t)
    delta = (1.25 * t / jnp.pi) * (1.0 + jnp.log(4.0 * jnp.pi * w / t_safe))

    ke = k0 + (1.0 - k0**2) * delta / (2.0 * s)
    ke = jnp.clip(ke, 1e-12, 1.0 - 1e-12)

    ep_eff_t = ep_eff - (0.7 * (ep_eff - 1.0) * t / s) / (q0 + 0.7 * t / s)
    z0_t = 30.0 * jnp.pi / (jnp.sqrt(ep_eff_t) * rf.ellipk_ratio(ke**2))

    ep_eff_t = jnp.where(t <= 0, ep_eff, ep_eff_t)
    z0_t = jnp.where(t <= 0, _ref_cpw_z0(w, s, ep_eff), z0_t)
    return ep_eff_t, z0_t


@partial(jax.jit, inline=True)
def _ref_microstrip_epsilon_eff(w: Num, h: Num, ep_r: Num) -> jax.Array:
    w = jnp.asarray(w, dtype=float)
    h = jnp.asarray(h, dtype=float)
    ep_r = jnp.asarray(ep_r, dtype=float)

    u = w / h
    f_u = 1.0 / jnp.sqrt(1.0 + 12.0 / u)
    narrow_correction = 0.04 * (1.0 - u) ** 2
    f_u = jnp.where(u < 1.0, f_u + narrow_correction, f_u)
    return (ep_r + 1.0) / 2.0 + (ep_r - 1.0) / 2.0 * f_u


@partial(jax.jit, inline=True)
def _ref_microstrip_z0(w: Num, h: Num, ep_eff: Num) -> jax.Array:
    w = jnp.asarray(w, dtype=float)
    h = jnp.asarray(h, dtype=float)
    ep_eff = jnp.asarray(ep_eff, dtype=float)

    u = w / h
    z_narrow = (60.0 / jnp.sqrt(ep_eff)) * jnp.log(8.0 / u + u / 4.0)
    z_wide = (
        120.0 * jnp.pi / (jnp.sqrt(ep_eff) * (u + 1.393 + 0.667 * jnp.log(u + 1.444)))
    )
    return jnp.where(u <= 1.0, z_narrow, z_wide)


@partial(jax.jit, inline=True)
def _ref_microstrip_thickness_correction(
    w: Num, h: Num, t: Num, ep_r: Num, ep_eff: Num
) -> tuple[jax.Array, jax.Array, jax.Array]:
    w = jnp.asarray(w, dtype=float)
    h = jnp.asarray(h, dtype=float)
    t = jnp.asarray(t, dtype=float)
    ep_r = jnp.asarray(ep_r, dtype=float)
    ep_eff = jnp.asarray(ep_eff, dtype=float)

    term = jnp.sqrt((t / h) ** 2 + (t / (w * jnp.pi + 1.1 * t * jnp.pi)) ** 2)
    term_safe = jnp.where(term < 1e-15, 1.0, term)
    w_eff = w + (t / jnp.pi) * jnp.log(4.0 * jnp.e / term_safe)

    ep_eff_t = ep_eff - (ep_r - 1.0) * t / h / (4.6 * jnp.sqrt(w / h))
    z0_t = _ref_microstrip_z0(w_eff, h, ep_eff_t)

    w_eff = jnp.where(t <= 0, w, w_eff)
    ep_eff_t = jnp.where(t <= 0, ep_eff, ep_eff_t)
    z0_t = jnp.where(t <= 0, _ref_microstrip_z0(w, h, ep_eff), z0_t)
    return w_eff, ep_eff_t, z0_t


@partial(jax.jit, inline=True)
def _ref_propagation_constant(
    f: Num, ep_eff: Num, tand: Num = 0.0, ep_r: Num = 1.0
) -> jax.Array:
    f = jnp.asarray(f, dtype=float)
    ep_eff = jnp.asarray(ep_eff, dtype=float)
    tand = jnp.asarray(tand, dtype=float)
    ep_r = jnp.asarray(ep_r, dtype=float)

    beta = 2.0 * jnp.pi * f * jnp.sqrt(ep_eff) / C_M_S

    denom = jnp.where(jnp.abs(ep_r - 1.0) < 1e-15, 1.0, ep_r - 1.0)
    alpha_d = (
        jnp.pi * f / C_M_S * (ep_r / jnp.sqrt(ep_eff)) * ((ep_eff - 1.0) / denom) * tand
    )
    alpha_d = jnp.where(jnp.abs(ep_r - 1.0) < 1e-15, 0.0, alpha_d)
    return alpha_d + 1j * beta


@partial(jax.jit, inline=True)
def _ref_coplanar_waveguide(
    f: Num,
    length: Num,
    width: Num,
    gap: Num,
    thickness: Num,
    substrate_thickness: Num,
    ep_r: Num,
    tand: Num,
) -> Pair:
    f = jnp.asarray(f)
    f_flat = f.ravel()
    w_m = width * 1e-6
    s_m = gap * 1e-6
    t_m = thickness * 1e-6
    h_m = substrate_thickness * 1e-6
    length_m = jnp.asarray(length) * 1e-6

    ep_eff = _ref_cpw_epsilon_eff(w_m, s_m, h_m, ep_r)
    ep_eff_t, z0_val = _ref_cpw_thickness_correction(w_m, s_m, t_m, ep_eff)
    gamma = _ref_propagation_constant(f_flat, ep_eff_t, tand=tand, ep_r=ep_r)
    s11, s21 = rf.transmission_line_s_params(gamma, z0_val, length_m)
    return s11.reshape(f.shape), s21.reshape(f.shape)


@partial(jax.jit, inline=True)
def _ref_microstrip(
    f: Num,
    length: Num,
    width: Num,
    substrate_thickness: Num,
    thickness: Num,
    ep_r: Num,
    tand: Num,
) -> Pair:
    f = jnp.asarray(f)
    f_flat = f.ravel()
    w_m = width * 1e-6
    h_m = substrate_thickness * 1e-6
    t_m = thickness * 1e-6
    length_m = jnp.asarray(length) * 1e-6

    ep_eff = _ref_microstrip_epsilon_eff(w_m, h_m, ep_r)
    _w_eff, ep_eff_t, z0_val = _ref_microstrip_thickness_correction(
        w_m, h_m, t_m, ep_r, ep_eff
    )
    gamma = _ref_propagation_constant(f_flat, ep_eff_t, tand=tand, ep_r=ep_r)
    s11, s21 = rf.transmission_line_s_params(gamma, z0_val, length_m)
    return s11.reshape(f.shape), s21.reshape(f.shape)


# (width, gap, substrate height, thickness) in micrometers
CPW_GEOMETRIES = [
    (10.0, 6.0, 500.0, 0.0),
    (10.0, 6.0, 500.0, 0.2),
    (20.0, 15.0, 100.0, 1.0),
    (100.0, 2.0, 500.0, 2.0),
    (1.0, 20.0, 500.0, 0.5),
]
# (width, substrate height, thickness) in micrometers
MICROSTRIP_GEOMETRIES = [
    (10.0, 500.0, 0.2),  # narrow, w/h < 1
    (600.0, 635.0, 5.0),  # just below w/h = 1
    (635.0, 635.0, 5.0),  # w/h = 1
    (2000.0, 635.0, 10.0),  # wide
    (10.0, 100.0, 0.0),  # no thickness correction
]
EP_R = [1.0, 4.0, 11.45]
LOSSES = [0.0, 0.01]
FREQUENCIES = np.array([1e9, 5e9, 20e9, 77e9])


def _um(*values: float) -> tuple[float, ...]:
    return tuple(v * 1e-6 for v in values)


# ---------------------------------------------------------------------------
# Real input is unchanged (bit for bit)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ep_r", EP_R)
@pytest.mark.parametrize("geometry", CPW_GEOMETRIES)
def test_real_input_unchanged_cpw_helpers(
    geometry: tuple[float, ...], ep_r: float
) -> None:
    w, s, h, t = _um(*geometry)

    ep_eff = rf.cpw_epsilon_eff(w, s, h, ep_r)
    ref_ep_eff = _ref_cpw_epsilon_eff(w, s, h, ep_r)
    assert_array_equal(ep_eff, ref_ep_eff)

    assert_array_equal(rf.cpw_z0(w, s, ep_eff), _ref_cpw_z0(w, s, ref_ep_eff))

    got = rf.cpw_thickness_correction(w, s, t, ep_eff)
    ref = _ref_cpw_thickness_correction(w, s, t, ref_ep_eff)
    for g, r in zip(got, ref, strict=True):
        assert_array_equal(g, r)


@pytest.mark.parametrize("ep_r", EP_R)
@pytest.mark.parametrize("geometry", MICROSTRIP_GEOMETRIES)
def test_real_input_unchanged_microstrip_helpers(
    geometry: tuple[float, ...], ep_r: float
) -> None:
    w, h, t = _um(*geometry)

    ep_eff = rf.microstrip_epsilon_eff(w, h, ep_r)
    ref_ep_eff = _ref_microstrip_epsilon_eff(w, h, ep_r)
    assert_array_equal(ep_eff, ref_ep_eff)

    assert_array_equal(rf.microstrip_z0(w, h, ep_eff), _ref_microstrip_z0(w, h, ep_eff))

    got = rf.microstrip_thickness_correction(w, h, t, ep_r, ep_eff)
    ref = _ref_microstrip_thickness_correction(w, h, t, ep_r, ref_ep_eff)
    for g, r in zip(got, ref, strict=True):
        assert_array_equal(g, r)


@pytest.mark.parametrize("tand", LOSSES)
@pytest.mark.parametrize("ep_r", EP_R)
def test_real_input_unchanged_propagation_constant(ep_r: float, tand: float) -> None:
    ep_eff = np.linspace(1.0, ep_r, FREQUENCIES.size)
    assert_array_equal(
        rf.propagation_constant(FREQUENCIES, ep_eff, tand=tand, ep_r=ep_r),
        _ref_propagation_constant(FREQUENCIES, ep_eff, tand=tand, ep_r=ep_r),
    )


@pytest.mark.parametrize("tand", LOSSES)
@pytest.mark.parametrize("ep_r", EP_R)
@pytest.mark.parametrize("geometry", CPW_GEOMETRIES)
def test_real_input_unchanged_coplanar_waveguide(
    geometry: tuple[float, ...], ep_r: float, tand: float
) -> None:
    width, gap, height, thickness = geometry
    s = rf.coplanar_waveguide(
        f=FREQUENCIES,
        length=2500.0,
        width=width,
        gap=gap,
        thickness=thickness,
        substrate_thickness=height,
        ep_r=ep_r,
        tand=tand,
    )
    s11, s21 = _ref_coplanar_waveguide(
        FREQUENCIES, 2500.0, width, gap, thickness, height, ep_r, tand
    )
    assert_array_equal(s["o1", "o1"], s11)
    assert_array_equal(s["o2", "o2"], s11)
    assert_array_equal(s["o1", "o2"], s21)
    assert_array_equal(s["o2", "o1"], s21)


@pytest.mark.parametrize("tand", LOSSES)
@pytest.mark.parametrize("ep_r", EP_R)
@pytest.mark.parametrize("geometry", MICROSTRIP_GEOMETRIES)
def test_real_input_unchanged_microstrip(
    geometry: tuple[float, ...], ep_r: float, tand: float
) -> None:
    width, height, thickness = geometry
    s = rf.microstrip(
        f=FREQUENCIES,
        length=2500.0,
        width=width,
        substrate_thickness=height,
        thickness=thickness,
        ep_r=ep_r,
        tand=tand,
    )
    s11, s21 = _ref_microstrip(
        FREQUENCIES, 2500.0, width, height, thickness, ep_r, tand
    )
    assert_array_equal(s["o1", "o1"], s11)
    assert_array_equal(s["o1", "o2"], s21)


# ---------------------------------------------------------------------------
# Complex input: limits and physics
# ---------------------------------------------------------------------------


def _cpw(ep_r: Num, tand: Num = 0.0, f: Num = FREQUENCIES) -> sax.SDict:
    return rf.coplanar_waveguide(
        f=f,
        length=LENGTH_UM,
        width=10.0,
        gap=6.0,
        thickness=0.2,
        substrate_thickness=500.0,
        ep_r=ep_r,
        tand=tand,
    )


def _microstrip(ep_r: Num, tand: Num = 0.0, f: Num = FREQUENCIES) -> sax.SDict:
    return rf.microstrip(
        f=f,
        length=LENGTH_UM,
        width=100.0,
        substrate_thickness=100.0,
        thickness=0.5,
        ep_r=ep_r,
        tand=tand,
    )


MODELS = [pytest.param(_cpw, id="cpw"), pytest.param(_microstrip, id="microstrip")]


def _cpw_gamma(ep_r: Num, tand: Num = 0.0, f: Num = FREQUENCIES) -> jax.Array:
    w, s, h, t = _um(10.0, 6.0, 500.0, 0.2)
    ep_eff = rf.cpw_epsilon_eff(w, s, h, ep_r)
    ep_eff_t, _ = rf.cpw_thickness_correction(w, s, t, ep_eff)
    return rf.propagation_constant(f, ep_eff_t, tand=tand, ep_r=ep_r)


def _microstrip_gamma(ep_r: Num, tand: Num = 0.0, f: Num = FREQUENCIES) -> jax.Array:
    w, h, t = _um(100.0, 100.0, 0.5)
    ep_eff = rf.microstrip_epsilon_eff(w, h, ep_r)
    _, ep_eff_t, _ = rf.microstrip_thickness_correction(w, h, t, ep_r, ep_eff)
    return rf.propagation_constant(f, ep_eff_t, tand=tand, ep_r=ep_r)


GAMMAS = [
    pytest.param(_cpw_gamma, id="cpw"),
    pytest.param(_microstrip_gamma, id="microstrip"),
]


def _attenuation_np_per_m(s21: Num) -> np.ndarray:
    return -np.log(np.abs(np.asarray(s21))) / (LENGTH_UM * 1e-6)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("ep_r", EP_R)
def test_lossless_limit_matches_real(model: Callable, ep_r: float) -> None:
    real = model(ep_r)
    cplx = model(ep_r + 0j)
    for key in [("o1", "o1"), ("o1", "o2")]:
        assert_allclose(cplx[key], real[key], rtol=1e-12, atol=1e-14)


def test_lossless_limit_helpers() -> None:
    w, s, h = _um(10.0, 6.0, 500.0)
    assert_allclose(
        rf.cpw_epsilon_eff(w, s, h, 11.45 + 0j), rf.cpw_epsilon_eff(w, s, h, 11.45)
    )
    assert_allclose(rf.cpw_z0(w, s, 6.2 + 0j), rf.cpw_z0(w, s, 6.2))
    assert_allclose(
        rf.propagation_constant(5e9, 6.2 + 0j), rf.propagation_constant(5e9, 6.2)
    )


@pytest.mark.parametrize("tand", TANDS)
@pytest.mark.parametrize("gamma", GAMMAS)
def test_low_loss_limit_gamma_agrees_with_tand_model(
    gamma: Callable, tand: float
) -> None:
    """eps_r*(1 - j*tand) matches the real-tand model up to O(tand^2)."""
    er = 11.45
    g_tand = np.asarray(gamma(er, tand=tand))
    g_complex = np.asarray(gamma(er * (1.0 - 1j * tand)))

    assert np.all(g_tand.real > 0)
    assert np.max(np.abs(g_complex.real / g_tand.real - 1.0)) < tand**2
    assert np.max(np.abs(g_complex.imag / g_tand.imag - 1.0)) < tand**2


@pytest.mark.parametrize("tand", TANDS)
@pytest.mark.parametrize("model", MODELS)
def test_low_loss_limit_attenuation_agrees_with_tand_model(
    model: Callable, tand: float
) -> None:
    er = 11.45
    a_tand = _attenuation_np_per_m(model(er, tand=tand)["o1", "o2"])
    a_complex = _attenuation_np_per_m(model(er * (1.0 - 1j * tand))["o1", "o2"])
    assert np.all(a_tand > 0)
    assert np.max(np.abs(a_complex / a_tand - 1.0)) < tand**2


def test_low_loss_deviation_is_second_order() -> None:
    """The deviation from the tand model grows ~100x per decade of tand."""
    er = 11.45
    deviations = []
    for tand in (1e-3, 1e-2):
        g_tand = np.asarray(_cpw_gamma(er, tand=tand))
        g_complex = np.asarray(_cpw_gamma(er * (1 - 1j * tand)))
        deviations.append(np.max(np.abs(np.real(g_complex) / np.real(g_tand) - 1.0)))
    assert 30 < deviations[1] / deviations[0] < 300


@pytest.mark.parametrize("tand", [*TANDS, 0.1])
def test_cpw_ep_eff_imaginary_part_is_linear_in_ep_r_imaginary_part(
    tand: float,
) -> None:
    w, s, h = _um(10.0, 6.0, 500.0)
    ep_r = 11.45 * (1.0 - 1j * tand)
    ep_eff = rf.cpw_epsilon_eff(w, s, h, ep_r)
    ratio = np.imag(ep_eff) / np.imag(ep_r)

    k0 = w / (w + 2 * s)
    k1 = np.sinh(np.pi * w / (4 * h)) / np.sinh(np.pi * (w + 2 * s) / (4 * h))
    q1 = float(rf.ellipk_ratio(k1**2) / rf.ellipk_ratio(k0**2))
    assert_allclose(ratio, q1 / 2, rtol=1e-12)
    # The real part is that of the lossless substrate.
    assert_allclose(np.real(ep_eff), rf.cpw_epsilon_eff(w, s, h, 11.45), rtol=1e-12)


@pytest.mark.parametrize("tand", [*TANDS, 0.1])
@pytest.mark.parametrize("u", [0.5, 9.46])
def test_microstrip_ep_eff_imaginary_part_is_linear_in_ep_r_imaginary_part(
    u: float, tand: float
) -> None:
    h = 100e-6
    w = u * h
    ep_r = 11.45 * (1.0 - 1j * tand)
    ep_eff = rf.microstrip_epsilon_eff(w, h, ep_r)
    ratio = np.imag(ep_eff) / np.imag(ep_r)

    f_u = 1.0 / np.sqrt(1.0 + 12.0 / u) + (0.04 * (1.0 - u) ** 2 if u < 1 else 0.0)
    assert_allclose(ratio, (1.0 + f_u) / 2.0, rtol=1e-12)
    # The real part is that of the lossless substrate.
    assert_allclose(np.real(ep_eff), rf.microstrip_epsilon_eff(w, h, 11.45), rtol=1e-12)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("ep_r", [11.45 - 0.01j, 11.45 - 1.0j, 4.0 - 0.0004j])
def test_lossy_line_is_passive(model: Callable, ep_r: complex) -> None:
    s = model(ep_r, f=np.linspace(1e9, 100e9, 40))
    s21 = np.abs(np.asarray(s["o1", "o2"]))
    assert np.all(s21 < 1.0)
    assert np.all(_attenuation_np_per_m(s["o1", "o2"]) > 0.0)
    # Matched to its own (complex) impedance
    assert_allclose(s["o1", "o1"], 0.0, atol=1e-12)


def test_more_loss_means_more_attenuation() -> None:
    a = [
        _attenuation_np_per_m(_cpw(11.45 * (1 - 1j * t))["o1", "o2"])
        for t in (1e-4, 1e-3, 1e-2)
    ]
    assert np.all(a[0] < a[1])
    assert np.all(a[1] < a[2])


def _cpw_line(ep_eff: complex) -> tuple[jax.Array, jax.Array]:
    return rf.cpw_thickness_correction(10e-6, 6e-6, 0.2e-6, ep_eff)


def _microstrip_line(ep_eff: complex) -> tuple[jax.Array, jax.Array]:
    _, ep_eff_t, z0 = rf.microstrip_thickness_correction(
        100e-6, 100e-6, 0.5e-6, 11.45 - 0.5j, ep_eff
    )
    return ep_eff_t, z0


@pytest.mark.parametrize("z_ref", [50.0, 75.0])
@pytest.mark.parametrize("line", [_cpw_line, _microstrip_line], ids=["cpw", "ms"])
def test_lossy_line_with_complex_z0_is_passive_when_mismatched(
    line: Callable, z_ref: float
) -> None:
    ep_eff_t, z0 = line(6.0 - 0.3j)
    assert np.real(z0) > 0
    gamma = rf.propagation_constant(np.linspace(1e9, 100e9, 30), ep_eff_t)
    s11, s21 = rf.transmission_line_s_params(gamma, z0, 3e-3, z_ref=z_ref)
    power = np.abs(np.asarray(s11)) ** 2 + np.abs(np.asarray(s21)) ** 2
    assert np.all(power <= 1.0 + 1e-12)


def test_propagation_constant_complex_ep_eff() -> None:
    ep_eff = 6.0 - 0.3j
    f = 10e9
    gamma = complex(rf.propagation_constant(f, ep_eff))
    assert_allclose(gamma, 1j * 2 * np.pi * f * np.sqrt(ep_eff) / C_M_S, rtol=1e-12)
    assert gamma.real > 0


# ---------------------------------------------------------------------------
# Frequency-dependent (Debye) permittivity
# ---------------------------------------------------------------------------


def _debye(f: np.ndarray, eps_s: float, eps_inf: float, tau: float) -> np.ndarray:
    """Debye relaxation in the exp(+j*w*t) convention: loss means Im < 0."""
    w = 2 * np.pi * f
    return eps_inf + (eps_s - eps_inf) / (1 + 1j * w * tau)


@pytest.mark.parametrize("model", MODELS)
def test_debye_dispersion_runs_and_is_passive(model: Callable) -> None:
    f = np.linspace(1e9, 100e9, 50)
    eps = _debye(f, eps_s=11.9, eps_inf=9.0, tau=5e-12)
    assert np.all(np.imag(eps) < 0)

    s = model(eps, f=f)
    s21 = np.abs(np.asarray(s["o1", "o2"]))
    assert s21.shape == f.shape
    assert np.all(np.isfinite(s21))
    assert np.all(s21 < 1.0)

    # Each frequency point agrees with a scalar evaluation at that point.
    for i in (0, 17, 49):
        scalar = model(complex(eps[i]), f=f[i])
        assert_allclose(scalar["o1", "o2"], s["o1", "o2"][i], rtol=1e-10)


@pytest.mark.parametrize("model", MODELS)
def test_real_frequency_dependent_array_still_works(model: Callable) -> None:
    f = np.linspace(1e9, 100e9, 8)
    eps = np.linspace(11.9, 11.0, f.size)
    s = model(eps, f=f)
    for i in (0, 5):
        assert_allclose(model(eps[i], f=f[i])["o1", "o2"], s["o1", "o2"][i], rtol=1e-10)
    assert_allclose(np.abs(np.asarray(s["o1", "o2"])), 1.0, atol=1e-12)


# ---------------------------------------------------------------------------
# jit and grad
# ---------------------------------------------------------------------------


def _loss_db(model: Callable, re: Num, im: Num) -> jax.Array:
    s21 = model(re - 1j * im, f=jnp.array([20e9]))["o1", "o2"]
    return -20.0 * jnp.log10(jnp.abs(s21[0]))


@pytest.mark.parametrize("model", MODELS)
def test_jit_matches_eager(model: Callable) -> None:
    ep_r = 11.45 - 0.05j
    eager = model(ep_r)["o1", "o2"]
    jitted = jax.jit(lambda e: model(e)["o1", "o2"])(ep_r)
    assert_allclose(jitted, eager, rtol=1e-12)


@pytest.mark.parametrize("model", MODELS)
def test_grad_wrt_real_and_imaginary_part(model: Callable) -> None:
    re0, im0 = 11.45, 0.05

    def objective(re: Num, im: Num) -> jax.Array:
        return _loss_db(model, re, im)

    grads = jax.jit(jax.grad(objective, argnums=(0, 1)))(re0, im0)
    eager_grads = jax.grad(objective, argnums=(0, 1))(re0, im0)
    for g, e in zip(grads, eager_grads, strict=True):
        assert np.isfinite(g)
        assert_allclose(g, e, rtol=1e-10)

    step = 1e-6
    fd_re = (objective(re0 + step, im0) - objective(re0 - step, im0)) / (2 * step)
    fd_im = (objective(re0, im0 + step) - objective(re0, im0 - step)) / (2 * step)
    assert_allclose(grads[0], fd_re, rtol=1e-5)
    assert_allclose(grads[1], fd_im, rtol=1e-5)
    # More imaginary part -> more loss
    assert grads[1] > 0


def test_grad_through_helpers() -> None:
    w, s, h = _um(10.0, 6.0, 500.0)

    def z0_abs(re: Num, im: Num) -> jax.Array:
        ep_eff = rf.cpw_epsilon_eff(w, s, h, re - 1j * im)
        return jnp.abs(rf.cpw_thickness_correction(w, s, 0.2e-6, ep_eff)[1])

    def alpha(re: Num, im: Num) -> jax.Array:
        ep_eff = rf.microstrip_epsilon_eff(100e-6, 100e-6, re - 1j * im)
        return jnp.real(rf.propagation_constant(10e9, ep_eff))

    step = 1e-6
    for fun in (z0_abs, alpha):
        g_re, g_im = jax.jit(jax.grad(fun, argnums=(0, 1)))(11.45, 0.05)
        assert np.isfinite(g_re)
        assert np.isfinite(g_im)
        fd_im = (fun(11.45, 0.05 + step) - fun(11.45, 0.05 - step)) / (2 * step)
        assert_allclose(g_im, fd_im, rtol=1e-5)
    assert float(jax.grad(alpha, argnums=1)(11.45, 0.05)) > 0
