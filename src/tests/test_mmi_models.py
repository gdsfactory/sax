import jax
import jax.numpy as jnp
import numpy as np
import pytest

import sax


@pytest.mark.parametrize("model", [sax.models.mmi1x2, sax.models.mmi2x2])
@pytest.mark.parametrize("wavelengths", [[1.26, 1.31, 1.36], [1.26, 1.27]])
def test_mmi_response_is_independent_of_wavelength_batch(
    model: sax.SDictModel, wavelengths: list[float]
) -> None:
    wl = jnp.asarray(wavelengths)
    batched = model(wl=wl, wl0=1.31)
    pointwise = [model(wl=w, wl0=1.31) for w in wavelengths]
    vmapped = jax.jit(jax.vmap(lambda w: model(wl=w, wl0=1.31)))(wl)

    for ports, values in batched.items():
        np.testing.assert_allclose(
            values, jnp.stack([s[ports] for s in pointwise]), rtol=1e-12
        )
        np.testing.assert_allclose(values, vmapped[ports], rtol=1e-12)


@pytest.mark.parametrize("model", [sax.models.mmi1x2, sax.models.mmi2x2])
def test_mmi_peak_loss_and_off_band_response(model: sax.SDictModel) -> None:
    result = model(wl=jnp.array([1.31, 1.26]), wl0=1.31, loss_dB=0.7)
    expected_peak = 10 ** (-0.7 / 20) / np.sqrt(2)
    for values in result.values():
        np.testing.assert_allclose(jnp.abs(values[0]), expected_peak, rtol=1e-12)
        assert 0 < jnp.abs(values[1]) < expected_peak

    # Far outside the passband the Gaussian may underflow to zero.
    for value in model(wl=0.001, wl0=1.31).values():
        assert value == 0.0


def test_mmi2x2_shift_preserves_cross_peak_and_splitting() -> None:
    wl0, shift = 1.31, 0.015
    wl = jnp.array([wl0, wl0 + shift])
    result = sax.models.mmi2x2(
        wl=wl,
        wl0=wl0,
        fwhm=0.04,
        shift=shift,
        loss_dB=0.6,
        splitting_ratio_thru=0.3,
        splitting_ratio_cross=0.7,
    )
    p = sax.PortNamer(2, 2)
    thru, cross = result[p.o1, p.o3], result[p.o1, p.o4]
    np.testing.assert_allclose(thru[0], np.sqrt(0.3) * 10 ** (-0.6 / 20), rtol=1e-12)
    np.testing.assert_allclose(
        cross[1], 1j * np.sqrt(0.7) * 10 ** (-0.6 / 20), rtol=1e-12
    )
    assert jnp.abs(thru[1]) < jnp.abs(thru[0])
    assert jnp.abs(cross[0]) < jnp.abs(cross[1])
    scalar = sax.models.mmi2x2(wl=wl0, wl0=wl0, shift=shift, fwhm=0.04)
    paired = sax.models.mmi2x2(wl=wl, wl0=wl0, shift=shift, fwhm=0.04)
    for ports, value in scalar.items():
        np.testing.assert_allclose(value, paired[ports][0], rtol=1e-12)


@pytest.mark.parametrize("model", [sax.models.mmi1x2, sax.models.mmi2x2])
def test_mmi_scalar_wavelength_power_gradient(model: sax.SDictModel) -> None:
    wl, wl0, fwhm, loss_dB = 1.29, 1.31, 0.2, 0.3

    def power(w: float) -> jax.Array:
        value = next(iter(model(wl=w, wl0=wl0, fwhm=fwhm, loss_dB=loss_dB).values()))
        return jnp.abs(value) ** 2

    sigma = (1 / (wl0 - fwhm / 2) - 1 / (wl0 + fwhm / 2)) / (2 * np.sqrt(2 * np.log(2)))
    detuning = 1 / wl - 1 / wl0
    expected_power = 0.5 * 10 ** (-loss_dB / 10) * np.exp(-((detuning / sigma) ** 2))
    expected_gradient = expected_power * 2 * detuning / (sigma**2 * wl**2)
    np.testing.assert_allclose(power(wl), expected_power, rtol=1e-12)
    np.testing.assert_allclose(jax.grad(power)(wl), expected_gradient, rtol=1e-12)
