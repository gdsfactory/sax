"""SAX Connection Models.

Ready-made models for the interface between two connected components. They are
meant to be passed to `sax.circuit` through its ``connection_models`` argument.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

import sax

__all__ = ["connection_mismatch"]


@jax.jit
def connection_mismatch(
    z1: sax.ComplexArrayLike = 1.0,
    z2: sax.ComplexArrayLike = 1.0,
    *,
    wl: sax.FloatArrayLike = sax.WL_C,
) -> sax.SDict:
    r"""Reflection at the interface between two different reference impedances.

    Length-0 two-port that joins a port referenced to ``z1`` with a port
    referenced to ``z2``. This is what renormalising an ideal thru between two
    port references gives (the photonic analogue uses the effective index, see
    below):

    ```
    in0 (z1) ──── out0 (z2)
    ```

    With power waves (Kurokawa), the definition ``skrf`` uses by default, the
    S-parameters are

    $$
    S_{11} = \frac{z_2 - z_1^*}{z_1 + z_2}, \qquad
    S_{22} = \frac{z_1 - z_2^*}{z_1 + z_2}, \qquad
    S_{21} = S_{12} = \frac{2 \sqrt{\mathrm{Re}\,z_1\,\mathrm{Re}\,z_2}}{z_1 + z_2}.
    $$

    The two-port is lossless (unitary) for any pair of impedances with positive
    real parts. For real impedances it reduces to the textbook
    $\Gamma = (z_2 - z_1) / (z_2 + z_1)$ and
    $S_{21} = 2\sqrt{z_1 z_2} / (z_1 + z_2) = \sqrt{1 - \Gamma^2}$, the same for
    the power, pseudo and traveling wave definitions, and it agrees with
    `skrf.Network.renormalize` of an ideal thru. With power waves two equal
    *complex* references are not an ideal connection: $S_{11} = j\,\mathrm{Im}\,z / z$.
    Both real parts must be positive.

    Effective indices:
        The same formulas describe a mode-index step in photonics when the
        wave impedance is taken proportional to ``1 / neff``: pass
        ``z1 = 1 / neff1`` and ``z2 = 1 / neff2``. This gives the Fresnel-like
        $S_{11} = (n_1 - n_2) / (n_1 + n_2)$.

    As a connection model, use ``functools.partial`` to fix the impedances:

    ```python
    from functools import partial

    connection_models = {
        ("straight", "o2", "taper", "o1"): partial(
            sax.models.connection_mismatch, z1=1 / 2.4, z2=1 / 2.8
        ),
    }
    ```

    Args:
        z1: Reference impedance (or ``1 / neff``) at the first port ``in0``.
            May be an array (frequency/wavelength dependent). Defaults to 1.
        z2: Reference impedance (or ``1 / neff``) at the second port ``out0``.
            May be an array. Defaults to 1.
        wl: Wavelength in micrometers. Only used to give the result the shape
            of the simulation grid; the impedances carry the dispersion.

    Returns:
        S-matrix dictionary of the two-port. Keys are ``(input, output)``: the
        entry ``(in0, out0)`` is the transmission from ``in0`` to ``out0``.
    """
    z1_ = jnp.asarray(z1, dtype=complex)
    z2_ = jnp.asarray(z2, dtype=complex)
    one = jnp.ones_like(jnp.asarray(wl), dtype=complex)
    total = z1_ + z2_
    s21 = 2 * jnp.sqrt(z1_.real * z2_.real) / total
    p = sax.PortNamer(1, 1)
    return {
        (p.in0, p.in0): (z2_ - jnp.conj(z1_)) / total * one,
        (p.out0, p.out0): (z1_ - jnp.conj(z2_)) / total * one,
        (p.in0, p.out0): s21 * one,
        (p.out0, p.in0): s21 * one,
    }
