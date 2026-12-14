# Radio frequency (RF) Models

For more information on these RF models, see Pozar (2012).

## Coplanar Waveguides (CPW) and Microstrips

Sax includes JAX-jittable functions for computing the characteristic impedance, effective permittivity, and propagation constant of coplanar waveguides and microstrip lines. All results are obtained analytically so the functions compose freely with JAX transformations (`jit`, `grad`, `vmap`, etc.).

### CPW Theory

The quasi-static CPW analysis follows the conformal-mapping approach described by Simons (ch. 2) and Ghione & Naldi. Conductor thickness corrections use the first-order formulae of Gupta, Garg, Bahl & Bhartia (§7.3, Eqs. 7.98-7.100).

### Microstrip Theory

The microstrip analysis uses the Hammerstad-Jensen closed-form expressions for effective permittivity and characteristic impedance, as presented in Pozar (ch. 3, §3.8).

### Dielectric loss and complex permittivity

Dielectric loss can be given in two (mutually exclusive) ways:

- a real relative permittivity `ep_r` together with a real loss tangent `tand`, or
- a complex relative permittivity `ep_r = ep' - 1j * ep''` with `tand=0`.

The complex permittivity may also be an array with the shape of `f`, which describes a frequency-dependent (dispersive) substrate, e.g. a Debye model. The sign convention matches the propagation constant `gamma = alpha + j beta`, so a lossy dielectric has a *negative* imaginary part of `ep_r`. The effective permittivity, characteristic impedance (which then becomes complex) and propagation constant follow from the same conformal-mapping or Hammerstad-Jensen expressions evaluated with the complex value. The geometry is always real, and real inputs give exactly the same results as before.

A positive imaginary part (gain), or a complex permittivity combined with a nonzero `tand` (the loss would be counted twice), raises a `ValueError`. These value checks only run on concrete inputs; inside `jax.jit`, `jax.grad` or a compiled circuit the values are unknown and the checks are skipped.

### General

The ABCD-to-S-parameter conversion is the standard microwave-network relation from Pozar (ch. 4).

The implementation was cross-checked against the Qucs-S model (see Qucs technical documentation, §12 for CPW, §11 for microstrip) and the `scikit-rf` CPW class.

::: sax.models.rf
