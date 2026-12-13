# Radio frequency (RF) Models

For more information on these RF models, see Pozar (2012).

## Frequency-independent terminations

A constant termination can be evaluated at a scalar reference frequency.
For example, the `f` argument of `gamma_0_load` controls the output shape;
the reflection coefficient is independent of frequency. To adapt it to a
caller that expects a model without a frequency argument, fix `f` in a
wrapper:

```python
import sax

def constant_load(gamma_0=0.25):
    return sax.models.rf.gamma_0_load(f=1e9, gamma_0=gamma_0)
```

In a circuit with other frequency-dependent models, the KLU and
Filipsson–Gunnar backends broadcast the scalar coefficient over the sweep.
For a standalone array of reflection coefficients, pass your frequency
array directly to `gamma_0_load`.

## Coplanar Waveguides (CPW) and Microstrips

Sax includes JAX-jittable functions for computing the characteristic impedance, effective permittivity, and propagation constant of coplanar waveguides and microstrip lines. All results are obtained analytically so the functions compose freely with JAX transformations (`jit`, `grad`, `vmap`, etc.).

### CPW Theory

The quasi-static CPW analysis follows the conformal-mapping approach described by Simons (ch. 2) and Ghione & Naldi. Conductor thickness corrections use the first-order formulae of Gupta, Garg, Bahl & Bhartia (§7.3, Eqs. 7.98-7.100).

### Microstrip Theory

The microstrip analysis uses the Hammerstad-Jensen closed-form expressions for effective permittivity and characteristic impedance, as presented in Pozar (ch. 3, §3.8).

### General

The ABCD-to-S-parameter conversion is the standard microwave-network relation from Pozar (ch. 4).

The implementation was cross-checked against the Qucs-S model (see Qucs technical documentation, §12 for CPW, §11 for microstrip) and the `scikit-rf` CPW class.

::: sax.models.rf
