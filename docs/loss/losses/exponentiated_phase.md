# Exponentiated-phase misfit (Yuan et al. 2020)

`ExponentiatedPhaseLoss` divides the analytic signal of each trace by its
envelope and takes the L2 distance between the resulting unit-modulus
signals (Yuan, Bozdağ, Ciardelli, Gao & Simons 2020).

## Definition

| Quantity | Formula | Paper |
|---|---|---|
| Analytic signal | $s_a(t) = s(t) + i\,\mathcal H\{s(t)\} = E_s(t)\,e^{i\phi_s(t)}$ | eq. 7 |
| Envelope | $E_s(t) = \sqrt{s^2(t) + \mathcal H^2\{s(t)\}}$ | eq. 8 |
| Exponentiated phase | $\tilde s(t) = \dfrac{s(t)}{E_s(t)} + i\,\dfrac{\mathcal H\{s(t)\}}{E_s(t)} = e^{i\phi_s(t)}$ | eq. 13 |
| Misfit | $\chi_\mathrm{EP} = \tfrac12\sum_{s,r}\int_0^T \lVert\tilde d(t)-\tilde s(t)\rVert^2 dt = \tfrac12\sum_{s,r}\int_0^T [\Delta R(t)^2 + \Delta I(t)^2]\,dt$ | eq. 14 |
| Real and imaginary differences | $\Delta R = \dfrac{d}{E_d} - \dfrac{s}{E_s}$, $\Delta I = \dfrac{\mathcal H\{d\}}{E_d} - \dfrac{\mathcal H\{s\}}{E_s}$ | eq. 15 |

Equation numbers are those of Yuan et al. (2020).  Gao, Tilmann & Rietbrock
(2023), eqs. 27-30, give the same definition.

## Differences from the paper

* The integral is a plain sum over samples without $dt$; the default
  `reduction="mean"` divides by the number of samples.
* The envelope is $\sqrt{s^2 + \mathcal H^2\{s\} + \epsilon}$ with an absolute
  `eps` (default `1e-8`, an amplitude floor of `1e-4`).  Yuan et al. define
  the misfit without such a term and recommend a water level in the
  denominator of the adjoint source, set to 0.1-5 per cent of the peak
  amplitude (text after eq. 11).  With the absolute `eps` the misfit and its
  gradient decrease when the data amplitude is of the order of `sqrt(eps)` or
  smaller.  `eps=0` gives eq. 14 exactly and is not differentiable where an
  envelope is zero.
* The Hilbert transform is an FFT over the whole trace and is periodic in
  time.  No measurement window is applied.
* `mask` removes samples from the reduction; the exponentiated phase is
  computed from the unmasked traces.

## Relation to the instantaneous-phase misfit

`InstantaneousPhaseLoss` (Bozdağ et al. 2011, eq. 20) subtracts the phases,
which requires wrapping at $\pm\pi$.  The exponentiated phase needs no
wrapping.  Per sample the integrand of eq. 14 is $1-\cos\Delta\phi$: it is
close to $\tfrac12\Delta\phi^2$ for small phase differences and saturates at
2 for $\Delta\phi=\pi$.  Yuan et al. (2020, Section 4.2) note that the misfit
is not convex for large phase differences.

## Properties

* With `eps=0` the loss does not change when either trace is multiplied by a
  positive constant.  With `eps > 0` this holds up to $O(\epsilon/E_s^2)$.
* The value per sample is at most 2.
* Reversing the polarity of `syn` rotates $\tilde s$ by $\pi$ and gives a
  large misfit; the envelope misfit does not see it.

## API

```python
from sweepx.loss import ExponentiatedPhaseLoss
ExponentiatedPhaseLoss(eps=1e-8)(syn, obs)
```

## Tests

`tests/loss/test_exponentiated_phase.py` checks:

* zero for identical signals,
* amplitude invariance with `eps=0`,
* the per-sample upper bound of 2,
* growth with shift,
* polarity sensitivity,
* no jump when the phase difference passes through $\pm\pi$,
* gradients flow,
* parameter validation.

## References

* Yuan, Y. O., Bozdağ, E., Ciardelli, C., Gao, F. & Simons, F. J. (2020).
  *The exponentiated phase measurement, and objective-function
  hybridization for adjoint waveform tomography.* **Geophys. J. Int.**
  221 (2), 1145-1164.
  doi:[10.1093/gji/ggaa063](https://doi.org/10.1093/gji/ggaa063)
* Gao, Y., Tilmann, F. & Rietbrock, A. (2023). *A review of misfit functions
  for adjoint full waveform inversion in seismology.* **Geophys. J. Int.**
  235 (3), 2794-2827.
  doi:[10.1093/gji/ggad372](https://doi.org/10.1093/gji/ggad372)
