# Envelope misfits

`EnvelopeLoss` compares the envelopes of the synthetic and observed traces.
The envelope is the modulus of the analytic signal
$a(t) = d(t) + i\,\mathcal H[d](t)$, computed along the time axis.  One class
gives four variants through the arguments `p`, `log` and `squared`.

## Definition

| Quantity | Formula | Paper |
|---|---|---|
| Analytic signal | $a(t) = d(t) + i\,\mathcal H[d](t)$ | Wu et al. 2014, eq. 13 |
| Envelope | $E(t) = \sqrt{d^2(t) + \mathcal H[d]^2(t)}$ | Wu et al. 2014, eq. 14; Bozdağ et al. 2011, eq. 19 |
| Power objective | $\sigma = \tfrac12\sum_{s,r}\int_0^T \lvert E_\mathrm{s}^{\,q} - E_\mathrm{o}^{\,q}\rvert^2\,dt$ | Wu et al. 2014, eq. 6 ($q$ is written $p$ in the paper) |
| `p=2` (default) | $\tfrac12\sum (E_\mathrm{s} - E_\mathrm{o})^2$ | Wu et al. 2014, eq. 6 with $q=1$ |
| `squared=True` | $\tfrac12\sum (E_\mathrm{s}^2 - E_\mathrm{o}^2)^2$ | Wu et al. 2014, eq. 6 with $q=2$ |
| `log=True` | $\chi = \tfrac12\sum_r\int_0^T \bigl[\ln (E_\mathrm{o}/E_\mathrm{s})\bigr]^2 dt$ | Bozdağ et al. 2011, eq. 28 |
| `p=1` | $\sum \lvert E_\mathrm{s} - E_\mathrm{o}\rvert$ | not from the cited papers |

The squared-envelope difference is also attributed to Chi, Dong & Liu (2014).
Not checked against the original paper.

## Differences from the paper

* The argument `p` is the order of the norm of the envelope difference.  It
  is not the envelope power of Wu et al. (2014), eq. 6: `p=2` is their
  power 1, and `squared=True` is their power 2.  Their power 3 is not
  available.
* The integrals are plain sums over samples without $dt$.  The default
  `reduction="mean"` divides by the number of samples; `reduction="sum"`
  gives the sum of eq. 6 or eq. 28 up to $dt$.
* The envelope is $\sqrt{d^2 + \mathcal H[d]^2 + \epsilon}$ with an absolute
  `eps` (default `1e-12`, an amplitude floor of `1e-6`).  The papers have no
  such term.  For data whose amplitude is of the order of `sqrt(eps)` or
  smaller the floor changes the misfit and its gradient.  For `log=True` it
  acts as a water level on the low-amplitude samples at any data amplitude.
  With `eps=0` the logarithm of a zero envelope is infinite.
* The Hilbert transform is an FFT over the whole trace and is periodic in
  time.  No taper or window is applied.  Bozdağ et al. (2011) window and
  filter the traces before the measurement; Wu et al. (2014) use the envelope
  of the whole trace.
* `mask` removes samples from the reduction.  The envelope is computed from
  the unmasked traces.

## Properties

* The envelope does not oscillate with the carrier.  Wu et al. (2014) use it
  to recover the long-wavelength background before waveform inversion when
  the source has no low frequencies.
* $E(t)$ does not change under $d \mapsto -d$, so the envelope misfits do not
  see a polarity reversal.  Use a phase misfit when polarity matters.

## API

```python
from sweepx.loss import EnvelopeLoss
EnvelopeLoss()(syn, obs)                     # Wu 2014, eq. 6, envelope power 1
EnvelopeLoss(squared=True)(syn, obs)         # Wu 2014, eq. 6, envelope power 2
EnvelopeLoss(log=True)(syn, obs)             # Bozdağ 2011, eq. 28
EnvelopeLoss(p=1)(syn, obs)                  # L1 envelope difference
```

## Tests

`tests/loss/test_envelope.py` checks:

* `envelope()` matches `scipy.signal.hilbert` to float64 precision
  (with `eps=0`),
* identical data give zero,
* the `p=2`, `log` and `squared` variants equal the explicit per-sample
  formulas,
* polarity invariance,
* the real and imaginary parts of the analytic signal are orthogonal,
* gradients flow,
* invalid parameter combinations raise.

## References

* Wu, R.-S., Luo, J. & Wu, B. (2014). *Seismic envelope inversion and
  modulation signal model.* **Geophysics** 79 (3), WA13-WA24.
  doi:[10.1190/geo2013-0294.1](https://doi.org/10.1190/geo2013-0294.1)
* Bozdağ, E., Trampert, J. & Tromp, J. (2011). *Misfit functions for full
  waveform inversion based on instantaneous phase and envelope
  measurements.* **Geophys. J. Int.** 185 (2), 845-870.
  doi:[10.1111/j.1365-246X.2011.04970.x](https://doi.org/10.1111/j.1365-246X.2011.04970.x)
* Chi, B., Dong, L. & Liu, Y. (2014). *Full waveform inversion method using
  envelope objective function without low frequency data.*
  **J. Appl. Geophys.** 109, 36-46.
  doi:[10.1016/j.jappgeo.2014.07.010](https://doi.org/10.1016/j.jappgeo.2014.07.010)
