# Instantaneous-phase and envelope+phase misfits

`InstantaneousPhaseLoss` is the squared instantaneous-phase misfit of Bozdağ,
Trampert & Tromp (2011).  `EnvelopePhaseLoss` is a weighted sum of an envelope
misfit and that phase misfit.

## Definition

The analytic signal is $a(t) = d(t) + i\,\mathcal H[d](t) = E(t)\,e^{i\phi(t)}$.

| Quantity | Formula | Paper |
|---|---|---|
| Analytic signal | $a(t) = E(t)\,e^{i\phi(t)}$ | Bozdağ et al. 2011, eq. 17 |
| Instantaneous phase | $\phi(t) = \arctan\bigl(\Im a(t)/\Re a(t)\bigr)$ | Bozdağ et al. 2011, eq. 18 (eq. 22 for the synthetic trace) |
| Envelope | $E(t) = \sqrt{\Re a(t)^2 + \Im a(t)^2}$ | Bozdağ et al. 2011, eq. 19 |
| Phase misfit (`InstantaneousPhaseLoss`) | $\chi = \tfrac12\sum_r\int_0^T [\phi_r^\mathrm{obs}(t) - \phi_r(t,m)]^2\,dt$ | Bozdağ et al. 2011, eq. 20 |
| Phase difference | $\Delta\phi = \operatorname{atan2}(\sin(\phi_\mathrm{s}-\phi_\mathrm{o}), \cos(\phi_\mathrm{s}-\phi_\mathrm{o})) \in (-\pi,\pi]$ | Bozdağ et al. 2011, Section 4.2 (difference measured between $\pm\pi$) |
| Window $w_r$ (`water_level`) | $\Delta\phi = 0$ where $E_\mathrm{s}$ or $E_\mathrm{o}$ is not above `water_level` $\cdot \max_t E_\mathrm{o}$ | Bozdağ et al. 2011, eqs. 26-27 and the text after them |
| Envelope weight (`envelope_weight=True`) | $w(t) = E_\mathrm{o}(t)/\max_t E_\mathrm{o}$, misfit $\tfrac12\sum (w\,\Delta\phi)^2$ | not in the paper |
| Combination (`EnvelopePhaseLoss`) | $J = (1-\alpha)\,J_E + \alpha\,J_\phi$ | not from a paper |

In `EnvelopePhaseLoss` the envelope term $J_E$ is
$\tfrac12\sum(E_\mathrm{s}-E_\mathrm{o})^2$ (Wu et al. 2014, eq. 6 with envelope
power 1; `envelope_p=2`), $\sum|E_\mathrm{s}-E_\mathrm{o}|$ (`envelope_p=1`) or
$\tfrac12\sum(\ln E_\mathrm{s}-\ln E_\mathrm{o})^2$ (Bozdağ et al. 2011, eq. 28;
`envelope_log=True`).  See [Envelope misfits](envelope.md).

## Differences from the paper

`InstantaneousPhaseLoss`:

* The integral is a plain sum over samples without $dt$; the default
  `reduction="mean"` divides by the number of samples.
* The phase difference is wrapped to $(-\pi,\pi]$ and is not unwrapped.  It
  is discontinuous where $\Delta\phi = \pm\pi$.
* Bozdağ et al. introduce the window $w_r$ in the adjoint source and set it
  to zero where the signal vanishes.  Here the window acts on the misfit:
  with `water_level=1e-3` (default) $\Delta\phi$ is set to zero at samples
  where the envelope of either trace is not above `water_level` times the
  peak envelope of the observed trace.  These samples still count in the
  mean.  The paper gives no threshold.  `water_level=0` keeps every sample.
* `envelope_weight=True` multiplies $\Delta\phi$ by
  $E_\mathrm{o}(t)/\max_t E_\mathrm{o}$ with
  $E_\mathrm{o}=\sqrt{|a_\mathrm{o}|^2+\epsilon}$ and an absolute `eps`
  (default `1e-6`).  This weight is not part of eq. 20.  The default is no
  weight.
* The phase of a sample whose analytic signal is exactly zero is set to zero
  with zero gradient.
* The Hilbert transform is an FFT over the whole trace and is periodic in
  time.  The traces are not windowed or filtered; Bozdağ et al. do so before
  the measurement.
* `mask` removes samples from the reduction; the phase is computed from the
  unmasked traces.

`EnvelopePhaseLoss`:

* The weighted sum with `alpha` has no counterpart in Bozdağ et al. (2011) or
  Wu et al. (2014).  The envelope term scales with the squared data amplitude
  (except for `envelope_log=True`) and the phase term does not depend on
  amplitude, so the balance set by `alpha` depends on the scaling of the data.
* The phase term has no `water_level` window and uses the envelope weight by
  default (`envelope_weight_phase=True`).
* `eps` (default `1e-12`) is added under the square root of both envelopes and
  is absolute.
* Sums without $dt$, `reduction="mean"`, wrapped phase, whole-trace FFT
  Hilbert transform and `mask` as above.

## Properties

* The phase does not change when `syn` is multiplied by a positive constant.
* Reversing the polarity of `syn` shifts the phase by $\pi$ and changes the
  misfit; the envelope misfit does not see it.
* $|\Delta\phi| \le \pi$, so the value per sample is at most $\tfrac12\pi^2$.

## Figures of the papers

[Instantaneous phase and envelope misfits](../examples/inst_phase_bozdag2011.ipynb) reproduces Figures 1 and 5 of Bozdağ et al. (2011) with `InstantaneousPhaseLoss`. The phase difference of two Gaussians agrees with Figure 1, but the phases increase with time here and decrease in the paper: the sign of Figure 1 is opposite to that of eqs. 15 and 16, which the loss follows, probably because the figure was drawn with the other convention. The misfit does not depend on it. The adjoint source of Figure 5 has the paper's lobes in the paper's order, at somewhat different times and sizes, as the synthetic pair replaces the paper's seismograms.

![Phase difference, envelope ratio and misfit per sample of two Gaussian signals](../examples/figures/inst_phase_bozdag2011_gaussians.png)

[Exponentiated and instantaneous phase](../examples/exponentiated_phase_yuan2020.ipynb) compares this misfit with the exponentiated-phase misfit of Yuan et al. (2020). As the loss wraps the phase difference, its misfit for a shifted wavelet peaks and then decreases, whereas the paper's unwrapped curve keeps growing.

## API

```python
from sweepx.loss import InstantaneousPhaseLoss, EnvelopePhaseLoss
InstantaneousPhaseLoss()(syn, obs)                       # eq. 20 with the window w_r
InstantaneousPhaseLoss(water_level=0.0)(syn, obs)        # eq. 20 on every sample
InstantaneousPhaseLoss(envelope_weight=True)(syn, obs)   # with E_o / max E_o
EnvelopePhaseLoss(alpha=0.5, envelope_log=False)(syn, obs)
```

## Tests

`tests/loss/test_inst_phase.py` checks:

* identical data give zero,
* scaling `syn` by a positive constant leaves the envelope-weighted misfit
  unchanged (round-off tolerance),
* growth with small time shifts,
* polarity sensitivity (the envelope misfit is not polarity sensitive),
* the wrapped phase difference lies in $(-\pi,\pi]$,
* $\alpha=0$ equals `EnvelopeLoss(p=2)`,
* $\alpha=1$ equals
  `InstantaneousPhaseLoss(envelope_weight=True, water_level=0)`,
* the linear combination at intermediate $\alpha$,
* gradients flow,
* the functional aliases equal the modules.

`tests/loss/test_match_papers.py` evaluates Bozdağ et al. (2011), eq. 20 by
hand with `scipy.signal.hilbert`, with and without the window, and checks that
round-off noise on silent samples does not change the misfit.

## References

* Bozdağ, E., Trampert, J. & Tromp, J. (2011). *Misfit functions for full
  waveform inversion based on instantaneous phase and envelope
  measurements.* **Geophys. J. Int.** 185 (2), 845-870.
  doi:[10.1111/j.1365-246X.2011.04970.x](https://doi.org/10.1111/j.1365-246X.2011.04970.x)
* Wu, R.-S., Luo, J. & Wu, B. (2014). *Seismic envelope inversion and
  modulation signal model.* **Geophysics** 79 (3), WA13-WA24.
  doi:[10.1190/geo2013-0294.1](https://doi.org/10.1190/geo2013-0294.1)
* Yuan, Y. O., Bozdağ, E., Ciardelli, C., Gao, F. & Simons, F. J. (2020).
  *The exponentiated phase measurement, and objective-function
  hybridization for adjoint waveform tomography.* **Geophys. J. Int.**
  221 (2), 1145-1164.
  doi:[10.1093/gji/ggaa063](https://doi.org/10.1093/gji/ggaa063)
