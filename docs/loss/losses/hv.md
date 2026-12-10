# HV metric

`HVLoss` compares two signed signals by the cheapest path that moves one
into the other along the time axis and changes its amplitude on the way
(Miller & Younes 2001; Han, Slepčev & Yang 2024).  Small hyper-parameters
make moving the signal cheap and the misfit transport-like; large ones
make it the L2 misfit.  The signals need no positivity transform and no
normalisation of mass.  `FrequencyHVLoss` applies the same metric to the
real and imaginary parts of the spectra along the receiver axis (Zeng et
al. 2025).

## Definition

| Quantity | Formula | Paper |
|---|---|---|
| Path | $f_t + f_x v = z$ on $[0,1]\times[0,1]$, $v(0,t) = v(1,t) = 0$, $f(\cdot,0) = f_0$, $f(\cdot,1) = f_1$ | Han et al. 2024, eq. 51; Neumann & Yang 2026, eq. 6 |
| Metric | $d_\mathrm{HV}^2(f_0, f_1) = \min \tfrac12\int_0^1\!\int_0^1 \kappa v^2 + \lambda v_x^2 + \varepsilon v_{xx}^2 + z^2\,dx\,dt$ | Han et al. 2024, eq. 50; Neumann & Yang 2026, eq. 7 |
| Gradient | $\partial d_\mathrm{HV}^2/\partial f_0 = -z(x, 0)$ | Neumann & Yang 2026, eq. 13; Zeng et al. 2025, eq. 22 |
| Complex signals | $d_\mathrm{HVC}^2 = d_\mathrm{HV}^2(\Re f_0, \Re f_1) + d_\mathrm{HV}^2(\Im f_0, \Im f_1)$ | Zeng et al. 2025, section II-F |
| $G_1$: $v \mapsto (f, z)$ | $z(\Phi, t) = (f_1(\Phi(x,1)) - f_0(x))\,J/\!\int_0^1 J\,ds$, $f(\Phi, t) = (1-\eta) f_0 + \eta f_1(\Phi(x,1))$, $J = e^{-\int_0^t v_x(\Phi,s)ds}$ | Han et al. 2024, eqs. 54-55 |
| $G_2$: $f \mapsto (v, z)$ | $\varepsilon v_{xxxx} - \lambda v_{xx} + (\kappa + f_x^2) v = -f_t f_x$, $v = v_{xx} = 0$ at $x = 0, 1$; $z = f_t + v f_x$ | Han et al. 2024, eq. 57 and section 4.2 |
| Hyper-parameters | $\kappa = 0.01H^2/L^2$, $\lambda = 0.02H^2$, $\varepsilon = 0.2H^2W^2$ | Han et al. 2024, eq. 61 |

$x$ is the time axis of the trace mapped to $[0, 1]$ (the receiver axis in
`FrequencyHVLoss`) and $t$ the time of the path.  $H$ is the typical
amplitude difference, $W$ the width of the features and $L$ the largest
shift to be matched, all with $x \in [0, 1]$: the hyper-parameters scale
with the square of the data amplitude.

The minimisation alternates $G_2$ and $G_1$, each step damped by halving
until the action does not increase (Han et al. 2024, algorithms 2 and 3),
from several initial velocities that match the $k = 0, \dots, k_\max$ most
prominent maxima of the two signals; the smallest action is kept
(algorithm 4).  The misfit of a trace is the action of that path and its
gradient $-z(x_i, 0)\,\Delta x$.

## Options

| Argument | Meaning |
|---|---|
| `kappa`, `lam`, `epsilon` | $\kappa$, $\lambda$, $\varepsilon$ (`HVLoss`: $10^{-4}$, $10^{-4}$, $10^{-12}$, Neumann & Yang 2026; `FrequencyHVLoss`: $10^{-10}$, $10^{-10}$, $10^{-7}$, Zeng et al. 2025) |
| `n_path` | steps in the path time $t$ (required; see below) |
| `n_iter` | iterations per initialisation (default 15, Neumann & Yang 2026) |
| `kmax` | largest number of matched peaks (default 6, Neumann & Yang 2026) |
| `match_minima` | also match the minima of the signals |
| `tol` | stop when the action changes by less than `tol` (default $\Delta x\,\Delta t$) |
| `initial_path` | `"displacement"` (default): straight lines from $x$ to $T(x)$ (code of Han et al.); `"flow"`: $G_1(T(x) - x)$ with the velocity constant in time (section 4.3) |
| `freq_band` | `FrequencyHVLoss` only: inclusive range of FFT indices |

`hv_distance(f0, f1, kappa, lam, epsilon, ...)` returns the action and
$z(x, 0)$ for rows of signals.

## Differences from the papers

* **Path time.** `n_path` has no default.  Han et al. (2024) use 290
  steps for 300 samples and their code defaults to about $2n/3$; Zeng et
  al. (2025) say the number of steps is usually small compared with $n$;
  Neumann & Yang (2026) do not give it.  The value depends on it:
  $z = f_t + vf_x$ with a forward difference in $t$ has the error
  $\Delta t\,v^2f_{xx}/2$, smaller than the misfit only for
  $n_\mathrm{path} \gg v^2/(2W^2)$, with $v$ the shift and $W$ the width of
  the features as fractions of the record.  For the 20-Hz Ricker wavelet
  of Neumann & Yang (2026, Fig. 2d) on 1001 samples shifted by a tenth of
  the record, the value with 50 steps is 2.6 times the value with 667.
* **$f_x$.** Section 4.2 of Han et al. (2024) writes forward differences
  for $w_j \approx f_x$; central differences are used, as in their code by
  default.  For a shifted smooth pulse the forward difference leaves a
  residual $z \approx v\,\Delta x\,f_{xx}/2$ that dominates the value.
* **Boundary rows.** Where $v_{xx} = 0$ gives the ghost value
  $v_{-1} = -v_1$, the matrix of section 4.2 has $5\varepsilon/\Delta x^4$
  on the diagonal, used here; their code subtracts $1/\Delta x^4$ instead of
  $\varepsilon/\Delta x^4$ from $6\varepsilon/\Delta x^4$.
* **Grid in $t$.** $v$ and $z$ are kept at $t_0, \dots, t_{n_\mathrm{path}-1}$,
  where the forward differences $\tau_j \approx f_t$ are defined, and the
  action is their Riemann sum.
* **Initial path.** Section 4.3 writes $(f, z) = G_1(v^{(0)})$ with
  $v^{(0)} = T(x) - x$ constant in time (`initial_path="flow"`).  This
  velocity does not carry the peaks to $T$ unless $T(x) - x$ is constant (a
  peak at 0.3 matched to 0.5 ends at 0.474).  Their code builds the
  displacement interpolation along $x + t\,(T(x) - x)$ instead, which is
  the default here (`initial_path="displacement"`, with $f_1(T(x))$
  interpolated linearly where the code takes the grid value below).  Only
  the second reproduces the shift curves of the papers; see below.
* **Non-finite flow.** With small hyper-parameters $G_2$ can give a
  velocity whose forward-Euler flow diverges.  Such a step counts as not
  lowering the action and is rejected (algorithm 3); the code of Han et al.
  only prints a warning there.
* **Peaks.** Maxima and prominences are those of `scipy.signal.find_peaks`
  and `peak_prominences`; with fewer than $k$ maxima in one signal all
  common ones are matched.  `match_minima=True` also matches the minima,
  an option of their code.
* **Defaults.** `HVLoss` uses the Marmousi settings of Neumann & Yang (2026,
  section 5.1).  `FrequencyHVLoss` uses the hyper-parameters of Zeng et al.
  (2025, section II-G) and the same iteration settings, which they do not
  give.
* **Square root.** Eqs. 2-3 of Zeng et al. (2025) put the square root of
  the inner integral inside the time integral; their scheme, eq. 22 and
  the other papers use the action above.
* **Gradient.** $G_1$ and $G_2$ discretise $z$ differently by first-order
  terms, so the damped iteration stops when a half step no longer lowers
  the action, before the discrete path is stationary (the code of Han et
  al. does the same).  $-z(x,0)\,\Delta x$ is then not the derivative of
  the returned value; see below.
* **Spectra.** `FrequencyHVLoss` takes the unnormalised one-sided FFT along
  time, as `FrequencyDomainL2Loss`; `freq_band` holds FFT indices.  Zeng
  et al. (2025) model each frequency directly.
* **Mask.** The mask is applied as a mute.  `HVLoss` skips fully masked
  traces; in `FrequencyHVLoss` they are zero samples of the receiver-axis
  signal.

## Cost and limits

* Each iteration solves $n_\mathrm{path}$ pentadiagonal systems of size
  $n$ and follows the flow over $n_\mathrm{path}$ steps, for every
  initialisation: the cost is about $n\,n_\mathrm{path}\,n_\mathrm{iter}(k_\max+1)$
  per trace, and the flow and the recursions run step by step in Python.
  On 8 CPU threads, 40 signals of 851 samples with $n_\mathrm{path} = 50$
  and the default iterations take about 30 s; 7 signals of 1001 samples
  with $n_\mathrm{path} = 667$ take about 5 minutes.
* The gradient $-z(x,0)\,\Delta x$ differs from finite differences of the
  returned value by 0.4 %, 3 % and 5 % (101 samples) for values 0.99, 0.95
  and 0.43 times the L2 misfit, and by 33 % (41 samples, correlation 0.95)
  for 0.10 times: the error grows as the metric becomes transport-like.
* Rounding changes the value by about $10^{-4}$ relative, because the
  iteration stops on comparisons of nearly equal actions.
* The hyper-parameters scale with the squared amplitude of the data; the
  defaults of the papers assume their amplitudes.

## Figures of the papers

[HV metric: shifted wavelets and constant-velocity spectra](../examples/hv_neumann2026_zeng2025.ipynb)
reproduces the last panels of Figure 2 of Neumann & Yang (2026) and Figure 3
of Zeng et al. (2025), and computes Figure 1 of Zeng et al. (2025) with other
data.

![HV metric of shifted Ricker wavelets for both initial paths](../examples/figures/hv_neumann2026_zeng2025_shift.png)

* **Shifted wavelets.** With 666 path steps for 1001 samples and the
  default `initial_path="displacement"` the curves follow the papers: in
  Figure 2d of Neumann & Yang the metric grows like a parabola and reaches
  the plateau of the L2 misfit near a shift of 0.24, and in Figure 3d of
  Zeng et al. it grows smoothly over the whole range, without the dip of
  the L2 misfit where one wavelet lies on the other.  With `"flow"` the
  curves are the same up to shifts of 0.12 and then jump to values close
  to the L2 misfit.  With 50 path steps the basins of both are much
  narrower.  The other panels, computed outside the page with the same
  settings and the displacement initial path, agree with the papers for
  Figure 2 of Neumann & Yang (the L2 regime of panel b; the wide basin of
  panel c, which starts to rise at smaller shifts than in the paper) and
  for Figure 3c of Zeng et al. up to shifts of 0.26, beyond which the curve
  stays near its maximum instead of growing to a shift of 1/3, with one
  outlier at $-0.28$; with the flow initial path panels 2c and 3c jump in
  the same way as 2d and 3d.  Figure 3b of Zeng et al. ($\kappa = \lambda = \varepsilon = 10$)
  is the L2 misfit in the paper; here the metric is transport-like for
  shifts up to about 0.1 (0.16 of its maximum at a shift of 0.04, where the
  L2 misfit is on its plateau) and L2-like beyond, for both initial paths.
  By eq. 61 of Han et al. (2024), $\kappa = 10$ with amplitude 10 allows
  shifts of about 0.3, so the curve of the paper is not the one expected
  from its parameters.

![Complex HV metric of 1-Hz data against the wave speed](../examples/figures/hv_neumann2026_zeng2025_frequency.png)

* **Constant-velocity spectra.** With the 2-D Green's function in place of
  the finite-difference data of Zeng et al., the L2 misfit has a wide
  smooth basin, while theirs is narrow with shoulders; the data therefore
  differ and the HV curves cannot be compared with theirs.  The HV curves
  have a flatter bottom than the L2 misfit and change little with
  $\varepsilon$.  With all 851 receivers and steps of 5 m/s they are jagged
  away from the minimum (neighbouring values differ by about 0.05 of the
  maximum), because the iteration stops at different points.  The flow
  initial path gives the same curves within 0.05 of the maximum.

![Gradient of the HV metric against finite differences](../examples/figures/hv_neumann2026_zeng2025_gradient.png)

* **Gradient.** $-z(x, 0)\,\Delta x$ agrees with finite differences of
  the value when the metric is close to L2 and has the right shape but
  visibly different amplitudes when it is transport-like.

## API

```python
from sweepx.loss import HVLoss, FrequencyHVLoss, hv_distance
loss = HVLoss(kappa=1e-4, lam=1e-4, epsilon=1e-12, n_path=600)
loss(syn, obs).backward()          # gradient -z(x, 0) dx per trace
FrequencyHVLoss(freq_band=(3, 10), n_path=50)(syn, obs)
A, z0 = hv_distance(f0, f1, kappa=1e-3, lam=5e-5, epsilon=2.5e-5, n_path=200)   # (M,), (M, n)
```

## Tests

`tests/loss/test_paper_eqs_hv.py` checks:

* $G_2$ against the linear system of Han et al. (2024, section 4.2) built
  densely;
* $G_1$ against the closed-form path of eqs. 54-55 for the logistic flow
  $v = c\,x(1-x)$, converging at first order;
* that zero velocity gives the linear interpolation $f = (1-t)f_0 + tf_1$,
  $z = f_1 - f_0$;
* the L2 limit of the value and of the gradient for large $\kappa$, for
  both classes;
* the gradient against finite differences of the returned value, sample
  by sample, with a tolerance;
* the peak-matching initialisation and the displacement initial path
  (a matched bump halfway along its straight line);
* that a step whose flow is not finite is rejected;
* the complex metric along receivers and parameter validation.

## References

* Han, R., Slepčev, D. & Yang, Y. (2024). *HV geometry for signal
  comparison.* **Q. Appl. Math.** 82 (2), 391-430.
  doi:[10.1090/qam/1672](https://doi.org/10.1090/qam/1672)
* Neumann, M. & Yang, Y. (2026). *HV metric for time-domain full-waveform
  inversion.* **Res. Math. Sci.** 13, 73.
  doi:[10.1007/s40687-026-00653-8](https://doi.org/10.1007/s40687-026-00653-8)
* Zeng, Z., Neumann, M. & Yang, Y. (2025). *Robust frequency domain
  full-waveform inversion via HV-geometry.* **IEEE Trans. Comput.
  Imaging** 11, 1271-1282.
  doi:[10.1109/TCI.2025.3608969](https://doi.org/10.1109/TCI.2025.3608969)
* Miller, M. I. & Younes, L. (2001). *Group actions, homeomorphisms, and
  matching: a general framework.* **Int. J. Comput. Vis.** 41, 61-84.
  doi:[10.1023/A:1011161132514](https://doi.org/10.1023/A:1011161132514)
