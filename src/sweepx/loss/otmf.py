r"""Optimal transport of the matching filter (OTMF), Sun & Alkhalifah (2019b),
with the stereo regulariser of Sun & Alkhalifah (2019c).

Sun & Alkhalifah (2019b) define a matching filter :math:`w` between the
measured data :math:`d` and the predicted data :math:`p`,

.. math::

    d * w = p \quad\text{(Sun \& Alkhalifah 2019b, eq. 7)}, \qquad
    w = \mathcal F^{-1}\!\left[
        \frac{\mathcal F[p]\,\overline{\mathcal F[d]}}
             {\mathcal F[d]\,\overline{\mathcal F[d]} + \epsilon}\right]
        \quad\text{(eq. 8)},

with :math:`\epsilon` 10 % of the maximum of
:math:`\mathcal F[d]\,\overline{\mathcal F[d]}` (text after eq. 8), turn it
into a probability distribution,

.. math::

    \tilde w = w^2 / \|w\|_2^2 \quad\text{(eq. 10)},

and, with the lag interval :math:`[-T, T]` mapped to :math:`[0, 1]`, measure
its Wasserstein distance to a delta function at zero lag,

.. math::

    J_{\mathrm{OTMF}} = W_2^2(\tilde w, \delta)
        = \frac{\int_0^1 |t - \Delta^{-1}(\tilde W(t))|^2\, w^2(t)\,dt}
               {\|w\|_2^2}
        \quad\text{(eq. 11)},

where :math:`\Delta` and :math:`\tilde W` are the cumulative distributions of
the target and of :math:`\tilde w` (eq. 12).  "Because of the singularity
involved in the Dirac delta function, in practice, we can use a Gaussian
function with a small standard deviation, or we can approximate the
band-limited Dirac delta function by a regularized deconvolution of the
measured data itself",

.. math::

    \delta_{\mathrm{appro}} = \mathcal F^{-1}\!\left[
        \frac{\mathcal F[d]\,\overline{\mathcal F[d]}}
             {\mathcal F[d]\,\overline{\mathcal F[d]} + \epsilon}\right]
        \quad\text{(eq. 13)}.

When :math:`\Delta^{-1}(\tilde W(t))` is the constant 0.5 (exact delta),
eq. 11 becomes

.. math::

    J_{\mathrm{AWI}} = \int_0^1 (t - 0.5)^2\, \tilde w(t)\,dt
        \quad\text{(eq. 20)},

which the paper identifies with the AWI functional (eqs. 19-20).

With the defaults this module evaluates, per trace, eqs. 8, 10, 11 and 13:

.. math::

    w = \mathcal F^{-1}\!\left[\frac{S\,\overline{O}}
            {|O|^2 + \epsilon \max_\omega |O|^2}\right], \quad
    \delta_{\mathrm{appro}} = \mathcal F^{-1}\!\left[\frac{|O|^2}
            {|O|^2 + \epsilon \max_\omega |O|^2}\right], \quad
    \tilde w_i = \frac{w_i^2}{\sum_k w_k^2}, \quad
    \tilde\delta_i = \frac{\delta_{\mathrm{appro},i}^2}
                          {\sum_k \delta_{\mathrm{appro},k}^2},

.. math::

    J = \sum_i \bigl|\tau_i - \Delta^{-1}(\tilde W_i)\bigr|^2\, \tilde w_i,
    \qquad \tilde W_i = \sum_{k \le i} \tilde w_k, \quad
    \Delta_i = \sum_{k \le i} \tilde\delta_k ,

with :math:`S`, :math:`O` the spectra of the synthetic and observed traces
zero-padded to ``2 * nt`` samples, :math:`\epsilon = 0.1`, :math:`\tau_i` the
lag in seconds (``-nt, ..., nt - 1`` samples) and :math:`\Delta^{-1}` the
piecewise-linear inverse of the cumulative target.

Options
-------
* ``target="gaussian"``: the target is a Gaussian of standard deviation
  ``sigma`` seconds centred at zero lag, sampled on the lag axis and scaled
  to unit sum (text before eq. 13).
* ``target="delta"``: exact delta, :math:`\Delta^{-1} = 0`, so that
  :math:`J = \sum_i \tau_i^2 \tilde w_i` (eq. 20).
* ``direction="syn"``: the filter turns the synthetic into the observed
  trace, :math:`\overline{S} O / (|S|^2 + \epsilon \max |S|^2)`; the
  band-limited target is then built from the synthetic spectrum.
  ``OTMFLoss(direction="syn", target="delta", epsilon=1e-4)`` is twice
  ``AWILoss(direction="syn", solver="spectral")``.
* ``order=1``: :math:`\sum_i |\tau_i - \Delta^{-1}(\tilde W_i)|\, \tilde w_i`
  (:math:`W_1` with the same monotone map).
* ``positive``: transform that makes the filter non-negative.
* ``stereo = l > 0``: stereo OTMF (Sun & Alkhalifah 2019c).  Each trace
  :math:`x_i` also pays :math:`l` times the Wasserstein distance between
  its normalised filter and that of the next receiver,

  .. math::

      J_{\mathrm{SOTMF}} = \sum_{x_i} \Bigl[W_2^2\bigl(\tilde w(t, x_i),
          \delta(t)\bigr) + l\,W_2^2\bigl(\tilde w(t, x_i),
          \tilde w(t, x_{i+1})\bigr)\Bigr]
      \quad\text{(2019c, eqs. 6-7)},

  with the second distance evaluated like eq. 11, the neighbour's filter
  in place of the target.  The paper approximates the delta by a Gaussian
  of small standard deviation (2019c, text after eq. 4): ``target="gaussian"``.

Differences from the paper
--------------------------
* Target distribution.  Eq. 13 gives a signed function and the paper does not
  say how it is made a distribution.  Here it receives the transform of the
  filter (eq. 10: squared and divided by its sum).  For identical traces the
  filter equals :math:`\delta_{\mathrm{appro}}`, so :math:`J = 0`, the
  property stated in the paper (text after eq. 20).
* Lag axis.  :math:`\tau` is in seconds and is not mapped to :math:`[0, 1]`;
  the value is :math:`(2\,nt\,\Delta t)^2` times that on the unit interval
  (``order=2``).  The paper does not give the length of the transforms; here
  the traces are zero-padded to ``2 * nt`` samples and the division is
  circular with that period.
* Discretisation of eq. 11.  The integral is the sum over the lag samples,
  the cumulative distributions are running sums and :math:`\Delta^{-1}` is
  obtained by linear interpolation between samples, as in the paper (text
  after eq. 3).  The paper adds a small constant to the target density to
  make :math:`\Delta` strictly increasing; here flat parts of :math:`\Delta`
  are skipped by the search and nothing is added.
* Gradient.  Automatic differentiation of the discrete sum, not eqs. 14-17.
  The index found by the search is piecewise constant; :math:`J` is
  continuous and piecewise smooth in the synthetic.
* Stabiliser.  ``epsilon`` times the peak of the power spectrum of each
  trace that is divided by, default 0.1 as in the paper.  With
  ``direction="syn"`` it depends on the synthetic and is differentiated.
* ``direction="syn"``, ``order=1`` and the ``positive`` choices ``"abs"`` and
  ``"linear"`` are not in the paper.  The paper mentions the envelope and
  exponential encoding as alternatives to the square; the envelope is not
  available.  For ``"linear"`` with ``c=None`` the shift is the largest
  :math:`|w|` of the whole batch plus ``1e-6`` and is differentiated; the
  same shift is applied to the band-limited target.  ``"exp"`` is applied to
  the unscaled filter, so the result depends on the filter amplitude.
  Adaptive traveltime inversion (Sun & Alkhalifah 2019a, eq. 12), the square
  of the mean lag, is not implemented.
* A synthetic trace of zeros gives a zero filter; the sum in eq. 10 is
  clamped at ``1e-12`` and the gradient of that trace is zero.
* ``reduction="mean"`` (default) averages the per-trace values.
* ``mask`` is applied as a mute to both traces before the filter is
  computed; traces that are masked everywhere are left out.
* ``stereo``: neighbours are taken along the receiver axis of each shot
  and component (``x_i`` of the paper, "space (offset) direction"); the last
  receiver of a line has no neighbour term, and a pair that contains a
  trace masked everywhere is left out.  With ``order=1`` both terms are
  :math:`W_1`.  The paper gives no value for :math:`l`.

Equation numbers are those of the published versions of Sun & Alkhalifah
(2019a, 2019b, 2019c).

References
----------
* Sun, B. & Alkhalifah, T. (2019a). *Adaptive traveltime inversion.*
  **Geophysics** 84 (4), U13-U29. doi:10.1190/geo2018-0595.1
* Sun, B. & Alkhalifah, T. (2019b). *The application of an optimal transport
  to a preconditioned data matching function for robust waveform inversion.*
  **Geophysics** 84 (6), R923-R945. doi:10.1190/geo2018-0413.1
* Sun, B. & Alkhalifah, T. (2019c). *Stereo optimal transport of the matching
  filter.* SEG Tech. Progr. Expanded Abstracts, pp. 1285-1289.
  doi:10.1190/segam2019-3199662.1
* Warner, M. & Guasch, L. (2016). *Adaptive waveform inversion: Theory.*
  **Geophysics** 81 (6), R429-R445. doi:10.1190/geo2015-0387.1
"""

from __future__ import annotations

import torch

from ._utils import normalize_density, positive_transform
from .base import BaseFWILoss, to_canonical


def _quantile_map(
    wp: torch.Tensor, tp: torch.Tensor, lag: torch.Tensor, dt: float
) -> torch.Tensor:
    r"""Lag :math:`\Delta^{-1}(\tilde W_i)` that sample ``i`` is transported to.

    ``wp`` and ``tp`` are densities of shape ``(N, n)`` with unit sum on the
    lag axis ``lag``.  The cumulative target is inverted by linear
    interpolation between samples.

    Samples whose cumulative level is above one half are inverted with the
    mass to the right of the sample, :math:`1 - \tilde W_i` and
    :math:`1 - \Delta_j`, instead of the running sums from the left.  For a
    target with thin tails (``target="gaussian"``) the running sum from the
    left reaches one up to round-off well before the end of the lag axis,
    and a sample whose level is one up to round-off would be sent to a lag
    set by the round-off, so that the loss jumps under small perturbations.
    Both forms are the same in exact arithmetic.
    """
    n = wp.shape[-1]
    tiny = torch.finfo(wp.dtype).tiny
    Wc = torch.cumsum(wp, dim=-1)                         # eq. 12
    Dc = torch.cumsum(tp, dim=-1)                         # eq. 12

    # Left form: first sample j with Dc[j] >= Wc[i]; flat parts of Dc are
    # skipped.  Used where Wc[i] <= 1/2, so Wc stays inside the range of Dc.
    j_l = torch.searchsorted(Dc.detach().contiguous(), Wc.detach().contiguous())
    j_l = j_l.clamp_(max=n - 1)
    hi = torch.gather(Dc, -1, j_l)
    lo = torch.gather(Dc, -1, (j_l - 1).clamp(min=0))
    lo = torch.where(j_l > 0, lo, torch.zeros_like(lo))
    frac_l = ((Wc - lo) / (hi - lo).clamp_min(tiny)).clamp(0.0, 1.0)

    # Right form: mass strictly to the right, Ws[i] = sum_{k>i} wp[k] and
    # Ds[j] = sum_{k>j} tp[k], so that Dc[j] >= Wc[i] reads Ds[j] <= Ws[i].
    def _right_mass(p):
        r = torch.flip(torch.cumsum(torch.flip(p, [-1]), dim=-1), [-1])
        return torch.cat([r[..., 1:], torch.zeros_like(r[..., :1])], dim=-1), r[..., :1]

    Ws, _ = _right_mass(wp)
    Ds, Dtot = _right_mass(tp)
    # Ds is non-increasing and ends at zero, so j_r <= n - 1.
    j_r = torch.searchsorted((-Ds).detach().contiguous(), (-Ws).detach().contiguous())
    j_r = j_r.clamp_(max=n - 1)
    hi = torch.gather(Ds, -1, j_r)
    lo = torch.gather(Ds, -1, (j_r - 1).clamp(min=0))
    lo = torch.where(j_r > 0, lo, Dtot.expand_as(lo))
    frac_r = ((lo - Ws) / (lo - hi).clamp_min(tiny)).clamp(0.0, 1.0)

    right = (Ws < Wc).detach()
    j = torch.where(right, j_r, j_l)
    frac = torch.where(right, frac_r, frac_l)
    return lag[j] - (1.0 - frac) * dt


class OTMFLoss(BaseFWILoss):
    r"""OTMF misfit of Sun & Alkhalifah (2019b), eqs. 8, 10, 11 and 13.

    Wasserstein distance between the normalised squared matching filter and a
    band-limited delta at zero lag.  See the module docstring for the
    formulas and the differences from the paper.

    Parameters
    ----------
    dt
        Sampling interval in seconds.
    epsilon
        Stabiliser of the spectral division, relative to the peak of the
        power spectrum of the trace that is divided by.  Default 0.1
        (text after eq. 8).
    positive
        Transform that maps the filter :math:`w` to a non-negative signal:
        ``"square"`` (default; eq. 10), ``"abs"``, ``"linear"`` or ``"exp"``.
    c
        Shift for ``positive="linear"``.  ``None`` uses the largest
        :math:`|w|` of the batch plus ``1e-6``.  Only for
        ``positive="linear"``.
    order
        ``2`` (default): :math:`W_2^2`, eq. 11.  ``1``: :math:`W_1`.
    direction
        ``"obs"`` (default): the filter turns the observed into the synthetic
        trace and the division is by the observed spectrum (eqs. 7-8).
        ``"syn"``: the filter turns the synthetic into the observed trace.
    target
        ``"bandlimited"`` (default): eq. 13.  ``"gaussian"``: Gaussian of
        standard deviation ``sigma``.  ``"delta"``: exact delta (eq. 20).
    sigma
        Standard deviation in seconds of the Gaussian target; required for,
        and only used with, ``target="gaussian"``.
    stereo
        Weight :math:`l` of the stereo term of Sun & Alkhalifah (2019c,
        eq. 7), the distance between the filters of neighbouring receivers.
        Default 0 (OTMF).
    reduction, mask
        See :class:`BaseFWILoss`.  The mask is applied as a mute to both
        data sets; traces that are masked everywhere are left out.
    """

    def __init__(
        self,
        dt: float = 1.0,
        epsilon: float = 0.1,
        positive: str = "square",
        c: "float | None" = None,
        order: int = 2,
        direction: str = "obs",
        target: str = "bandlimited",
        sigma: "float | None" = None,
        stereo: float = 0.0,
        reduction: str = "mean",
        mask: "torch.Tensor | None" = None,
    ) -> None:
        super().__init__(reduction=reduction, mask=mask)
        if dt <= 0:
            raise ValueError(f"dt must be > 0, got {dt}")
        if epsilon < 0:
            raise ValueError(f"epsilon must be >= 0, got {epsilon}")
        if positive not in ("square", "abs", "linear", "exp"):
            raise ValueError(f"unknown positive='{positive}'")
        if c is not None and positive != "linear":
            raise ValueError("c is only used with positive='linear'")
        if order not in (1, 2):
            raise ValueError(f"order must be 1 or 2, got {order}")
        if direction not in ("obs", "syn"):
            raise ValueError(f"direction must be 'obs' or 'syn', got {direction!r}")
        if target not in ("bandlimited", "gaussian", "delta"):
            raise ValueError(
                f"target must be 'bandlimited', 'gaussian' or 'delta', got {target!r}"
            )
        if target == "gaussian":
            if sigma is None:
                raise ValueError("target='gaussian' needs sigma (seconds)")
            if sigma <= 0:
                raise ValueError(f"sigma must be > 0, got {sigma}")
        elif sigma is not None:
            raise ValueError("sigma is only used with target='gaussian'")
        if not stereo >= 0:
            raise ValueError(f"stereo must be >= 0, got {stereo}")
        self.dt = float(dt)
        self.epsilon = float(epsilon)
        self.positive = positive
        self.c = float(c) if c is not None else None
        self.order = int(order)
        self.direction = direction
        self.target = target
        self.sigma = float(sigma) if sigma is not None else None
        self.stereo = float(stereo)

    def forward(self, syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        s, o, _index, _ntr = self._live_traces(syn, obs)
        if s.shape[0] == 0:
            return self._reduce_traces(s.sum(dim=-1), _index, _ntr)
        N, nt = s.shape

        # ---- matching filter ---------------------------------------------
        # direction="obs": d * w = p, divided by the observed spectrum.
        a, b = (o, s) if self.direction == "obs" else (s, o)
        n_pad = 2 * nt
        A = torch.fft.rfft(a, n=n_pad)
        B = torch.fft.rfft(b, n=n_pad)
        Aa = A.abs() ** 2
        eps_floor = self.epsilon * Aa.amax(dim=-1, keepdim=True).clamp_min(1e-30)
        w = torch.fft.irfft(torch.conj(A) * B / (Aa + eps_floor), n=n_pad)  # eq. 8
        w = torch.fft.fftshift(w, dim=-1)                     # zero lag at centre

        # ---- filter as a distribution on the lag axis --------------------
        c_param = self.c
        if self.positive == "linear" and c_param is None:
            # Kept in the graph: the constant depends on the synthetic.
            c_param = w.abs().max() + 1e-6
        wp = positive_transform(w, method=self.positive, c=c_param)
        wp = normalize_density(wp, dim=-1)                    # eq. 10

        lag = (torch.arange(n_pad, device=s.device, dtype=s.dtype) - n_pad // 2) * self.dt

        # ---- transport map to the target ---------------------------------
        if self.target == "delta":
            dist = lag.abs().expand_as(wp)                    # Delta^-1 = 0, eq. 20
        else:
            if self.target == "bandlimited":
                delta = torch.fft.irfft(Aa / (Aa + eps_floor), n=n_pad)   # eq. 13
                delta = torch.fft.fftshift(delta, dim=-1)
                tp = positive_transform(delta, method=self.positive, c=c_param)
            else:
                tp = torch.exp(-0.5 * (lag / self.sigma) ** 2).expand_as(wp)
            tp = normalize_density(tp, dim=-1)
            dist = (lag - _quantile_map(wp, tp, lag, self.dt)).abs()

        if self.order == 2:
            per_trace = (dist * dist * wp).sum(dim=-1)        # eq. 11, lag in s
        else:
            per_trace = (dist * wp).sum(dim=-1)               # not in the paper

        if self.stereo > 0:
            i, j = self._neighbours(syn, _index, _ntr)
            if i.numel() > 0:
                # Sun & Alkhalifah (2019c), eq. 6: W2^2 between the filters of
                # receivers x_i and x_{i+1}, discretised like eq. 11.
                wi, wj = wp.index_select(0, i), wp.index_select(0, j)
                d_ij = (lag - _quantile_map(wi, wj, lag, self.dt)).abs()
                pair = ((d_ij * d_ij if self.order == 2 else d_ij) * wi).sum(dim=-1)
                per_trace = per_trace.index_add(0, i, self.stereo * pair)   # eq. 7

        return self._reduce_traces(per_trace, _index, _ntr)

    @staticmethod
    def _neighbours(syn, index, ntr):
        """Rows (i, j) of the kept traces where j is the next receiver of i."""
        _, _, nr, nc = to_canonical(syn)[0].shape
        k = torch.arange(ntr, device=syn.device)          # flattened (shot, rec, comp)
        has_next = (k // nc) % nr < nr - 1
        if index is None:
            i = k[has_next]
            return i, i + nc
        row = torch.full((ntr,), -1, dtype=torch.long, device=syn.device)
        row[index] = torch.arange(index.numel(), device=syn.device)
        ki = index[has_next[index]]                       # kept traces with a next receiver
        rj = row[ki + nc]
        ok = rj >= 0                                      # next receiver kept as well
        return row[ki][ok], rj[ok]

    def extra_repr(self) -> str:  # pragma: no cover - cosmetic
        return (f"dt={self.dt}, epsilon={self.epsilon}, "
                f"direction={self.direction!r}, target={self.target!r}, "
                f"positive={self.positive!r}, order={self.order}, "
                f"stereo={self.stereo}, reduction={self.reduction!r}")


def otmf_loss(
    syn: torch.Tensor,
    obs: torch.Tensor,
    dt: float = 1.0,
    epsilon: float = 0.1,
    positive: str = "square",
    c: "float | None" = None,
    order: int = 2,
    direction: str = "obs",
    target: str = "bandlimited",
    sigma: "float | None" = None,
    stereo: float = 0.0,
    reduction: str = "mean",
) -> torch.Tensor:
    return OTMFLoss(
        dt=dt, epsilon=epsilon, positive=positive, c=c, order=order,
        direction=direction, target=target, sigma=sigma, stereo=stereo,
        reduction=reduction,
    )(syn, obs)


__all__ = ["OTMFLoss", "otmf_loss"]
