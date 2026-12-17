r"""Adaptive waveform inversion (AWI) misfit of Warner & Guasch (2016).

For one trace, with :math:`p` the predicted and :math:`d` the observed data,
forward AWI finds the least-squares filter :math:`w` that turns :math:`p`
into :math:`d`,

.. math::

    w = \arg\min_w \tfrac12 \|P w - d\|^2
        \quad\text{(Warner \& Guasch 2016, eq. 2)}, \qquad
    w = (P^T P)^{-1} P^T d \quad\text{(eq. 3)}, \qquad
    f = \frac12\,\frac{\|T w\|^2}{\|w\|^2} \quad\text{(eq. 4)},

and reverse AWI finds the filter :math:`v` that turns :math:`d` into
:math:`p`,

.. math::

    v = (D^T D)^{-1} D^T p \quad\text{(eq. 5)}, \qquad
    f = \frac12\,\frac{\|T v\|^2}{\|v\|^2} \quad\text{(eq. 6)}.

:math:`P` and :math:`D` are the Toeplitz matrices that convolve with
:math:`p` and :math:`d`, and :math:`T` is a diagonal weight that depends on
the lag.  "Any practical implementation would normally also apply some form
of stabilization, for example, by adding a small positive number to the
diagonal of the autocorrelation matrix" (text after eq. 3); Guasch et al.
(2019) write the reverse filter as

.. math::

    w = (D^T D + \mu I)^{-1} D^T p \quad\text{(Guasch et al. 2019, eq. 2)},
    \qquad f = \frac12\,\frac{\|T w\|^2}{\|w\|^2} \quad\text{(eq. 3)},

with :math:`\mu` "a strengthening of the zero-lag of the autocorrelation
matrix by 1 %".

With the defaults this module evaluates, per trace, eqs. 5-6 of Warner &
Guasch (2016) in the stabilised form of Guasch et al. (2019, eqs. 2-3):

.. math::

    (R_{dd} + \mu\, r_{dd}(0)\, I)\, v = c_{dp}, \qquad
    J = \frac12\,\frac{\sum_l \tau_l^2\, v_l^2}{\sum_l v_l^2},
    \qquad \tau_l = l\,\Delta t, \quad l = -L, \dots, L,

where :math:`r_{dd}(k) = \sum_t d_t d_{t+k}` is the autocorrelation of the
observed trace, :math:`(R_{dd})_{ij} = r_{dd}(i - j)` is :math:`D^T D` for
the full (untruncated) convolution, :math:`c_{dp}(l) = \sum_t d_t p_{t+l}` is
:math:`D^T p`, :math:`L = nt - 1` and :math:`\mu = 0.01`.

Options
-------
* ``direction="syn"`` exchanges the roles of the two traces and gives forward
  AWI (eqs. 3-4): :math:`(R_{pp} + \mu\, r_{pp}(0) I)\, w = c_{pd}`.
* ``weight="gaussian"`` uses :math:`G(\tau) = \exp(-\tau^2 / 2\sigma^2)`, the
  weight of the examples of both papers (Warner & Guasch 2016, Appendix C;
  Guasch et al. 2019, text after eq. 3), with :math:`\sigma` 5 % of the
  maximum lag by default.  The papers maximise
  :math:`f_G = \tfrac12 \|G v\|^2 / \|v\|^2`.  The value returned is
  :math:`J = \tfrac12 - f_G`, which is eq. 6 with
  :math:`T^2 = 1 - G^2` (zero at zero lag, increasing with the magnitude of
  the lag) and is to be minimised.
* ``max_lag`` (seconds) shortens the filter to the lags
  :math:`|\tau| \le` ``max_lag``.
* ``solver="spectral"`` replaces the time-domain system by a spectral
  division on traces zero-padded to ``2 * nt`` samples,
  :math:`V = \overline{A} B / (|A|^2 + \epsilon \max_\omega |A|^2)` with
  :math:`A` the spectrum of the trace that is divided by.  This is the
  least-squares filter for a circulant convolution matrix of period
  ``2 * nt``; the filter has ``2 * nt`` coefficients at lags
  ``-nt, ..., nt - 1`` and the stabiliser is ``epsilon`` (default ``1e-4``)
  times the peak of the power spectrum.
  ``AWILoss(direction="syn", solver="spectral")`` is forward AWI with that
  filter.
* ``normalize=False`` drops the denominator and returns
  :math:`\tfrac12 \sum_l T_l^2 v_l^2`, the matched source waveform
  inversion (MSWI) objective

  .. math::

      J_{\mathrm{MSWI},\sigma}[\kappa; d] = \sum_{(x_s, x_r)}
          \|T u_\sigma[\kappa; d](x_r, \cdot; x_s)\|^2
      \quad\text{(Symes 2024, eq. 7)},

  whose filter :math:`u_\sigma = \arg\min_u \|F[\kappa] * u - d\|^2
  + \sigma\|u\|^2` (eq. 6) turns the predicted into the observed trace:
  that is ``direction="syn"``, with :math:`\sigma = \mu\, r_{pp}(0)`.
  Eq. 5 of Symes (2024) is the normalised AWI objective of the default.

Differences from the paper
--------------------------
* Default form.  The theory section of Warner & Guasch (2016) defines forward
  (eqs. 3-4) and reverse (eqs. 5-6) AWI; the examples of that paper
  (Appendix C) and the definition of Guasch et al. (2019, eqs. 2-3) use the
  reverse form, which is the default here.
* Default weight.  :math:`T(\tau) = |\tau|` in seconds, "the simplest usable
  form" (text after eq. 4), minimised.  The examples of both papers use the
  Gaussian weight and maximise; that is ``weight="gaussian"``, returned as
  :math:`\tfrac12 - f_G`.
* Stabiliser.  :math:`\mu` is relative to the zero-lag autocorrelation (the
  energy) of the trace that is divided by, default 0.01 as in Guasch et al.
  (2019).  The examples of Warner & Guasch (2016, Appendix C) use "10 % noise
  stabilization" without a formula; ``mu=0.1`` is the closest setting.  With
  ``direction="syn"`` the stabiliser depends on the synthetic and is
  differentiated.  A trace of zeros gets the diagonal ``1e-30`` so that the
  system stays solvable; its filter is zero.
* Convolution matrix.  The papers do not state the number of rows of
  :math:`P` and :math:`D`.  Here the convolution is not truncated
  (``nt + 2 L`` rows), which makes :math:`D^T D` the Toeplitz matrix of the
  autocorrelation, as the text after eq. 3 describes it.
* Filter length.  ``2 L + 1`` coefficients with :math:`L = nt - 1` samples
  ("a maximum lag equal to the data length", Appendix C).  ``max_lag``
  shortens the filter itself; the papers do not say whether their maximum lag
  limits the filter or only the weight.
* Solution method.  The system is solved by conjugate gradients with a
  circulant preconditioner to a relative residual ``cg_tol`` (``1e-12`` in
  double, ``1e-5`` in single precision), not by a direct Toeplitz solver.
  The gradient is obtained by solving the same system once more with the
  gradient with respect to the filter as right-hand side; second derivatives
  through the solve are not available.
* Eq. 6 is written for one trace.  ``reduction="mean"`` (default) averages
  the per-trace values; ``"sum"`` adds them.
* The denominator :math:`\sum v^2` is clamped at ``1e-30``; a synthetic trace
  of zeros gives a zero filter, the value 0 and a zero gradient.
* Dead traces.  A trace whose energy :math:`\sum_t p_t^2` (or
  :math:`\sum_t d_t^2`) is at most ``dead_tol`` (default ``1e-12``) times the
  largest trace energy of the same data set in the call is set to zero
  before the filter is computed, in both data sets.  The pair then gives the
  value 0 and a zero gradient, like a trace of zeros, and still counts in
  ``reduction="mean"``.  Synthetic traces that are zero up to round-off
  (far offsets with no arrival inside the record, of amplitude
  ``1e-20``-``1e-30`` from the finite-difference solver) otherwise give a
  filter that fits noise: AWI does not depend on the amplitude of either
  trace, so such a pair weighs as much as a live one, and in single
  precision the squared spectrum underflows and the gradient is NaN.
  ``dead_tol=0`` sets only traces that are exactly zero to zero.
* ``mask`` is applied as a mute to both traces before the filter is
  computed; traces that are masked everywhere are left out.
* ``normalize=False`` (MSWI): the factor :math:`\tfrac12` is added, and the
  stabiliser is relative to the energy of the trace that is divided by,
  where Symes (2024, eq. 6) uses an absolute :math:`\sigma`.  The value
  scales with the squared amplitude ratio of the two traces.
* Identical traces.  For :math:`p = d` the filter is
  :math:`(R_{dd} + \mu r_{dd}(0) I)^{-1} r_{dd}`, a band-limited spike of
  finite width, not a single coefficient, so :math:`J > 0`.  The paper
  describes the same property (Warner & Guasch 2016, section "Pathological
  cases": the filter between band-limited traces "consists of a band-limited
  delta function of finite temporal duration").

References
----------
* Warner, M. & Guasch, L. (2016). *Adaptive waveform inversion: Theory.*
  **Geophysics** 81 (6), R429-R445. doi:10.1190/geo2015-0387.1
* Guasch, L., Warner, M. & Ravaut, C. (2019). *Adaptive waveform inversion:
  Practice.* **Geophysics** 84 (3), R447-R461. doi:10.1190/geo2018-0377.1
* Symes, W. W. (2024). *Adaptive waveform inversion for transmitted wave
  data.*  arXiv:2402.17696
"""

from __future__ import annotations

import warnings

import torch

from .base import BaseFWILoss


def _fft_len(n: int) -> int:
    """Smallest power of two that is not smaller than ``n``."""
    return 1 << max(int(n) - 1, 0).bit_length()


def _toeplitz_pcg(
    r: torch.Tensor, c: torch.Tensor, tol: float, max_iter: int
) -> "tuple[torch.Tensor, bool]":
    """Solve ``R x = c`` with ``R[i, j] = r[|i - j|]`` for a batch of traces.

    ``r`` has shape ``(N, K)`` (lags ``0 .. K - 1``; larger lags are zero)
    and ``c`` shape ``(N, n)``.  Preconditioned conjugate gradients; the
    preconditioner is the circulant matrix of period ``n`` built from ``r``.
    Returns the solution and whether every trace reached ``tol``.
    """
    N, K = r.shape
    n = c.shape[-1]
    # R x as a circular convolution of period m >= n + K - 1 (no wrap-around
    # inside the first n samples).
    m = _fft_len(n + K - 1)
    kern = r.new_zeros(N, m)
    kern[:, :K] = r
    if K > 1:
        kern[:, m - K + 1:] = r[:, 1:].flip(-1)
    k_hat = torch.fft.rfft(kern).real

    def matvec(x: torch.Tensor) -> torch.Tensor:
        return torch.fft.irfft(torch.fft.rfft(x, n=m) * k_hat, n=m)[:, :n]

    # Circulant preconditioner: r wrapped onto the period n.  Its eigenvalues
    # are samples of the power spectrum plus the stabiliser.
    idx = torch.arange(K, device=r.device)
    circ = r.new_zeros(N, n)
    circ.index_add_(1, idx % n, r)
    if K > 1:
        circ.index_add_(1, (-idx[1:]) % n, r[:, 1:])
    p_hat = torch.fft.rfft(circ).real
    p_hat = p_hat.clamp_min(1e-12 * p_hat.amax(dim=-1, keepdim=True).clamp_min(1e-300))

    def precond(x: torch.Tensor) -> torch.Tensor:
        return torch.fft.irfft(torch.fft.rfft(x) / p_hat, n=n)

    def safe_div(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        ok = b != 0
        return torch.where(ok, a / torch.where(ok, b, torch.ones_like(b)),
                           torch.zeros_like(a))

    x = precond(c)
    res = c - matvec(x)
    z = precond(res)
    d = z.clone()
    rz = (res * z).sum(-1, keepdim=True)
    target = tol * c.norm(dim=-1, keepdim=True)
    converged = bool((res.norm(dim=-1, keepdim=True) <= target).all())
    it = 0
    while not converged and it < max_iter:
        Ad = matvec(d)
        alpha = safe_div(rz, (d * Ad).sum(-1, keepdim=True))
        x = x + alpha * d
        res = res - alpha * Ad
        z = precond(res)
        rz_new = (res * z).sum(-1, keepdim=True)
        d = z + safe_div(rz_new, rz) * d
        rz = rz_new
        it += 1
        converged = bool((res.norm(dim=-1, keepdim=True) <= target).all())
    return x, converged


class _ToeplitzSolve(torch.autograd.Function):
    """``x = R(r)^-1 c`` with the gradient from one more solve (R is symmetric)."""

    @staticmethod
    def forward(ctx, r, c, tol, max_iter):
        x, ok = _toeplitz_pcg(r, c, tol, max_iter)
        if not ok:
            warnings.warn(
                f"AWILoss: the filter did not reach cg_tol={tol:g} in "
                f"{max_iter} iterations; raise cg_max_iter or mu",
                RuntimeWarning, stacklevel=2,
            )
        ctx.save_for_backward(r, x)
        ctx.tol, ctx.max_iter = tol, max_iter
        return x

    @staticmethod
    def backward(ctx, gx):
        r, x = ctx.saved_tensors
        lam, _ = _toeplitz_pcg(r, gx, ctx.tol, ctx.max_iter)
        # dJ/dr[k] = -sum_{|i-j|=k} lam_i x_j
        K, n = r.shape[-1], x.shape[-1]
        m = _fft_len(n + K)
        cc = torch.fft.irfft(
            torch.conj(torch.fft.rfft(x, n=m)) * torch.fft.rfft(lam, n=m), n=m
        )                                         # cc[k] = sum_i lam_{i+k} x_i
        gr = -(cc[:, :K] + cc[:, (-torch.arange(K, device=r.device)) % m])
        gr[:, 0] = -cc[:, 0]
        return gr, lam, None, None


class AWILoss(BaseFWILoss):
    r"""AWI misfit; reverse form of Warner & Guasch (2016), eqs. 5-6, by default.

    The default is the time-domain least-squares filter that turns the
    observed into the synthetic trace, stabilised as in Guasch et al. (2019,
    eq. 2), with the weight :math:`T = |\tau|`.  See the module docstring for
    the formulas and the differences from the papers.

    Parameters
    ----------
    dt
        Sampling interval in seconds; the lag is ``tau = l * dt``.
    mu
        Stabiliser added to the diagonal of the autocorrelation matrix,
        relative to the zero-lag autocorrelation of the trace that is
        divided by.  Default 0.01 (Guasch et al. 2019).  Only for
        ``solver="lsq"``.
    direction
        ``"obs"`` (default): reverse AWI, the filter turns the observed into
        the synthetic trace (eqs. 5-6).  ``"syn"``: forward AWI, the filter
        turns the synthetic into the observed trace (eqs. 3-4).
    weight
        ``"linear"`` (default): :math:`T = |\tau|`.  ``"gaussian"``:
        :math:`T^2 = 1 - \exp(-\tau^2/\sigma^2)`, which is one half minus the
        Gaussian-weighted functional that the papers maximise.
    sigma
        Standard deviation in seconds of the Gaussian weight.  Default: 5 %
        of the maximum lag.  Only for ``weight="gaussian"``.
    max_lag
        Largest lag of the filter in seconds.  Default: ``(nt - 1) * dt``.
        Only for ``solver="lsq"``.
    solver
        ``"lsq"`` (default): time-domain least squares with the Toeplitz
        autocorrelation matrix.  ``"spectral"``: circular spectral division
        on traces zero-padded to ``2 * nt`` samples.
    epsilon
        Stabiliser of ``solver="spectral"``, relative to the peak of the
        power spectrum of the trace that is divided by.  Default ``1e-4``.
        Only for ``solver="spectral"``.
    cg_tol, cg_max_iter
        Relative residual and iteration limit of the conjugate-gradient
        solve.  Defaults: ``1e-12`` (double) or ``1e-5`` (single precision)
        and 500.  Only for ``solver="lsq"``.
    reduction, mask
        See :class:`BaseFWILoss`.  The mask is applied as a mute to both
        data sets; traces that are masked everywhere are left out.
    normalize
        ``True`` (default): divide by :math:`\|v\|^2` (AWI).  ``False``:
        return :math:`\tfrac12\|Tv\|^2`, the MSWI objective of Symes (2024,
        eq. 7), whose filter is that of ``direction="syn"``.
    dead_tol
        A trace whose energy is at most ``dead_tol`` times the largest trace
        energy of its data set (synthetic or observed, over all traces
        passed in one call) is dead: it and its partner are set to zero, and
        the pair gives the value 0 and a zero gradient.  Default ``1e-12``
        (amplitude ``1e-6`` of the strongest trace); ``0`` keeps every trace
        that is not exactly zero.
    """

    def __init__(
        self,
        dt: float = 1.0,
        mu: "float | None" = None,
        direction: str = "obs",
        weight: str = "linear",
        sigma: "float | None" = None,
        max_lag: "float | None" = None,
        solver: str = "lsq",
        epsilon: "float | None" = None,
        cg_tol: "float | None" = None,
        cg_max_iter: "int | None" = None,
        reduction: str = "mean",
        mask: "torch.Tensor | None" = None,
        normalize: bool = True,
        dead_tol: float = 1e-12,
    ) -> None:
        super().__init__(reduction=reduction, mask=mask)
        if dt <= 0:
            raise ValueError(f"dt must be > 0, got {dt}")
        if not 0 <= dead_tol < 1:
            raise ValueError(f"dead_tol must be in [0, 1), got {dead_tol}")
        self.dead_tol = float(dead_tol)
        self.normalize = bool(normalize)
        if direction not in ("obs", "syn"):
            raise ValueError(f"direction must be 'obs' or 'syn', got {direction!r}")
        if weight not in ("linear", "gaussian"):
            raise ValueError(f"weight must be 'linear' or 'gaussian', got {weight!r}")
        if solver not in ("lsq", "spectral"):
            raise ValueError(f"solver must be 'lsq' or 'spectral', got {solver!r}")
        if sigma is not None:
            if weight != "gaussian":
                raise ValueError("sigma is only used with weight='gaussian'")
            if sigma <= 0:
                raise ValueError(f"sigma must be > 0, got {sigma}")
        if solver == "lsq":
            if epsilon is not None:
                raise ValueError(
                    "epsilon is the stabiliser of solver='spectral'; "
                    "solver='lsq' uses mu"
                )
            mu = 0.01 if mu is None else mu
            if mu < 0:
                raise ValueError(f"mu must be >= 0, got {mu}")
            if max_lag is not None and max_lag < 0:
                raise ValueError(f"max_lag must be >= 0, got {max_lag}")
            if cg_tol is not None and cg_tol <= 0:
                raise ValueError(f"cg_tol must be > 0, got {cg_tol}")
            cg_max_iter = 500 if cg_max_iter is None else cg_max_iter
            if cg_max_iter < 1:
                raise ValueError(f"cg_max_iter must be >= 1, got {cg_max_iter}")
        else:
            for name, value in (("mu", mu), ("max_lag", max_lag),
                                ("cg_tol", cg_tol), ("cg_max_iter", cg_max_iter)):
                if value is not None:
                    raise ValueError(f"{name} is only used with solver='lsq'")
            epsilon = 1e-4 if epsilon is None else epsilon
            if epsilon < 0:
                raise ValueError(f"epsilon must be >= 0, got {epsilon}")
        self.dt = float(dt)
        self.mu = None if mu is None else float(mu)
        self.direction = direction
        self.weight = weight
        self.sigma = None if sigma is None else float(sigma)
        self.max_lag = None if max_lag is None else float(max_lag)
        self.solver = solver
        self.epsilon = None if epsilon is None else float(epsilon)
        self.cg_tol = None if cg_tol is None else float(cg_tol)
        self.cg_max_iter = None if cg_max_iter is None else int(cg_max_iter)

    # ------------------------------------------------------------- filters
    def _lsq_filter(self, a: torch.Tensor, b: torch.Tensor):
        """Filter x with a * x ~ b, x = (A^T A + mu r(0) I)^-1 A^T b; lags -L..L."""
        N, nt = a.shape
        L = nt - 1
        if self.max_lag is not None:
            L = min(L, int(round(self.max_lag / self.dt)))
        m = _fft_len(2 * nt - 1)
        A = torch.fft.rfft(a, n=m)
        B = torch.fft.rfft(b, n=m)
        # Autocorrelation r(k) = sum_t a_t a_{t+k}, k = 0 .. nt-1: first row
        # of A^T A for the untruncated convolution.
        r = torch.fft.irfft(A.abs() ** 2, n=m)[:, :nt]
        # Stabiliser mu * r(0) on the diagonal (Guasch et al. 2019, eq. 2).
        diag = (self.mu * r[:, :1]).clamp_min(1e-30)
        r = torch.cat([r[:, :1] + diag, r[:, 1:]], dim=-1)
        # Cross-correlation c(l) = sum_t a_t b_{t+l}, l = -L .. L: A^T b.
        cc = torch.fft.irfft(torch.conj(A) * B, n=m)
        lag = torch.arange(-L, L + 1, device=a.device)
        c = cc[:, lag % m]
        tol = self.cg_tol
        if tol is None:
            tol = 1e-12 if a.dtype == torch.float64 else 1e-5
        x = _ToeplitzSolve.apply(r, c, tol, self.cg_max_iter)   # eq. 5 / eq. 3
        return x, lag.to(a.dtype) * self.dt, L * self.dt

    def _spectral_filter(self, a: torch.Tensor, b: torch.Tensor):
        """Circular filter of period 2 nt, conj(A) B / (|A|^2 + eps max|A|^2)."""
        N, nt = a.shape
        n_pad = 2 * nt
        A = torch.fft.rfft(a, n=n_pad)
        B = torch.fft.rfft(b, n=n_pad)
        Aa = A.abs() ** 2
        eps_floor = self.epsilon * Aa.amax(dim=-1, keepdim=True).clamp_min(1e-30)
        x = torch.fft.irfft(torch.conj(A) * B / (Aa + eps_floor), n=n_pad)
        x = torch.fft.fftshift(x, dim=-1)                # zero lag in the middle
        lag = (torch.arange(n_pad, device=a.device, dtype=a.dtype) - nt) * self.dt
        return x, lag, nt * self.dt

    def _zero_dead_traces(self, s: torch.Tensor, o: torch.Tensor):
        """Set pairs in which either trace is dead (see ``dead_tol``) to zero."""
        with torch.no_grad():
            es = (s * s).sum(dim=-1)
            eo = (o * o).sum(dim=-1)
            dead = (es <= self.dead_tol * es.max()) | (eo <= self.dead_tol * eo.max())
        if not bool(dead.any()):
            return s, o
        keep = ~dead.unsqueeze(-1)
        return (torch.where(keep, s, torch.zeros_like(s)),
                torch.where(keep, o, torch.zeros_like(o)))

    def forward(self, syn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        s, o, _index, _ntr = self._live_traces(syn, obs)
        if s.shape[0] == 0:
            return self._reduce_traces(s.sum(dim=-1), _index, _ntr)
        s, o = self._zero_dead_traces(s, o)

        # direction="obs": d * v ~ p (eq. 5); "syn": p * w ~ d (eq. 3).
        a, b = (o, s) if self.direction == "obs" else (s, o)
        if self.solver == "lsq":
            x, tau, lag_max = self._lsq_filter(a, b)
        else:
            x, tau, lag_max = self._spectral_filter(a, b)

        if self.weight == "linear":
            T2 = tau * tau                                # T = |tau|
        else:
            sigma = self.sigma if self.sigma is not None else 0.05 * lag_max
            if sigma <= 0:
                raise ValueError("the Gaussian weight needs a maximum lag > 0")
            # T^2 = 1 - G^2: one half minus the functional that the papers
            # maximise with the Gaussian weight G.
            T2 = -torch.expm1(-(tau / sigma) ** 2)

        num = (T2 * x * x).sum(dim=-1)
        if self.normalize:
            den = (x * x).sum(dim=-1).clamp_min(1e-30)
            per_trace = 0.5 * num / den                   # eq. 6 / eq. 4
        else:
            per_trace = 0.5 * num                         # Symes 2024, eq. 7 (MSWI)

        return self._reduce_traces(per_trace, _index, _ntr)

    def extra_repr(self) -> str:  # pragma: no cover - cosmetic
        return (f"dt={self.dt}, direction={self.direction!r}, "
                f"weight={self.weight!r}, solver={self.solver!r}, "
                f"mu={self.mu}, epsilon={self.epsilon}, "
                f"dead_tol={self.dead_tol}, reduction={self.reduction!r}")


def awi_loss(
    syn: torch.Tensor,
    obs: torch.Tensor,
    dt: float = 1.0,
    mu: "float | None" = None,
    direction: str = "obs",
    weight: str = "linear",
    sigma: "float | None" = None,
    max_lag: "float | None" = None,
    solver: str = "lsq",
    epsilon: "float | None" = None,
    reduction: str = "mean",
    normalize: bool = True,
    dead_tol: float = 1e-12,
) -> torch.Tensor:
    return AWILoss(
        dt=dt, mu=mu, direction=direction, weight=weight, sigma=sigma,
        max_lag=max_lag, solver=solver, epsilon=epsilon, reduction=reduction,
        normalize=normalize, dead_tol=dead_tol,
    )(syn, obs)


__all__ = ["AWILoss", "awi_loss"]
