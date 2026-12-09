"""HV metric against the equations of Han, Slepčev & Yang (2024), Neumann &
Yang (2026) and Zeng et al. (2025).

* G_2 (Han et al. 2024, eq. 57 and section 4.2): ``v`` and ``z`` equal the
  solution of the linear system of section 4.2 built densely in numpy (with
  the central differences ``w_j`` used here, see the module docstring).
* G_1 (eqs. 54-55): for the logistic flow ``v = c x (1 - x)`` the flow map,
  ``J`` and the optimal ``(f, z)`` are known in closed form; the computed
  ``f`` and ``z`` converge to them at first order.
* Zero velocity: ``f = (1 - t) f0 + t f1`` and ``z = f1 - f0`` (section 4.3).
* L2 limit: for large ``kappa`` the value is ``1/2 ||f0 - f1||^2`` and the
  gradient ``f0 - f1`` (Neumann & Yang 2026, eq. 13 and Prop. 4.8), also
  for the complex metric of Zeng et al. (2025, section II-F).
* Gradient ``-z(x, 0) dx`` against finite differences of the returned value
  sample by sample, with a tolerance (the iteration is not run to a
  stationary path).
* Peak matching of the initial velocity (Han et al. 2024, section 4.3).
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from sweepx.loss import FrequencyHVLoss, HVLoss, hv_distance
from sweepx.loss.hv import _f_to_vz, _peak_map, _v_to_fz


def test_g2_matches_the_linear_system_of_section_4_2():
    n, N = 12, 3
    dx, dt = 1 / (n - 1), 1 / N
    kappa, lam, eps = 0.3, 0.02, 1e-4
    f = np.random.default_rng(0).standard_normal((1, N + 1, n))
    v, z = _f_to_vz(torch.tensor(f), kappa, lam, eps, dx, dt)
    c4, c2 = eps / dx ** 4, lam / dx ** 2
    for j in range(N):
        A = np.zeros((n, n))
        A[0, 0] = A[-1, -1] = 1.0                              # v = 0 at x = 0, 1
        for i in range(1, n - 1):
            A[i, i] = kappa + 2 * c2 + 6 * c4
            for k, a in ((1, -c2 - 4 * c4), (2, c4)):
                for col in (i - k, i + k):
                    if 0 <= col < n:
                        A[i, col] = a
        A[1, 1] -= c4                                          # v_{-1} = -v_1
        A[-2, -2] -= c4                                        # v_{n} = -v_{n-2}
        w = np.zeros(n)
        w[1:-1] = (f[0, j, 2:] - f[0, j, :-2]) / (2 * dx)
        tau = np.zeros(n)
        tau[1:-1] = (f[0, j + 1, 1:-1] - f[0, j, 1:-1]) / dt
        v_ref = np.linalg.solve(A + np.diag(w * w), -tau * w)  # eq. 57
        np.testing.assert_allclose(v[0, j].numpy(), v_ref, rtol=1e-10, atol=1e-13)
        z_ref = (f[0, j + 1] - f[0, j]) / dt + v_ref * w      # z = f_t + v f_x
        np.testing.assert_allclose(z[0, j].numpy(), z_ref, rtol=1e-10, atol=1e-10)


def _logistic_path(n, N, c, f0fun, f1fun):
    """Exact (f, z) of eqs. 54-55 for v = c x (1 - x) on the grid."""
    x = np.linspace(0, 1, n)
    t = np.arange(N + 1) / N
    E = np.exp(c * t)[:, None]
    x0 = x[None] / (E * (1 - x[None]) + x[None])           # Phi^{-1}(x, t)
    phi1 = x0 * np.exp(c) / (1 - x0 + x0 * np.exp(c))      # Phi(x0, 1)
    J = (1 - x0 + x0 * E) ** 2 / E                         # J = 1 / Phi_x
    def intJ(T):
        return ((1 - x0) ** 2 * (1 - np.exp(-c * T)) / c + 2 * x0 * (1 - x0) * T
                + x0 ** 2 * (np.exp(c * T) - 1) / c)
    eta = intJ(t[:, None]) / intJ(1.0)
    z = (f1fun(phi1) - f0fun(x0)) * J / intJ(1.0)
    f = (1 - eta) * f0fun(x0) + eta * f1fun(phi1)
    return x, f, z


def test_g1_follows_eqs_54_55_for_the_logistic_flow():
    c = 0.8
    f0fun = lambda s: np.exp(-((s - 0.4) / 0.1) ** 2)
    f1fun = lambda s: np.sin(3 * s)
    errs = []
    for n, N in ((101, 50), (201, 100), (401, 200)):
        x, f_ref, z_ref = _logistic_path(n, N, c, f0fun, f1fun)
        v = torch.tensor(c * x * (1 - x)).expand(1, N, n).contiguous()
        f, z = _v_to_fz(v, torch.tensor(f0fun(x))[None], torch.tensor(f1fun(x))[None],
                        torch.tensor(x), 1 / (n - 1), 1 / N)
        errs.append(max(float(np.abs(f[0].numpy() - f_ref).max()),
                        float(np.abs(z[0].numpy() - z_ref[:N]).max())))
    assert errs[-1] < 1e-2
    assert errs[0] / errs[1] > 1.7 and errs[1] / errs[2] > 1.7     # first order


def test_zero_velocity_gives_the_linear_interpolation():
    n, N = 41, 8
    x = torch.linspace(0, 1, n, dtype=torch.float64)
    f0 = torch.exp(-((x - 0.3) / 0.1) ** 2)[None]
    f1 = torch.cos(4 * x)[None]
    f, z = _v_to_fz(torch.zeros(1, N, n, dtype=torch.float64), f0, f1, x, 1 / (n - 1), 1 / N)
    t = torch.arange(N + 1, dtype=torch.float64)[:, None] / N
    torch.testing.assert_close(f[0], (1 - t) * f0 + t * f1, rtol=0, atol=1e-14)
    torch.testing.assert_close(z[0], (f1 - f0).expand(N, n), rtol=0, atol=1e-14)


def _bumps(n=81):
    x = torch.linspace(0, 1, n, dtype=torch.float64)
    return torch.exp(-((x - 0.42) / 0.08) ** 2), 0.8 * torch.exp(-((x - 0.55) / 0.08) ** 2)


def test_l2_limit_of_value_and_gradient():
    f0, f1 = _bumps()
    n = f0.numel()
    s = f0[None, :, None, None].clone().requires_grad_(True)
    val = HVLoss(kappa=1e10, lam=1.0, epsilon=1.0, n_path=20, reduction="sum")(s, f1[None, :, None, None])
    (g,) = torch.autograd.grad(val, s)
    ref = 0.5 * ((f0 - f1) ** 2).sum() / (n - 1)
    assert float(val.detach()) == pytest.approx(float(ref), rel=1e-6)
    torch.testing.assert_close(g.flatten(), (f0 - f1) / (n - 1), rtol=1e-5, atol=1e-12)


def test_gradient_against_finite_differences_of_the_value():
    # -z(x, 0) dx is the derivative of the minimum action (Neumann & Yang 2026,
    # eq. 13).  The damped iteration stops before the discrete path is
    # stationary, so it matches finite differences of the returned value only
    # approximately: 4 % here (value 0.43 of L2), 33 % with ten times smaller
    # parameters (value 0.10 of L2).
    n = 41
    x = torch.linspace(0, 1, n, dtype=torch.float64)
    f0 = torch.exp(-((x - 0.42) / 0.1) ** 2)
    f1 = 0.8 * torch.exp(-((x - 0.55) / 0.1) ** 2)
    loss = HVLoss(kappa=1.0, lam=0.1, epsilon=0.05, n_path=20, kmax=0, n_iter=100,
                  reduction="sum")
    o = f1[None, :, None, None]
    s = f0[None, :, None, None].clone().requires_grad_(True)
    (g,) = torch.autograd.grad(loss(s, o), s)
    g = g.flatten().numpy()
    h = 1e-6
    fd = np.array([(float(loss((f0 + h * e)[None, :, None, None], o))
                    - float(loss((f0 - h * e)[None, :, None, None], o))) / (2 * h)
                   for e in torch.eye(n, dtype=torch.float64)])
    assert np.linalg.norm(g - fd) < 0.1 * np.linalg.norm(fd)
    assert g @ fd > 0.99 * np.linalg.norm(g) * np.linalg.norm(fd)


def test_identical_signals_have_zero_distance():
    f0, _ = _bumps()
    A, z0 = hv_distance(f0[None], f0[None], 1e-3, 1e-4, 1e-5, n_path=20)
    assert abs(float(A)) < 1e-30 and float(z0.abs().max()) < 1e-14


def test_transport_is_cheaper_than_l2_for_a_shifted_pulse():
    n = 201
    x = torch.linspace(0, 1, n, dtype=torch.float64)
    f0 = torch.exp(-((x - 0.4) / 0.05) ** 2)[None]
    f1 = torch.exp(-((x - 0.6) / 0.05) ** 2)[None]
    A, _ = hv_distance(f0, f1, 1e-3, 5e-5, 2.5e-5, n_path=50)
    assert float(A) < 0.02 * float(0.5 * ((f0 - f1) ** 2).sum() / (n - 1))


def test_peak_matching_initialisation():
    x = np.linspace(0, 1, 201)
    f0 = np.exp(-((x - 0.3) / 0.03) ** 2) + 0.5 * np.exp(-((x - 0.7) / 0.03) ** 2)
    f1 = np.exp(-((x - 0.4) / 0.03) ** 2) + 0.5 * np.exp(-((x - 0.65) / 0.03) ** 2)
    v1 = _peak_map(f0, f1, 1, x)                      # the most prominent peaks only
    np.testing.assert_allclose(x[60] + v1[60], 0.4, atol=1e-12)
    np.testing.assert_allclose(v1[[0, -1]], 0.0, atol=1e-15)
    v2 = _peak_map(f0, f1, 2, x)
    np.testing.assert_allclose(x[[60, 140]] + v2[[60, 140]], [0.4, 0.65], atol=1e-12)
    np.testing.assert_allclose(_peak_map(f0, f1, 0, x), 0.0)
    np.testing.assert_allclose(_peak_map(f0, f1, 5, x), v2)   # only two peaks each


def test_displacement_initial_path_moves_peaks_along_straight_lines():
    # initial_path="displacement" (code of Han et al. 2024): the point x moves
    # to T(x) along a straight line, so a bump matched from 0.3 to 0.5 sits at
    # 0.4 halfway with velocity 0.2.
    from sweepx.loss.hv import _displacement_path
    n, N = 201, 20
    x = torch.linspace(0, 1, n, dtype=torch.float64)
    f0 = torch.exp(-((x - 0.3) / 0.03) ** 2)[None]
    f1 = torch.exp(-((x - 0.5) / 0.03) ** 2)[None]
    v0 = torch.tensor(_peak_map(f0[0].numpy(), f1[0].numpy(), 1, x.numpy()))[None]
    v, f, z = _displacement_path(v0, f0, f1, x, 1 / (n - 1), N)
    assert abs(float(x[f[0, N // 2].argmax()]) - 0.4) <= 1 / (n - 1)
    assert float(v[0, N // 2, 80]) == pytest.approx(0.2, abs=1e-12)
    torch.testing.assert_close(f[0, 0], f0[0], rtol=0, atol=1e-14)
    torch.testing.assert_close(f[0, N], f1[0], rtol=0, atol=0)


def test_frequency_hv_compares_real_and_imaginary_parts_along_receivers():
    nt, nr = 32, 9
    t = torch.arange(nt, dtype=torch.float64)[:, None]
    r = torch.arange(nr, dtype=torch.float64)[None]
    syn = torch.exp(-((t - 10 - 0.6 * r) / 2.5) ** 2)[None, :, :, None]
    obs = torch.exp(-((t - 11 - 0.5 * r) / 2.5) ** 2)[None, :, :, None]
    kw = dict(kappa=1e-2, lam=1e-3, epsilon=1e-3, freq_band=(1, 4), n_path=20)
    val = FrequencyHVLoss(reduction="none", **kw)(syn, obs)
    assert val.shape == (1, 4, 1)
    Ds = torch.fft.rfft(syn[0, :, :, 0], dim=0)[1:5]
    Do = torch.fft.rfft(obs[0, :, :, 0], dim=0)[1:5]
    opts = dict(kappa=1e-2, lam=1e-3, epsilon=1e-3, n_path=20)
    ref = hv_distance(Ds.real, Do.real, **opts)[0] + hv_distance(Ds.imag, Do.imag, **opts)[0]
    torch.testing.assert_close(val[0, :, 0].detach(), ref, rtol=1e-12, atol=0)


def test_frequency_hv_l2_limit_of_the_gradient():
    nt, nr = 32, 9
    t = torch.arange(nt, dtype=torch.float64)[:, None]
    r = torch.arange(nr, dtype=torch.float64)[None]
    obs = torch.exp(-((t - 11 - 0.5 * r) / 2.5) ** 2)[None, :, :, None]
    syn = torch.exp(-((t - 10 - 0.6 * r) / 2.5) ** 2)[None, :, :, None].requires_grad_(True)
    val = FrequencyHVLoss(kappa=1e10, lam=1.0, epsilon=1.0, freq_band=(1, 4), n_path=20,
                          reduction="sum")(syn, obs)
    (g,) = torch.autograd.grad(val, syn)
    syn2 = syn.detach().clone().requires_grad_(True)
    D = (torch.fft.rfft(syn2, dim=1) - torch.fft.rfft(obs, dim=1))[:, 1:5]
    ref = 0.5 * (D.real ** 2 + D.imag ** 2).sum() / (nr - 1)
    (g_ref,) = torch.autograd.grad(ref, syn2)
    assert float(val.detach()) == pytest.approx(float(ref.detach()), rel=1e-6)
    torch.testing.assert_close(g, g_ref, rtol=1e-5, atol=1e-10)


def test_a_diverging_flow_counts_as_a_rejected_step(monkeypatch):
    # With tiny hyper-parameters G_2 can give a velocity whose forward-Euler
    # flow diverges; that step must be rejected (algorithm 3) and the result
    # stay finite.
    import sweepx.loss.hv as H
    n = 41
    x = torch.linspace(0, 1, n, dtype=torch.float64)
    g = torch.Generator().manual_seed(72)
    f0 = 50 * torch.sin(2 * np.pi * (3 + 4 * torch.rand(1, generator=g)) * x
                        + torch.rand(1, generator=g) * 6)[None]
    f1 = 50 * torch.sin(2 * np.pi * (3 + 4 * torch.rand(1, generator=g)) * x
                        + torch.rand(1, generator=g) * 6)[None]
    seen = []
    orig = H._v_to_fz

    def spy(*args):
        f, z = orig(*args)
        seen.append(bool((~torch.isfinite(z)).any()))
        return f, z

    monkeypatch.setattr(H, "_v_to_fz", spy)
    A, z0 = hv_distance(f0, f1, 1e-10, 1e-10, 1e-7, n_path=5, kmax=2)
    assert any(seen)                       # a flow diverged
    assert torch.isfinite(A).all() and torch.isfinite(z0).all()
    # the pieces of the guard: non-finite points interpolate to non-finite
    # values without an index error, and a rejected step keeps the old state
    vals = torch.arange(5.0, dtype=torch.float64)[None]
    pts = torch.tensor([[0.1, float("nan"), float("inf"), 0.5, 1.0]], dtype=torch.float64)
    out = H._interp_uniform(vals, pts, 0.25)
    assert torch.isfinite(out[0, [0, 3, 4]]).all() and not torch.isfinite(out[0, 1:3]).any()
    cur = torch.ones(2, 3, 4, dtype=torch.float64)
    new = torch.full_like(cur, float("nan"))
    kept = H._step(cur, new, torch.tensor([0.0, 0.0], dtype=torch.float64))
    assert torch.equal(kept, cur)


def test_option_validation():
    for kw in (dict(kappa=0.0), dict(lam=-1.0), dict(epsilon=0.0), dict(n_path=0),
               dict(n_iter=-1), dict(kmax=-1), dict(tol=-1.0)):
        with pytest.raises(ValueError):
            HVLoss(**{"n_path": 20, **kw})
    with pytest.raises(ValueError):
        HVLoss(n_path=20, initial_path="straight")
    with pytest.raises(TypeError):
        HVLoss()                                              # n_path is required
    with pytest.raises(ValueError):
        HVLoss(n_path=20)(torch.zeros(3, 1), torch.zeros(3, 1))   # fewer than 4 samples
