"""Default behaviour of losses checked against the defining equations.

Each test evaluates the equation of the cited paper by hand (numpy / scipy)
and compares with the loss at its default settings.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
import scipy.signal
import torch

from sweepx.loss import (
    DeconvolutionLoss,
    FrequencyPhaseLoss,
    InstantaneousPhaseLoss,
    MultiscaleSSIMLoss,
    SinkhornLoss,
)

DT, NT = 0.004, 128


def _ricker(t0, f=10.0, nt=NT, dt=DT):
    t = np.arange(nt) * dt
    a = (math.pi * f * (t - t0)) ** 2
    return (1 - 2 * a) * np.exp(-a)


def _pair(nt=NT, dt=DT):
    obs = np.stack([_ricker(0.20, nt=nt, dt=dt) + 0.5 * _ricker(0.33, 7.0, nt, dt),
                    _ricker(0.24, nt=nt, dt=dt)], -1)
    syn = np.stack([0.8 * _ricker(0.22, nt=nt, dt=dt) + 0.5 * _ricker(0.36, 7.0, nt, dt),
                    1.3 * _ricker(0.21, nt=nt, dt=dt)], -1)
    return syn, obs


def _t(x):
    return torch.tensor(x)[None, :, :, None]


def _wrap(x):
    return np.arctan2(np.sin(x), np.cos(x))


def test_instantaneous_phase_default_is_bozdag_eq20():
    syn, obs = _pair()
    a_s, a_o = scipy.signal.hilbert(syn, axis=0), scipy.signal.hilbert(obs, axis=0)
    dphi = _wrap(np.angle(a_s) - np.angle(a_o))
    # eq. 20 on every sample
    got = InstantaneousPhaseLoss(water_level=0.0, reduction="sum")(_t(syn), _t(obs))
    assert float(got) == pytest.approx(0.5 * np.sum(dphi ** 2), rel=0.05)
    # eq. 20 with the window w_r that drops the samples without signal
    floor = 1e-3 * np.abs(a_o).max(axis=0, keepdims=True)
    live = (np.abs(a_s) > floor) & (np.abs(a_o) > floor)
    expected = 0.5 * np.sum(dphi[live] ** 2)
    got = InstantaneousPhaseLoss(reduction="sum")(_t(syn), _t(obs))
    assert float(got) == pytest.approx(expected, rel=1e-9)
    weighted = InstantaneousPhaseLoss(envelope_weight=True, reduction="sum")(
        _t(syn), _t(obs))
    assert float(weighted) < 0.9 * expected


def test_phase_losses_ignore_round_off_phase():
    # Adding 1e-9 of noise changes the phase of the silent samples completely
    # and must not change the misfit.
    syn, obs = _pair()
    rng = np.random.default_rng(0)
    noisy = syn + 1e-9 * rng.standard_normal(syn.shape)
    for cls in (InstantaneousPhaseLoss, FrequencyPhaseLoss):
        a = float(cls(reduction="sum")(_t(syn), _t(obs)))
        b = float(cls(reduction="sum")(_t(noisy), _t(obs)))
        assert b == pytest.approx(a, rel=1e-5), cls.__name__


def test_frequency_phase_default_is_bednar_eq17():
    syn, obs = _pair()
    Us, Uo = np.fft.rfft(syn, axis=0), np.fft.rfft(obs, axis=0)
    dtheta = _wrap(np.angle(Us) - np.angle(Uo))
    floor = 1e-3 * np.abs(Uo).max(axis=0, keepdims=True)
    live = (np.abs(Us) > floor) & (np.abs(Uo) > floor)
    expected = 0.5 * np.sum(dtheta[live] ** 2)
    got = FrequencyPhaseLoss(reduction="sum")(_t(syn), _t(obs))
    assert float(got) == pytest.approx(expected, rel=1e-9)


def _luo_sava(syn, obs, eps2, dt, max_lag=None):
    """0.5 * sum_tau (tau d(tau))^2, d = F^-1[conj(Uo) Us / (|Uo|^2 + eps2)]."""
    nt = syn.shape[0]
    n = 2 * nt
    total = 0.0
    for k in range(syn.shape[1]):
        Us, Uo = np.fft.rfft(syn[:, k], n), np.fft.rfft(obs[:, k], n)
        e2 = eps2(Uo) if callable(eps2) else eps2
        d = np.fft.fftshift(np.fft.irfft(np.conj(Uo) * Us / (np.abs(Uo) ** 2 + e2), n))
        tau = (np.arange(n) - n // 2) * dt
        if max_lag is not None:
            d = np.where(np.abs(tau) <= max_lag, d, 0.0)
        total += 0.5 * np.sum((tau * d) ** 2)
    return total


def test_deconvolution_default_is_luo_sava_eq18_19():
    syn, obs = _pair()
    rel = lambda Uo: 1e-4 * np.max(np.abs(Uo) ** 2)
    got = DeconvolutionLoss(dt=DT, reduction="sum")(_t(syn), _t(obs))
    assert float(got) == pytest.approx(_luo_sava(syn, obs, rel, DT), rel=1e-9)
    got = DeconvolutionLoss(dt=DT, epsilon=0.3, stabilizer="absolute",
                            reduction="sum")(_t(syn), _t(obs))
    assert float(got) == pytest.approx(_luo_sava(syn, obs, 0.3, DT), rel=1e-9)
    got = DeconvolutionLoss(dt=DT, max_lag=0.06, reduction="sum")(_t(syn), _t(obs))
    assert float(got) == pytest.approx(_luo_sava(syn, obs, rel, DT, 0.06), rel=1e-9)


def test_deconvolution_scales_with_synthetic_amplitude_squared():
    # d(tau) is linear in the synthetic when the observed data is the divisor.
    syn, obs = _pair()
    loss = DeconvolutionLoss(dt=DT, reduction="sum")
    assert float(loss(_t(2 * syn), _t(obs))) == pytest.approx(
        4 * float(loss(_t(syn), _t(obs))), rel=1e-10)


def test_deconvolution_rejects_unknown_options():
    with pytest.raises(ValueError):
        DeconvolutionLoss(direction="both")
    with pytest.raises(ValueError):
        DeconvolutionLoss(stabilizer="auto")
    with pytest.raises(ValueError):
        DeconvolutionLoss(max_lag=0.0)


def _gauss(t0, sigma, nt, dt):
    t = np.arange(nt) * dt
    return np.exp(-0.5 * ((t - t0) / sigma) ** 2)


@pytest.mark.parametrize("dt", [1.0, 0.004, 0.0005])
def test_sinkhorn_default_epsilon_works_at_any_dt(dt):
    # A translated Gaussian has W2^2 = shift^2; the debiased divergence at the
    # default (dimensionless) epsilon recovers it whatever the sample interval.
    nt = 128
    shift = 12 * dt
    s = _t(_gauss(40 * dt, 5 * dt, nt, dt)[:, None])
    o = _t(_gauss(40 * dt + shift, 5 * dt, nt, dt)[:, None])
    got = SinkhornLoss(dt=dt, positive="square", reduction="sum")(s, o)
    assert float(got) == pytest.approx(shift ** 2, rel=0.02)


def test_sinkhorn_gradient_matches_finite_differences():
    syn, obs = _pair(nt=64)
    s = _t(syn).clone().requires_grad_(True)
    loss = SinkhornLoss(dt=DT, positive="square", tol=1e-11, max_iter=20000)
    (g,) = torch.autograd.grad(loss(s, _t(obs)), s)
    torch.manual_seed(0)
    v = torch.randn_like(s)
    v /= v.norm()
    h = 1e-5
    with torch.no_grad():
        fd = float(loss(s + h * v, _t(obs)) - loss(s - h * v, _t(obs))) / (2 * h)
    assert float((g * v).sum()) == pytest.approx(fd, rel=1e-4)


def test_sinkhorn_warns_when_not_converged():
    syn, obs = _pair(nt=64)
    with pytest.warns(RuntimeWarning, match="not converged"):
        SinkhornLoss(dt=DT, positive="square", max_iter=3)(_t(syn), _t(obs))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        SinkhornLoss(dt=DT, positive="square")(_t(syn), _t(obs))


# --- He, Song & Liu (2026), eqs. 7-11 ---------------------------------------


def _ssim_by_hand(p, o, sigmas=(0.5, 1.0, 2.0), c1=1e-4, c2=9e-4):
    """-MS of eqs. 7-11 on one (nt, nr) gather, three factors written out."""
    c3 = c2 / 2
    r = int(2 * max(sigmas))
    z = np.arange(-r, r + 1)
    ms = np.zeros_like(p)
    for sw in sigmas:
        g = np.exp(-(z ** 2) / (2 * sw ** 2))
        g2 = np.outer(g, g)
        g2 /= g2.sum()

        def G(x):
            return scipy.signal.convolve2d(x, g2, mode="same")

        mu_p, mu_o = G(p), G(o)
        sp = np.sqrt(np.maximum(G(p * p) - mu_p ** 2, 0.0))
        so = np.sqrt(np.maximum(G(o * o) - mu_o ** 2, 0.0))
        spo = G(p * o) - mu_p * mu_o
        lum = (2 * mu_p * mu_o + c1) / (mu_p ** 2 + mu_o ** 2 + c1)  # eq. 9
        con = (2 * sp * so + c2) / (sp ** 2 + so ** 2 + c2)  # eq. 10
        stru = (spo + c3) / (sp * so + c3)  # eq. 11
        ms += lum * con * stru  # eq. 8
    return -ms  # integrand of eq. 7


def _ssim_gather(nr=6):
    obs = np.stack([_ricker(0.20 + 0.012 * i) + 0.5 * _ricker(0.33, 7.0) for i in range(nr)], -1)
    syn = np.stack([0.8 * _ricker(0.23 + 0.010 * i) + 0.6 * _ricker(0.36, 7.0) for i in range(nr)], -1)
    return syn, obs


def test_multiscale_ssim_is_he_eq7_to_11():
    syn, obs = _ssim_gather()
    ref = _ssim_by_hand(syn, obs)
    got = MultiscaleSSIMLoss(normalize=None, reduction="none")(_t(syn), _t(obs))
    # the loss is eq. 7 shifted by the number of scales (zero for equal data)
    np.testing.assert_allclose(got[0, :, :, 0].numpy() - 3.0, ref, rtol=1e-10, atol=1e-12)


def test_multiscale_ssim_default_normalises_each_gather_by_its_peak():
    syn, obs = _ssim_gather()
    ref = _ssim_by_hand(syn / np.abs(syn).max(), obs / np.abs(obs).max())
    got = MultiscaleSSIMLoss(reduction="sum")(_t(7.0 * syn), _t(0.1 * obs))
    np.testing.assert_allclose(float(got), ref.sum() + 3.0 * ref.size, rtol=1e-10)


def test_multiscale_ssim_rejects_bad_options():
    with pytest.raises(ValueError):
        MultiscaleSSIMLoss(sigmas=())
    with pytest.raises(ValueError):
        MultiscaleSSIMLoss(normalize="trace")
    with pytest.raises(ValueError):
        MultiscaleSSIMLoss(c2=0.0)
