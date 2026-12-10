"""Finite-difference check of the autograd gradient of every loss.

The synthetic has the larger peak amplitude on purpose: quantities derived
from the data (normalisation constants, amplitude scales) then depend on the
synthetic, and a gradient that leaves them out fails here.
"""
from __future__ import annotations

import inspect
import math

import pytest
import torch

import sweepx.loss as L

DT, NT, NR = 0.004, 48, 3
LOSSES = sorted(
    n for n in L.__all__ if n.endswith("Loss") and n != "BaseFWILoss"
    # The gradient of the KR norm is the maximiser of the linear programme
    # (Métivier et al. 2016, eq. 32): the derivative of the converged maximum,
    # not of the value after a finite number of iterations.  It is checked
    # against the exact maximum in test_paper_eqs_ot.py.
    and n != "KantorovichRubinsteinLoss"
    # Integer shifts make the dynamic-warping traveltime misfit piecewise
    # constant; its gradient is the adjoint source of Ma & Hale (2013, eq.
    # A-7), checked in test_paper_eqs_dtw.py.
    and n != "DynamicWarpingTraveltimeLoss"
    # The mixed misfit returns the transport cost <P_eps, C> with the
    # gradient of the regularised dual (Li et al. 2022, algorithm 1 and eq.
    # 24), which is not its derivative; checked in test_paper_eqs_uot.py.
    and n != "MixedL1WassersteinLoss"
    # The HV gradient -z(x, 0) dx is the derivative of the minimum action
    # (Neumann & Yang 2026, eq. 13); the damped iteration of Han et al.
    # (2024) stops before the discrete path is stationary, so it agrees with
    # finite differences only to a few per cent; checked sample by sample
    # and in the L2 limit in test_paper_eqs_hv.py.
    and n not in ("HVLoss", "FrequencyHVLoss")
)
# L1 has a kink at zero residual; every other loss is smooth at the test point.
RTOL = {"SinkhornLoss": 1e-4}


def _ricker(t0: float, f: float = 14.0) -> torch.Tensor:
    t = torch.arange(NT, dtype=torch.float64) * DT
    a = (math.pi * f * (t - t0)) ** 2
    return (1 - 2 * a) * torch.exp(-a)


def _gather(shift: float, amp: float) -> torch.Tensor:
    tr = [amp * _ricker(0.07 + 0.008 * i + shift) + 0.4 * _ricker(0.12 + shift, 10.0)
          for i in range(NR)]
    return torch.stack(tr, -1)[None, :, :, None].contiguous()


def _make(name: str):
    sig = inspect.signature(getattr(L, name).__init__).parameters
    kw = {}
    # FrequencyDomainL2Loss takes dt only for its frequency weight (alpha).
    if "dt" in sig and name != "FrequencyDomainL2Loss":
        kw["dt"] = DT
    if "n_fft" in sig:
        kw["n_fft"] = 32
    if name == "DampedL2Loss":
        kw["s"] = 5.0                # no default damping rate
    if name == "DampedDeconvolutionLoss":
        # 48 samples at 4 ms: bins every 5.2 Hz, above the default 3 Hz band.
        kw["f_max"] = 60.0
    if name == "LaplaceLogLoss":
        # The record is short and cuts the wavelets, which flips the sign of
        # some Laplace transforms; the default raises for such pairs.
        kw["opposite_sign"] = "exclude"
    if name == "LocalTraveltimeLoss":
        # weight="energy" detaches W (Hu et al. 2020, eq. 6), so its gradient
        # is not the derivative of the value; W = 1 is.
        kw.update(window=5.0, max_lag=10, hop=2, weight="none")
    if name == "AMFLoss":
        # On these 48-sample traces the stopping rule of Zhu & Fomel's
        # program ends after 19 conjugate-gradient iterations, about as many
        # as the samples that carry signal; such late iterates are dominated
        # by rounding and so are central differences.  Five iterations here;
        # the default is checked on longer traces in test_paper_eqs_mf.py.
        kw.update(n_iter=5, tol=0.0)
    if name == "SourceIndependentCorrelationLoss":
        kw["ref_trace"] = 0          # no default reference trace
    if name == "MaxPoolEnvelopeLoss":
        kw["q"] = 2                  # the default q = 10 needs more than 10 receivers
    if name == "WeightedCorrelationLoss":
        kw["t0"] = 0.05              # no default width
    if name == "SourceIndependentL2Loss":
        kw["ref_trace"] = 0          # no default reference trace
    if name == "PhaseDerivativeLoss":
        kw.update(freqs=(5.0, 12.0), damping=(0.0, 20.0))   # no defaults
    if name == "SlicedWassersteinLoss":
        kw.update(offsets=(0.0, 25.0, 50.0), slopes=(-4e-4, 0.0, 4e-4))   # no defaults
    if "max_iter" in sig:
        kw["tol"] = 1e-12
        kw["max_iter"] = 50000
    return getattr(L, name)(**kw)


@pytest.mark.parametrize("name", LOSSES)
def test_directional_derivative(name):
    _check(name, _make(name))


# Options whose terms the default constructors do not exercise.
OPTIONS = [
    ("OTMFLoss", {"stereo": 0.5}),
    # sigma of 7.5 samples: for a Gaussian of 3 samples the running sum of
    # the target is flat in double precision beyond about 8 sigma, the map of
    # eq. 11 jumps across the flat parts, and central differences of every
    # step size cross such jumps (with or without the stereo term).
    ("OTMFLoss", {"stereo": 0.5, "target": "gaussian", "sigma": 0.03}),
    ("SoftDTWLoss", {"band": 4}),
    ("SoftDTWLoss", {"gamma": 0.1, "divergence": False, "penalty": 9.0}),
    ("SoftDTWLoss", {"gamma": 0.1, "divergence": False, "penalty": 9.0, "band": 6}),
    ("SoftDTWLoss", {"sharp": True}),
    ("SoftDTWLoss", {"gamma": 0.1, "sharp": True, "divergence": False, "band": 6}),
    ("DTWLoss", {"slope": 0}),
    ("DTWLoss", {"slope": 2, "band": 6, "cost": "squared"}),
    ("Wasserstein1Loss", {"positive": "mainini"}),
    ("Wasserstein1Loss", {"positive": "softplus", "beta": 3.0}),
    ("Wasserstein2Loss", {"positive": "split"}),
    ("Wasserstein2Loss", {"positive": "softplus", "beta": -2.0}),
    ("SinkhornLoss", {"positive": "softplus", "beta": 2.0, "tol": 1e-12, "max_iter": 50000}),
    ("FrequencyDomainL2Loss", {"alpha": -2.0}),
    ("FrequencyDomainL2Loss", {"alpha": 1.0, "freq_band": (2, 12)}),
    ("AWILoss", {"normalize": False, "direction": "syn"}),
    ("UnbalancedSinkhornLoss", {"cost": "wfr", "gamma": 0.03, "positive": "square",
                                "epsilon": 0.05, "tol": 1e-12, "max_iter": 50000}),
    ("UnbalancedSinkhornLoss", {"positive": "exp", "c": 1.5, "rho": 0.1,
                                "tol": 1e-12, "max_iter": 50000}),
    ("SourceIndependentCorrelationLoss", {"ref_trace": [2], "offset_one": True}),
    ("MaxPoolEnvelopeLoss", {"q": 2, "patch": (8, 1), "reduction": "sum"}),
    ("MaxPoolEnvelopeLoss", {"q": 4, "kernel": (2, 1), "normalize": False}),
    ("WeightedCorrelationLoss", {"t0": 0.02, "weight": "gaussian"}),
    ("SourceIndependentL2Loss", {"ref_trace": "mean"}),
    ("PhaseDerivativeLoss", {"freqs": 3.0, "damping": 60.0}),
    ("SlicedWassersteinLoss", {"offsets": (0.0, 25.0, 50.0), "slopes": (-1e-3, 3e-4),
                               "c": 8.0, "n_quantiles": 64}),
]


@pytest.mark.parametrize("name,kw", OPTIONS, ids=[f"{n}-{k}" for n, k in OPTIONS])
def test_directional_derivative_of_options(name, kw):
    if "dt" in inspect.signature(getattr(L, name).__init__).parameters:
        kw = {"dt": DT, **kw}
    _check(name, getattr(L, name)(**kw))


def _check(name, loss):
    torch.manual_seed(0)
    obs = _gather(0.0, 1.0)
    syn = _gather(0.006, 1.5) + 0.01 * torch.randn(obs.shape, dtype=torch.float64)
    assert syn.abs().max() > obs.abs().max()
    syn.requires_grad_(True)
    (g,) = torch.autograd.grad(loss(syn, obs), syn)
    v = torch.randn_like(syn)
    v /= v.norm()
    ad = float((g * v).sum())
    errs = []
    with torch.no_grad():
        for h in (1e-4, 1e-5, 1e-6):
            fd = float(loss(syn + h * v, obs) - loss(syn - h * v, obs)) / (2 * h)
            errs.append(abs(fd - ad) / max(abs(fd), abs(ad), 1e-300))
    assert min(errs) < RTOL.get(name, 1e-6), (ad, errs)
