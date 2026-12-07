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
    if "dt" in sig:
        kw["dt"] = DT
    if "n_fft" in sig:
        kw["n_fft"] = 32
    if name == "DampedL2Loss":
        kw["s"] = 5.0                # no default damping rate
    if name == "LaplaceLogLoss":
        # The record is short and cuts the wavelets, which flips the sign of
        # some Laplace transforms; the default raises for such pairs.
        kw["opposite_sign"] = "exclude"
    if name == "LocalTraveltimeLoss":
        # weight="energy" detaches W (Hu et al. 2020, eq. 6), so its gradient
        # is not the derivative of the value; W = 1 is.
        kw.update(window=5.0, max_lag=10, hop=2, weight="none")
    if "tol" in sig:
        kw["tol"] = 1e-12
        kw["max_iter"] = 50000
    return getattr(L, name)(**kw)


@pytest.mark.parametrize("name", LOSSES)
def test_directional_derivative(name):
    torch.manual_seed(0)
    obs = _gather(0.0, 1.0)
    syn = _gather(0.006, 1.5) + 0.01 * torch.randn(obs.shape, dtype=torch.float64)
    assert syn.abs().max() > obs.abs().max()
    syn.requires_grad_(True)
    loss = _make(name)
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
