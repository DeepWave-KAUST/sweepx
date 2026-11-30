"""Adam on MPS with sweepx's tiny eps: the second moment must not flush to zero.

float32 squares below ~1.2e-38 are subnormal; the CPU keeps them, Apple's MPS
flushes them. With |g| ~ 1e-20 and eps = 1e-22 (sweepx's default) MPS then took
steps 100-1000x the CPU's and FWI diverged by its second epoch.
"""
import pytest
import torch

from sweepx.tasks._helpers.optimizer import _adam, _grad_scaled_adam_class

GRADS = [torch.tensor([1e-20, 3e-21, 1e-19]) * (1 + k) for k in range(3)]


def _run(opt_factory, dtype, device="cpu"):
    p = torch.zeros(3, dtype=dtype, device=device, requires_grad=True)
    opt = opt_factory([{"params": [p], "lr": 5.0}])
    for g in GRADS:
        p.grad = g.to(device=device, dtype=dtype)
        opt.step()
    return p.detach().cpu().double(), opt


def test_scaled_adam_is_adam_in_exact_arithmetic():
    """float32 with the power-of-two scaling matches float64 Adam (the reference
    no subnormal touches) -- closer than plain float32 Adam on the CPU, whose
    subnormal squares have lost mantissa bits."""
    ref, _ = _run(lambda g: torch.optim.Adam(g, eps=1e-22), torch.float64)
    scaled, opt = _run(lambda g: _grad_scaled_adam_class()(g, eps=1e-22), torch.float32)
    torch.testing.assert_close(scaled, ref, rtol=1e-6, atol=0)
    assert opt.param_groups[0]["eps"] == 1e-22                  # restored after each step
    assert "grad_scale" in opt.state_dict()["param_groups"][0]  # travels with checkpoints


def test_gradients_are_restored():
    p = torch.zeros(2, requires_grad=True)
    opt = _grad_scaled_adam_class()([{"params": [p], "lr": 1.0}], eps=1e-22)
    p.grad = torch.tensor([1e-20, 2e-20])
    opt.step()
    torch.testing.assert_close(p.grad, torch.tensor([1e-20, 2e-20]), rtol=1e-7, atol=0)


def test_plain_adam_off_mps_or_with_a_normal_eps():
    p = torch.zeros(2, requires_grad=True)
    assert type(_adam([{"params": [p], "lr": 1.0}], eps=1e-22, betas=(0.9, 0.999))) is torch.optim.Adam
    if torch.backends.mps.is_available():
        q = torch.zeros(2, device="mps", requires_grad=True)
        assert type(_adam([{"params": [q], "lr": 1.0}], eps=1e-8, betas=(0.9, 0.999))) is torch.optim.Adam


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs Apple MPS")
def test_mps_adam_matches_the_float64_reference():
    ref, _ = _run(lambda g: torch.optim.Adam(g, eps=1e-22), torch.float64)
    got, opt = _run(lambda g: _adam(g, eps=1e-22, betas=(0.9, 0.999)), torch.float32, "mps")
    assert type(opt).__name__ == "_GradScaledAdam"
    torch.testing.assert_close(got, ref, rtol=1e-6, atol=0)
