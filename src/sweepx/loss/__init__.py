"""sweepx.loss - a PyTorch library of FWI misfit functions.

The package exposes every loss as a ``torch.nn.Module`` so it can be plugged
into any FWI training loop. The canonical tensor shape is

    (nshots, nt, nreceivers, nchannel)

Time axis is ``-3``. Per-trace operations are computed on that axis after
flattening the leading dimensions to ``(nshots * nreceivers * nchannel, nt)``.

Public API
----------
``BaseFWILoss``  - common base class with reduction / masking / shape handling.

Each loss is also re-exported at the top level once it has been implemented,
e.g. ``from sweepx.loss import L2Loss``.
"""

from __future__ import annotations

from .amf import AMFLoss, amf_loss
from .awi import AWILoss, awi_loss
from .base import BaseFWILoss
from .correlation import (
    GlobalCorrelationLoss,
    TraceNormalizedL2Loss,
    global_correlation_loss,
    trace_normalized_l2_loss,
)
from .damped_deconvolution import DampedDeconvolutionLoss, damped_deconvolution_loss
from .deconvolution import DeconvolutionLoss, deconvolution_loss
from .dtw import DTWLoss, dtw_loss
from .dynamic_warping import (
    DynamicWarpingTraveltimeLoss,
    dynamic_warping_traveltime_loss,
)
from .envelope import EnvelopeLoss, envelope_loss
from .exponentiated_phase import (
    ExponentiatedPhaseLoss,
    exponentiated_phase_loss,
)
from .frequency import (
    DampedL2Loss,
    FrequencyAmplitudeLoss,
    FrequencyDomainL2Loss,
    FrequencyPhaseLoss,
    LaplaceL2Loss,
    LaplaceLogLoss,
    LogarithmicShinMinLoss,
    damped_l2_loss,
    frequency_amplitude_loss,
    frequency_domain_l2_loss,
    frequency_phase_loss,
    laplace_l2_loss,
    laplace_log_loss,
    shin_min_log_loss,
)
from .gsot import GSOTLoss, gsot_loss
from .huber import HuberLoss, PseudoHuberLoss, huber_loss, pseudo_huber_loss
from .hv import FrequencyHVLoss, HVLoss, frequency_hv_loss, hv_distance, hv_loss
from .hybrid_l1l2 import HybridL1L2Loss, hybrid_l1l2_loss
from .inst_phase import (
    EnvelopePhaseLoss,
    InstantaneousPhaseLoss,
    envelope_phase_loss,
    instantaneous_phase_loss,
)
from .jsd import JensenShannonLoss, jensen_shannon_loss
from .kr import KantorovichRubinsteinLoss, kantorovich_rubinstein_loss
from .l1 import L1Loss, l1_loss
from .l2 import L2Loss, l2_loss
from .local_similarity import (
    LocalSimilarityLoss,
    ShapingLocalSimilarityLoss,
    local_similarity_loss,
    shaping_local_similarity_loss,
)
from .local_traveltime import LocalTraveltimeLoss, local_traveltime_loss
from .max_pool_envelope import MaxPoolEnvelopeLoss, max_pool_envelope_loss
from .nim import NIMLoss, nim_loss
from .otmf import OTMFLoss, otmf_loss
from .phase_derivative import PhaseDerivativeLoss, phase_derivative_loss
from .robust import (
    CauchyLoss,
    GemanMcClureLoss,
    TukeyLoss,
    cauchy_loss,
    geman_mcclure_loss,
    tukey_loss,
)
from .sinkhorn import SinkhornLoss, sinkhorn_loss
from .sliced_wasserstein import SlicedWassersteinLoss, sliced_wasserstein_loss
from .ssim import MultiscaleSSIMLoss, multiscale_ssim_loss
from .soft_dtw import SoftDTWLoss, soft_dtw_loss
from .source_independent import (
    SourceIndependentCorrelationLoss,
    SourceIndependentL2Loss,
    source_independent_correlation_loss,
    source_independent_l2_loss,
)
from .student_t import StudentTLoss, student_t_loss
from .tf_phase import (
    TimeFrequencyPhaseLoss,
    time_frequency_phase_loss,
)
from .traveltime import (
    CrossCorrelationTraveltimeLoss,
    cross_correlation_traveltime_loss,
)
from .unbalanced_ot import (
    MixedL1WassersteinLoss,
    UnbalancedSinkhornLoss,
    mixed_l1_wasserstein_loss,
    unbalanced_sinkhorn_loss,
)
from .w1 import Wasserstein1Loss, w1_loss
from .w2 import Wasserstein2Loss, w2_loss
from .weighted_correlation import WeightedCorrelationLoss, weighted_correlation_loss

__all__ = [
    "AMFLoss",
    "AWILoss",
    "BaseFWILoss",
    "CauchyLoss",
    "CrossCorrelationTraveltimeLoss",
    "DampedDeconvolutionLoss",
    "DampedL2Loss",
    "DeconvolutionLoss",
    "DTWLoss",
    "DynamicWarpingTraveltimeLoss",
    "EnvelopeLoss",
    "EnvelopePhaseLoss",
    "ExponentiatedPhaseLoss",
    "FrequencyAmplitudeLoss",
    "FrequencyDomainL2Loss",
    "FrequencyHVLoss",
    "FrequencyPhaseLoss",
    "GemanMcClureLoss",
    "GlobalCorrelationLoss",
    "GSOTLoss",
    "HuberLoss",
    "HVLoss",
    "HybridL1L2Loss",
    "InstantaneousPhaseLoss",
    "JensenShannonLoss",
    "KantorovichRubinsteinLoss",
    "L1Loss",
    "L2Loss",
    "LaplaceL2Loss",
    "LaplaceLogLoss",
    "LocalSimilarityLoss",
    "LocalTraveltimeLoss",
    "LogarithmicShinMinLoss",
    "MaxPoolEnvelopeLoss",
    "MixedL1WassersteinLoss",
    "MultiscaleSSIMLoss",
    "NIMLoss",
    "OTMFLoss",
    "PhaseDerivativeLoss",
    "PseudoHuberLoss",
    "ShapingLocalSimilarityLoss",
    "SinkhornLoss",
    "SlicedWassersteinLoss",
    "SoftDTWLoss",
    "SourceIndependentCorrelationLoss",
    "SourceIndependentL2Loss",
    "StudentTLoss",
    "TimeFrequencyPhaseLoss",
    "TraceNormalizedL2Loss",
    "TukeyLoss",
    "UnbalancedSinkhornLoss",
    "Wasserstein1Loss",
    "Wasserstein2Loss",
    "WeightedCorrelationLoss",
    "amf_loss",
    "awi_loss",
    "cauchy_loss",
    "cross_correlation_traveltime_loss",
    "damped_deconvolution_loss",
    "damped_l2_loss",
    "deconvolution_loss",
    "dtw_loss",
    "dynamic_warping_traveltime_loss",
    "envelope_loss",
    "envelope_phase_loss",
    "exponentiated_phase_loss",
    "frequency_amplitude_loss",
    "frequency_domain_l2_loss",
    "frequency_hv_loss",
    "frequency_phase_loss",
    "geman_mcclure_loss",
    "global_correlation_loss",
    "gsot_loss",
    "huber_loss",
    "hv_distance",
    "hv_loss",
    "hybrid_l1l2_loss",
    "instantaneous_phase_loss",
    "jensen_shannon_loss",
    "kantorovich_rubinstein_loss",
    "l1_loss",
    "l2_loss",
    "laplace_l2_loss",
    "laplace_log_loss",
    "local_similarity_loss",
    "local_traveltime_loss",
    "max_pool_envelope_loss",
    "mixed_l1_wasserstein_loss",
    "multiscale_ssim_loss",
    "nim_loss",
    "otmf_loss",
    "phase_derivative_loss",
    "pseudo_huber_loss",
    "shaping_local_similarity_loss",
    "shin_min_log_loss",
    "sinkhorn_loss",
    "sliced_wasserstein_loss",
    "soft_dtw_loss",
    "source_independent_correlation_loss",
    "source_independent_l2_loss",
    "student_t_loss",
    "time_frequency_phase_loss",
    "trace_normalized_l2_loss",
    "tukey_loss",
    "unbalanced_sinkhorn_loss",
    "w1_loss",
    "w2_loss",
    "weighted_correlation_loss",
]

from sweepx import __version__  # one version for the whole toolkit
