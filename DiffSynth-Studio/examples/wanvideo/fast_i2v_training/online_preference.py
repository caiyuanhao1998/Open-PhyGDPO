"""Unscored diffusion DPO on real targets and current-policy rollouts."""
from contextlib import contextmanager

import torch

from training_utils import preference_coefficient


def frozen_adapter(parameters):
    """Keep the starting SFT adapter on CPU for the lifetime of the optimizer."""
    return {name: p.to_local().detach().cpu().clone() for name, p in parameters.items()}


@contextmanager
def reference_adapter(parameters, reference):
    with torch.no_grad():
        policy = frozen_adapter(parameters)
        try:
            for name, param in parameters.items():
                param.to_local().copy_(reference[name])
            yield
        finally:
            for name, param in parameters.items():
                param.to_local().copy_(policy[name])


def backward_preference(
    parameters, reference, winner_error, rejected_errors, *, beta, weight
):
    """Average pairwise terms across the generated group, with one graph at a time."""
    with reference_adapter(parameters, reference):
        reference_win = winner_error()
        reference_negatives = [error() for error in rejected_errors]
    with torch.no_grad():
        negative_values = [error() for error in rejected_errors]
    winner = winner_error()
    losses, coefficients = preference_coefficient(
        winner.detach(),
        torch.stack(negative_values),
        reference_win,
        torch.stack(reference_negatives),
        beta,
    )
    if not torch.isfinite(losses).all():
        raise FloatingPointError("Nonfinite online preference loss")
    scales = coefficients * (weight / len(rejected_errors))
    winner.backward(scales.sum())
    del winner
    for error, scale in zip(rejected_errors, scales.unbind()):
        error().backward(-scale)
    return losses.mean().detach()
