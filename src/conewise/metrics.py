"""Metrics on next-token logits.

A metric that names the tokens it needs lets the engine compute just those logits.  On small models
the unembedding is a large share of a forward pass, so this matters.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import torch
from torch import Tensor


@dataclass(frozen=True)
class Metric:
    """``fn(logits, examples)`` maps ``[N, k]`` logits to ``[N]`` values.

    ``tokens [B, k]`` lists the token ids whose logits are needed for each example of the base batch, or
    is ``None`` when the full vocabulary is needed.  ``examples [N]`` says which example each row is.
    """

    name: str
    fn: Callable[[Tensor, Tensor], Tensor]
    tokens: Optional[Tensor] = None


def logit_diff(answer: Tensor, foil: Tensor) -> Metric:
    """``logit(answer) - logit(foil)`` with one answer and one foil token id per example."""
    answer, foil = torch.as_tensor(answer).view(-1), torch.as_tensor(foil).view(-1)
    return Metric("logit_diff", lambda z, _: z[:, 0] - z[:, 1], torch.stack((answer, foil), 1))


def logit(token: Tensor) -> Metric:
    """The logit of one token per example."""
    return Metric("logit", lambda z, _: z[:, 0], torch.as_tensor(token).view(-1, 1))


def log_prob(token: Tensor) -> Metric:
    """Log-probability of one token per example (needs the full vocabulary)."""
    token = torch.as_tensor(token).view(-1)
    return Metric("log_prob", lambda z, ex: z.log_softmax(-1).gather(1, token.to(z.device)[ex][:, None])[:, 0])


def prob(token: Tensor) -> Metric:
    """Probability of one token per example (needs the full vocabulary)."""
    token = torch.as_tensor(token).view(-1)
    return Metric("prob", lambda z, ex: z.softmax(-1).gather(1, token.to(z.device)[ex][:, None])[:, 0])


def kl_from(reference_logits: Tensor) -> Metric:
    """KL(reference || edited) over the full vocabulary, against ``[B, vocab]`` reference logits."""
    ref = reference_logits.log_softmax(-1)

    def fn(z: Tensor, ex: Tensor) -> Tensor:
        r = ref.to(z.device)[ex]
        return (r.exp() * (r - z.log_softmax(-1))).sum(-1)

    return Metric("kl", fn)
