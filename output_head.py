"""The head is built using some parameters and then fitted with token counts. This is part of an offline build process that involves 
clustering, codebooks, and active sets. The output from the head is the final hidden states for each item in a batch, after a layer 
normalization step.

Here's how things are handled:

Restricted heads, like those with fixed clustering or multi-probe methods, calculate exact probabilities only for a specific subset of items 
called an active set. For items not in this set, they assign a very low probability (-infinity in the raw output). The system then adjusts 
these raw outputs to create a full vocabulary distribution. For items in the active set, the probability is mainly determined by the softmax 
of those items, with a small adjustment. For items outside the active set, the probability is spread evenly and thinly. The perplexity 
calculated from this method is called "mixture-normalized perplexity."

Heads that are not restricted, such as full softmax baselines or VQ-Logits, provide approximate probabilities for the entire vocabulary. 
They use their own softmax calculation, and their perplexity is considered standard.

A rule is that every row in the output must have at least one valid, finite logit.

The cost is measured by the number of d-dimensional dot products needed per position. This is used as a proxy for FLOPs, and actual energy and
latency are measured separately. The calculation includes:
The number of positions where exact logits were computed (which is the size of the active set, |S|, for restricted heads).
Any extra dot products needed for auxiliary calculations, like scoring centroids or codebooks.
The total cost for a full head is equivalent to calculating for the entire vocabulary (V).
"""
from __future__ import annotations

import abc
import math
from dataclasses import dataclass, field
from typing import Dict, Optional, Type

import torch


@dataclass
class HeadOutput:
    logits: torch.Tensor          
    n_scored: torch.Tensor        
    n_overhead: torch.Tensor      
    info: dict = field(default_factory=dict)  

    @property
    def dot_products(self) -> torch.Tensor:
        return self.n_scored + self.n_overhead


class OutputHead(abc.ABC):
    """Base class. Subclasses implement _forward (and _fit if they need preprocessing)."""

    name: str = "base"
    restricted: bool = False      # True -> logits are -inf outside an active set, eps-mixture normalisation applies
    check_outputs: bool = True    # set False in timing runs to avoid validation overhead

    def __init__(self):
        self.W: Optional[torch.Tensor] = None
        self.vocab_size: Optional[int] = None
        self.d_model: Optional[int] = None

    def fit(self, W: torch.Tensor, token_counts=None, seed: int = 0, train_hidden=None, train_targets=None):
        """Build index structures. W: (V, d).

        Optional data for methods that need it (fixed clustering needs train hidden states and their next tokens):
        train_hidden (M, d), train_targets (M,). Others ignore them.
        """
        if W.ndim != 2:
            raise ValueError(f"W must be (V, d), got {tuple(W.shape)}")
        self.W = W.detach()
        self.vocab_size, self.d_model = self.W.shape
        self._fit(token_counts=token_counts, seed=seed, train_hidden=train_hidden, train_targets=train_targets)
        return self

    def _fit(self, token_counts, seed: int, train_hidden, train_targets) -> None:
        pass

    def to(self, device) -> "OutputHead":
        self.W = self.W.to(device)
        self._to(device)
        return self

    def _to(self, device) -> None:
        pass

    @abc.abstractmethod
    def _forward(self, h: torch.Tensor) -> HeadOutput:
        ...

    @torch.no_grad()
    def __call__(self, h: torch.Tensor) -> HeadOutput:
        if self.W is None:
            raise RuntimeError("call .fit(W) before using the head")
        if h.ndim != 2 or h.shape[1] != self.d_model:
            raise ValueError(f"h must be (N, {self.d_model}), got {tuple(h.shape)}")
        out = self._forward(h.to(self.W.device, self.W.dtype))
        if self.check_outputs:
            self._check(out, h.shape[0])
        return out

    def _check(self, out: HeadOutput, n: int) -> None:
        if out.logits.shape != (n, self.vocab_size):
            raise ValueError(f"logits must be ({n}, {self.vocab_size}), got {tuple(out.logits.shape)}")
        if out.n_scored.shape != (n,) or out.n_overhead.shape != (n,):
            raise ValueError("n_scored and n_overhead must have shape (N,)")
        if not torch.isfinite(out.logits).any(-1).all():
            raise ValueError("every row must contain at least one finite logit")
        if not self.restricted and not torch.isfinite(out.logits).all():
            raise ValueError("non-restricted heads must return finite logits for the whole vocabulary")

    def hparams(self) -> dict:
        return {}

    def describe(self) -> dict:
        return {"name": self.name, "restricted": self.restricted, **self.hparams()}


# registry
HEAD_REGISTRY: Dict[str, Type[OutputHead]] = {}


def register_head(cls: Type[OutputHead]) -> Type[OutputHead]:
    if cls.name in HEAD_REGISTRY:
        raise ValueError(f"duplicate head name {cls.name}")
    HEAD_REGISTRY[cls.name] = cls
    return cls


def build_head(name: str, **hparams) -> OutputHead:
    return HEAD_REGISTRY[name](**hparams)


# baseline (Baseline B path)
@register_head
class FullSoftmaxHead(OutputHead):
    """Exact full softmax through the same head path as the sparse methods: logits = h W^T."""

    name = "full"

    def _forward(self, h):
        logits = h @ self.W.T
        n, v = logits.shape
        return HeadOutput(logits,
                          n_scored=torch.full((n,), v, dtype=torch.long, device=h.device),
                          n_overhead=torch.zeros(n, dtype=torch.long, device=h.device))


# normalisation + evaluation
def head_log_probs(logits: torch.Tensor, restricted: bool, eps: float) -> torch.Tensor:
    """Full-vocabulary log-probabilities of a head's output"""
    if not restricted:
        return torch.log_softmax(logits, -1)
    v = logits.shape[1]
    inside = torch.isfinite(logits)
    n_s = inside.sum(-1, keepdim=True)
    lp_in = torch.log_softmax(logits, -1) + math.log(1.0 - eps)          # -inf outside S
    lp_out = torch.log(eps / (v - n_s).clamp(min=1).to(logits.dtype)).expand_as(lp_in)
    lp = torch.where(inside, lp_in, lp_out)
    return torch.where(n_s == v, torch.log_softmax(logits, -1), lp)       # |S| = V: nothing outside to share eps


@torch.no_grad()
def evaluate_head(head: OutputHead, H: torch.Tensor, W: torch.Tensor, targets: Optional[torch.Tensor] = None,
                  eps: float = 1e-4, recall_k: Optional[int] = None, batch_size: int = 512) -> dict:
    """Compare a head with the exact softmax on hidden states H (N, d), next-token targets (N,).
    """
    ref_head = FullSoftmaxHead().fit(W).to(H.device)
    acc = {k: [] for k in ("agree", "kl", "dots", "scored", "over", "nll", "gold", "top1_in")}
    for i in range(0, H.shape[0], batch_size):
        h = H[i:i + batch_size]
        ref, out = ref_head(h), head(h)
        lp_ref = torch.log_softmax(ref.logits, -1)
        lp = head_log_probs(out.logits, head.restricted, eps)
        ref_top1 = ref.logits.argmax(-1)
        acc["agree"].append((out.logits.argmax(-1) == ref_top1).float().cpu())
        acc["kl"].append((lp_ref.exp() * (lp_ref - lp)).sum(-1).cpu())
        acc["dots"].append(out.dot_products.float().cpu())
        acc["scored"].append(out.n_scored.float().cpu()); acc["over"].append(out.n_overhead.float().cpu())
        if head.restricted:
            acc["top1_in"].append(torch.isfinite(out.logits.gather(1, ref_top1[:, None]).squeeze(1)).float().cpu())
        if targets is not None:
            t = targets[i:i + batch_size].to(h.device)[:, None]
            acc["nll"].append(-lp.gather(1, t).squeeze(1).cpu())
            if head.restricted:
                acc["gold"].append(torch.isfinite(out.logits.gather(1, t).squeeze(1)).float().cpu())
            elif recall_k is not None:
                topk = out.logits.topk(recall_k, -1).indices
                acc["gold"].append((topk == t).any(-1).float().cpu())
    cat = torch.cat
    res = {"n": H.shape[0], "eps": eps if head.restricted else None,
           "top1_agreement": cat(acc["agree"]).mean().item(),
           "kl_to_full_mean": cat(acc["kl"]).mean().item(),
           "kl_to_full_p95": torch.quantile(cat(acc["kl"]), 0.95).item(),
           "mean_dot_products": cat(acc["dots"]).mean().item(),
           "dot_product_fraction_of_full": cat(acc["dots"]).mean().item() / head.vocab_size,
           "mean_active_set_size": cat(acc["scored"]).mean().item(), "mean_overhead": cat(acc["over"]).mean().item()}
    if head.restricted:
        res["full_argmax_in_set"] = cat(acc["top1_in"]).mean().item()
    if targets is not None:
        res["nll"] = cat(acc["nll"]).mean().item()
        res["mixture_perplexity" if head.restricted else "perplexity"] = math.exp(res["nll"])
        if acc["gold"]:
            res["gold_recall"] = cat(acc["gold"]).mean().item()
            res["miss_rate"] = 1.0 - res["gold_recall"]
    return res


# self-test
if __name__ == "__main__":
    torch.manual_seed(0)
    V, d, N = 1000, 32, 300
    W, H = torch.randn(V, d), torch.randn(N, d)
    tgt = torch.randint(0, V, (N,))

    @register_head
    class _FirstHalfToy(OutputHead):
        """Toy restricted head: active set = first half of vocab."""
        name = "toy_first_half"
        restricted = True

        def _forward(self, h):
            logits = h @ self.W.T
            logits[:, self.vocab_size // 2:] = float("-inf")
            n = h.shape[0]
            return HeadOutput(logits, torch.full((n,), self.vocab_size // 2, dtype=torch.long),
                              torch.zeros(n, dtype=torch.long))

    toy_head = build_head("toy_first_half").fit(W)
    lp = head_log_probs(toy_head(H).logits, True, 1e-3)
    assert torch.allclose(lp.exp().sum(-1), torch.ones(N), atol=1e-4), "mixture distribution must sum to 1"

    full = evaluate_head(build_head("full").fit(W), H, W, tgt)
    toy = evaluate_head(toy_head, H, W, tgt, eps=1e-3)
    assert abs(full["kl_to_full_mean"]) < 1e-6 and full["top1_agreement"] == 1.0
    assert abs(toy["dot_product_fraction_of_full"] - 0.5) < 1e-9
    assert 0.3 < toy["miss_rate"] < 0.7 and toy["kl_to_full_mean"] > 0
    print("full:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in full.items()})
    print("toy :", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in toy.items()})
    print("output_head self-test passed")