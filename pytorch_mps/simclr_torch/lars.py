import torch
from torch.optim import Optimizer


class LARS(Optimizer):
    """Port of official lars_optimizer.LARSOptimizer (classic_momentum=True, no nesterov).

    Per-parameter update:
        g  = grad + wd * p                      (if not excluded)
        tr = eeta * ||p|| / ||g||               (if not excluded and both norms > 0, else 1)
        v  = momentum * v + lr * tr * g
        p -= v
    Parameters with ndim <= 1 (BN scale/shift, biases) are excluded from weight
    decay and layer adaptation, matching exclude_from_weight_decay=['batch_normalization','bias'].
    """

    def __init__(self, params, lr, momentum=0.9, weight_decay=1e-4, eeta=1e-3):
        super().__init__(params, dict(lr=lr, momentum=momentum,
                                      weight_decay=weight_decay, eeta=eeta))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr, mom, wd, eeta = (group["lr"], group["momentum"],
                                 group["weight_decay"], group["eeta"])
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                adapt = p.ndim > 1
                if adapt and wd:
                    g = g + wd * p
                trust = 1.0
                if adapt:
                    w_norm = torch.linalg.norm(p)
                    g_norm = torch.linalg.norm(g)
                    trust = torch.where(
                        (w_norm > 0) & (g_norm > 0), eeta * w_norm / g_norm,
                        torch.ones_like(w_norm))
                state = self.state[p]
                if "v" not in state:
                    state["v"] = torch.zeros_like(p)
                v = state["v"]
                v.mul_(mom).add_(g * (lr * trust))
                p.sub_(v)
