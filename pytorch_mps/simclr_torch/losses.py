import torch
import torch.nn.functional as F

LARGE_NUM = 1e9


def contrastive_loss(hidden, temperature=0.5, hidden_norm=True):
    """Port of official objective.add_contrastive_loss (single device).

    hidden: (2N, D); first N rows = view 1, last N rows = view 2.
    Returns loss = loss_a + loss_b (sum of two means, as in the official code),
    plus logits_ab / labels for a contrastive-accuracy metric.
    """
    if hidden_norm:
        hidden = F.normalize(hidden, dim=-1)
    h1, h2 = hidden.chunk(2, dim=0)
    n = h1.size(0)
    masks = torch.eye(n, device=hidden.device, dtype=hidden.dtype)
    labels = torch.arange(n, device=hidden.device)

    logits_aa = h1 @ h1.T / temperature - masks * LARGE_NUM
    logits_bb = h2 @ h2.T / temperature - masks * LARGE_NUM
    logits_ab = h1 @ h2.T / temperature
    logits_ba = h2 @ h1.T / temperature

    loss_a = F.cross_entropy(torch.cat([logits_ab, logits_aa], 1), labels)
    loss_b = F.cross_entropy(torch.cat([logits_ba, logits_bb], 1), labels)
    return loss_a + loss_b, logits_ab, labels
