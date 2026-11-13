"""Structured pruning of a shared convolution and its dense head."""

from dataclasses import replace

import torch
from torch.nn import functional as F

from .model import PackedNetwork


def prune_single_conv(source, images, labels, channels, hidden, name):
    """Rank units with training-only activation×gradient saliency, then rebias.

    Whole channels/units are removed, so fan-in and deployment runtime shrink.
    Mean removed contributions are folded into downstream floating biases before
    exact integer compilation. Fine-tuning can recover the lost variation.
    """
    cfg = source.config
    if len(cfg.conv) != 1 or len(cfg.hidden) != 1 or cfg.pool_after:
        raise ValueError(
            "pruning requires one convolution, one hidden layer, no pooling"
        )
    out = cfg.conv[0][3]
    width = cfg.hidden[0][0]
    if not 1 <= channels <= out or not 1 <= hidden <= width:
        raise ValueError("invalid pruning dimensions")
    scale = images.new_tensor(1.0)
    conv, s0 = source.stages[0](images, scale, cfg, 1.0, "ste")
    dense, s1 = source.stages[1](conv, s0, cfg, 1.0, "ste")
    scores, _ = source.stages[2](dense, s1, cfg, 1.0, "ste")
    logits = (scores - 2 ** (cfg.score_bits - 1)) * cfg.score_step
    gc, gh = torch.autograd.grad(F.cross_entropy(logits, labels), (conv, dense))
    importance_c = (conv.detach() * gc).abs().mean((0, 2, 3))
    importance_h = (dense.detach() * gh).abs().mean(0)
    ci = importance_c.topk(channels).indices.sort().values
    hi = importance_h.topk(hidden).indices.sort().values
    locations = conv.shape[2] * conv.shape[3]
    cols = (ci[:, None] * locations + torch.arange(locations)[None, :]).flatten()
    removed_cols = torch.tensor(
        [i for i in range(out * locations) if i not in set(cols.tolist())],
        dtype=torch.long,
    )
    removed_h = torch.tensor(
        [i for i in range(width) if i not in set(hi.tolist())], dtype=torch.long
    )
    spec = (*cfg.conv[0][:3], channels, *cfg.conv[0][4:])
    target = PackedNetwork(
        replace(cfg, name=name, conv=(spec,), hidden=((hidden, cfg.hidden[0][1]),))
    )
    with torch.no_grad():
        means_c = conv.detach().flatten(1).mean(0) * s0.detach()
        means_h = dense.detach().mean(0) * s1.detach()
        rows = [ci, hi, torch.arange(cfg.classes)]
        columns = [torch.arange(source.stages[0].weight.shape[1]), cols, hi]
        for old, new, row, col in zip(
            source.stages, target.stages, rows, columns, strict=True
        ):
            new.weight.copy_(old.weight[row][:, col])
            new.bias.copy_(old.bias[row])
            if old.log_alpha is not None:
                new.log_alpha.copy_(old.log_alpha)
            if old.log_weight_scale is not None:
                new.log_weight_scale.copy_(old.log_weight_scale[row])
        target.stages[1].bias.add_(
            source.stages[1].weight[hi][:, removed_cols] @ means_c[removed_cols]
        )
        target.stages[2].bias.add_(
            source.stages[2].weight[:, removed_h] @ means_h[removed_h]
        )
        target.constrain_()
    return target, {
        "channels": ci.tolist(),
        "hidden_units": hi.tolist(),
        "method": "training-only activation-gradient saliency; mean contribution bias compensation",
    }
