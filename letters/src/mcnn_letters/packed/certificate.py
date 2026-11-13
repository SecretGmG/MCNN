"""Algebraic certificates for all bit patterns, plus exact native-engine spot checks."""

import torch

from .model import CompiledAffine


def affine_certificate(stage, score_bits=False, score_complements=True):
    weights, bias, negative, lanes = stage.binary_engine(
        score_bits=score_bits, score_complements=score_complements
    )
    bits = stage.layout["input_bits"]
    coefficients = (
        stage.weight.long()[:, :, None] * 2 ** torch.arange(bits)[None, None, :]
    ).flatten(1)
    expected = coefficients.repeat_interleave(lanes, 0)
    # Substituting complement=1-bit into every physical row proves equality
    # for all binary inputs, rather than checking a finite random sample.
    coefficient_identity = (
        torch.equal(weights[:, 0::2] - weights[:, 1::2], expected)
        if stage.layout.get("dual_rails", True)
        and not stage.layout.get("positive_padding")
        else torch.equal(weights, expected)
    )
    constant_identity = torch.equal(
        bias
        + (
            weights[:, 1::2].sum(1)
            if stage.layout.get("dual_rails", True)
            and not stage.layout.get("positive_padding")
            else 0
        ),
        negative.repeat_interleave(lanes),
    )
    if stage.layout.get("positive_padding"):
        coefficient_identity = torch.equal(weights[::2], expected) and bool(
            (weights[1::2] == 0).all()
        )
        constant_identity = torch.equal(
            bias[::2], negative.repeat_interleave(lanes)
        ) and bool((bias[1::2] == 0).all())
    bounds = True
    for row in range(len(weights)):
        lo, hi = (-15, 2**31 - 1 - 15) if row % 2 == 0 else (15 - (2**31 - 1), 15)
        bounds = bounds and bool(((weights[row] >= lo) & (weights[row] <= hi)).all())
    thresholds = stage.thresholds
    monotone = bool((thresholds[:, 1:] >= thresholds[:, :-1]).all())
    return {
        "valid": coefficient_identity
        and constant_identity
        and bounds
        and monotone
        and stage.physicality()["valid"],
        "all_input_patterns_affine_identity": coefficient_identity
        and constant_identity,
        "alternating_bookshelf_weight_bounds": bounds,
        "monotone_integer_thresholds": monotone,
        "logical_weights": stage.weight.numel(),
        "physical_rows_per_engine": len(weights),
        "nonzero_bookshelf_constants_per_engine": int((weights != 0).sum()),
    }


def certificate(model, score_bit_outputs=False):
    model_timing = model.timing()
    if score_bit_outputs:
        final = model_timing["stages"][-1]
        final["parallel_output_rows"] = final["outputs"] * final["output_bits"]
    stages = []
    total_constants = 0
    for stage, timing in zip(model.stages, model_timing["stages"], strict=True):
        if isinstance(stage, CompiledAffine):
            item = affine_certificate(
                stage,
                score_bits=score_bit_outputs and stage.layout["final"],
                score_complements=False,
            )
        else:
            item = affine_certificate(stage.affine_proxy())
            item["pool"] = stage.layout["pool"]
            item["identity"] = (
                "radix tuple maximum"
                if stage.layout["pool"] == "max"
                else "integer sum and sorted thresholds"
            )
        item["engine_copies"] = timing["engine_copies"]
        total_constants += (
            item["nonzero_bookshelf_constants_per_engine"] * item["engine_copies"]
        )
        stages.append(item)
    return {
        "valid": all(s["valid"] for s in stages),
        "stages": stages,
        "nonzero_bookshelf_constants": total_constants,
        "physicality": model.physicality(),
        "timing": model_timing,
    }


@torch.no_grad()
def audit_native(stage, values, score_bits=False):
    """Run real activation patches through the preexisting native binary engine."""
    from mcnn_neural import BinaryStack
    from torch.nn import functional as F

    from .model import _patches
    from .pool import patches

    if isinstance(stage, CompiledAffine):
        x, _ = _patches(values, stage.layout)
        weights, bias, _, _ = stage.binary_engine(
            score_bits=score_bits, score_complements=False
        )
    else:
        x = patches(values, stage.layout).reshape(-1, stage.layout["inputs"])
        weights, bias, _, _ = stage.binary_engine()
    x = x[:32].long()
    bits = stage.layout["input_bits"]
    rails = ((x[:, :, None] >> torch.arange(bits)) & 1).flatten(1)
    if stage.layout.get("dual_rails", True) and not stage.layout.get(
        "positive_padding"
    ):
        rails = torch.stack((rails, 1 - rails), -1).flatten(1)
    native = BinaryStack((rails.shape[1], weights.shape[0]), 15)
    native.core.layers[0].weight.copy_(weights.double())
    native.core.layers[0].bias.copy_(bias.double())
    assert native.physicality()["valid"]
    assert torch.equal(
        native.preactivation(rails.double()), F.linear(rails, weights, bias)
    )
    return {
        "patterns": len(x),
        "physical_input_rails": rails.shape[1],
        "physical_output_rows": weights.shape[0],
        "native_binary_engine_match": True,
    }
