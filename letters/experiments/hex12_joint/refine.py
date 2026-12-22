"""Joint quantization-aware refinement of both layers of the deployed 12x12 network.

The previous refinement (``hex12_margin``) retrained only the 16-output head on a
frozen hidden layer. This recipe also moves the 128 hidden neurons. Every forward
pass uses the exact integer hardware semantics: weights rounded and clamped to
-15..15, binary hidden units ``W x + c > 0`` and integer head logits. Gradients pass
through the rounding unchanged and through the hidden step as a sigmoid surrogate.

Model selection uses validation data only, with the same objective and safety gates
as ``hex12_margin`` (no regressions on the human, frozen and grid validation sets,
no extra false accepts, the reported regression case still a strict win). The
threshold spacing is recalibrated on validation data afterwards. Hidden biases stay
<= 0 and head biases <= -84, so a blank grid still produces all zeros.

Result (2026-12-14, negative): 12 runs over hidden lr 0..0.008, head lr 0.002..0.01,
anchor 0.5..5, tau 4..12, grid-heavy and negative-heavy mixes, and up to 2x negative
loss weight. No checkpoint passed the gates. Validation objective improved by at most
+0.0055, and every such checkpoint lost human/frozen drawings or let in more noise.
The deployed model was kept.
"""

import argparse
import sys
from pathlib import Path

import torch
from mcnn_binary.v2.stack import plan_stack
from mcnn_neural import BinaryAffine, MonotonicActivation, Network
from torch.nn import functional as F

from mcnn_letters.confidence_data import LETTERS, ROOT, save_json, sha

sys.path.insert(0, str(Path(__file__).parents[1] / "hex12_margin"))
import refine as margin  # noqa: E402  (shared data loading, objective and gates)

DEPLOYED = LETTERS / "models/12x12_digits/network.json"
MIX = (208, 144, 64, 16, 4, 32, 40)  # same per-source batch mix as hex12_margin


def ste_round(p):
    return p.round().detach() + (p - p.detach())


def hidden_bits(x, w, c, tau=None):
    pre = F.linear(x, w, c)
    hard = (pre > 0).float()
    if tau is None:
        return hard
    soft = torch.sigmoid(pre / tau)
    return hard + (soft - soft.detach())


def integer_logits(features, params):
    w, c, u, k = (p.detach().round() for p in params)
    return {
        key: (F.linear(hidden_bits(x, w, c), u, k), y) for key, (x, y) in features.items()
    }


def calibrate(values, baseline):
    """Same threshold family as hex12_margin: -84, then 3 edge, 8 middle, 3 edge gaps."""
    best = None
    for middle in range(7, 16):
        for edge in range(9, 16):
            levels = torch.tensor([-84] + [edge] * 3 + [middle] * 8 + [edge] * 3).cumsum(0)
            stats = margin.diagnostics(values, levels)
            if margin.eligible(stats, baseline) and (
                best is None or margin.objective(stats) > best[0]
            ):
                best = (margin.objective(stats), levels, stats)
    return best


def main(args):
    torch.set_num_threads(args.threads)
    out_dir = args.directory
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    train, val, overlap, version = margin.inputs()

    graph = Network.load(DEPLOYED)
    a, h, b, t = graph.modules
    assert all(r == (0,) for r in h.thresholds)
    deployed_levels = torch.tensor(t.thresholds[0])
    init = [torch.tensor(v, dtype=torch.float32) for v in (a.weights, a.bias, b.weights, b.bias)]
    params = [v.clone().requires_grad_() for v in init]
    w0, c0, u0, k0 = init

    baseline = margin.diagnostics(integer_logits(val, init), deployed_levels)
    base_obj = margin.objective(baseline)
    optimizer = torch.optim.Adam(
        [
            {"params": params[:1], "lr": args.lr_hidden},
            {"params": params[1:2], "lr": args.lr_bias},
            {"params": params[2:], "lr": args.lr_head},
        ]
    )
    best = None
    log = []
    for step in range(args.steps + 1):
        if step % args.eval_every == 0:
            # Validation-only model selection, evaluated with the deployed spacing.
            values = integer_logits(val, params)
            stats = margin.diagnostics(values, deployed_levels)
            obj = margin.objective(stats)
            ok = margin.eligible(stats, baseline)
            flips = int(((params[0].detach().round() - w0) != 0).sum())
            log.append(dict(step=step, objective=obj, eligible=ok, hidden_weight_changes=flips))
            if ok and (best is None or obj > best[0]):
                best = (obj, step, [p.detach().round().clone() for p in params])
            if step % (args.eval_every * 5) == 0:
                print(
                    step, round(obj, 4), ok, flips,
                    {k: s.get("correct", s["accepted"]) for k, s in stats.items()},
                    flush=True,
                )
        if step == args.steps:
            break
        if step in (int(0.6 * args.steps), int(0.85 * args.steps)):
            for group in optimizer.param_groups:
                group["lr"] *= 0.35
        draws = []
        for (x, y), size in zip(train, args.mix, strict=True):
            ix = torch.randint(0, len(y), (size * args.batch_scale,))
            draws.append((x[ix], y[ix]))
        x, y = (torch.cat(v) for v in zip(*draws))
        w, c, u, k = (ste_round(p) for p in params)
        bits = hidden_bits(x, w, c, tau=args.tau)
        z = F.linear(bits, u, k)
        with torch.no_grad():
            old = F.linear(hidden_bits(x, w0, c0), u0, k0)
        good = y >= 0
        target = z[good].gather(1, y[good, None]).squeeze(1)
        rivals = z[good].masked_fill(F.one_hot(y[good], 16).bool(), -10000.0)
        loss = (
            F.cross_entropy(z[good] / 18, y[good])
            + 0.35 * F.softplus((-target - 32) / 16).mean()
            + 0.12 * F.softplus((rivals.max(1).values + 60) / 16).mean()
            + 0.13 * args.negative_weight * F.softplus((z[~good].max(1).values + 96) / 14).mean()
            + args.anchor * F.smooth_l1_loss(z / 35, old / 35)
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            params[0].clamp_(-15, 15)
            params[1].clamp_(max=0)
            params[2].clamp_(-15, 15)
            params[3].clamp_(max=-84)

    save_json(out_dir / "trace.json", dict(args={k: str(v) for k, v in vars(args).items()}, log=log))
    if best is None:
        print("no eligible checkpoint; baseline objective", round(base_obj, 4))
        return
    _, step, ps = best
    calibrated = calibrate(integer_logits(val, ps), baseline)
    if calibrated is None:
        print("no eligible threshold spacing")
        return
    obj, levels, stats = calibrated
    w, c, u, k = (v.int().tolist() for v in ps)
    out = Network(
        graph.input,
        [
            BinaryAffine(a.name, tuple(map(tuple, w)), tuple(c)),
            h,
            BinaryAffine(b.name, tuple(map(tuple, u)), tuple(k)),
            MonotonicActivation(t.name, (tuple(levels.tolist()),) * 16),
        ],
        name=graph.name,
        metadata={**graph.metadata, "refinement": "joint_qat_v1"},
    )
    assert not any(out.evaluate([0] * 144))
    # Cross-check the torch path against the reference evaluator on validation scans.
    xs, _ = val["scan"]
    probe = xs[:: max(1, len(xs) // 64)]
    torch_scores = (
        F.linear(hidden_bits(probe, ps[0], ps[1]), ps[2], ps[3])[:, :, None] > levels
    ).sum(2)
    ref = torch.tensor([out.evaluate([int(v) for v in row]) for row in probe.int().tolist()])
    assert torch.equal(torch_scores, ref), "torch integer path disagrees with Network.evaluate"
    out.save(out_dir / "network.json")
    save_json(
        out_dir / "metrics.json",
        dict(step=step, objective=obj, baseline_objective=base_obj, validation=stats,
             baseline_validation=baseline),
    )
    save_json(
        out_dir / "training_source.json",
        dict(
            recipe="joint_qat_v1",
            recipe_sha256=sha(__file__),
            torch_version=str(torch.__version__),
            parent_sha256=sha(DEPLOYED),
            selected_sha256=sha(out_dir / "network.json"),
            selection_step=step,
            seed=args.seed,
            steps=args.steps,
            hyperparameters=dict(
                lr_hidden=args.lr_hidden, lr_bias=args.lr_bias, lr_head=args.lr_head,
                negative_weight=args.negative_weight, tau=args.tau,
                anchor=args.anchor, batch_scale=args.batch_scale, mix=list(args.mix),
            ),
            removed_training_overlaps=overlap,
            collection_version=version,
            hidden_layer_identical=False,
            thresholds=levels.tolist(),
            test_used_for_selection=False,
            stroke_sha256=sha(ROOT / "strokes.pt"),
            frozen_sha256=sha(ROOT / "frozen.pt"),
            grid_supplement_sha256=sha(LETTERS / "data/hex12/grid_supplement.pt"),
            grid_regressions_sha256=sha(LETTERS / "data/hex12/grid_regressions.json"),
        ),
    )
    save_json(out_dir / "layout.json", plan_stack((144, 128, 16)).to_dict())
    print("selected", step, round(obj, 4), "baseline", round(base_obj, 4), levels.tolist())
    print({k: s.get("correct", s["accepted"]) for k, s in stats.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--seed", type=int, default=407)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--lr-hidden", type=float, default=0.004)
    parser.add_argument("--lr-head", type=float, default=0.01)
    parser.add_argument("--lr-bias", type=float, default=0.004)
    parser.add_argument("--negative-weight", type=float, default=1.0)
    parser.add_argument("--tau", type=float, default=8.0)
    parser.add_argument("--anchor", type=float, default=1.0)
    parser.add_argument("--batch-scale", type=int, default=2)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument(
        "--mix", type=int, nargs=7, default=MIX,
        help="per-batch draws from scan, stroke, grid, grid supplement, regression, noise, other",
    )
    main(parser.parse_args())
