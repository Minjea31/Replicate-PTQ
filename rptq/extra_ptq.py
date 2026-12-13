"""Additional PTQ controls. Input weights are [out,in]."""

import torch
from .grid import Grid
from .replicate_curvature import curvature_factors, dual_blocks, round_dual


def signed(w, bits):
    u = w.float().unflatten(1, (-1, 128))
    limit = 2 ** (bits - 1)
    s = (
        torch.maximum(u.amax(-1) / (limit - 1), -u.amin(-1) / limit)
        .clamp_min(2**-24)
        .half()
    )
    return Grid(
        (u / s.float()[..., None]).round().clamp(-limit, limit - 1).flatten(1).char(),
        s,
        128,
    )


def affine(w, x, bits, solver, mode):
    # DASH-Q Algorithm 1 with unnormalized diagonal weights.
    u = w.float().unflatten(1, (-1, 128))
    h = x.float().square().sum(0).view(1, -1, 128)
    hsum = h.sum(-1, keepdim=True).clamp_min(1e-12)
    mu = (h * u).sum(-1, keepdim=True) / hsum
    top = 2**bits - 1
    offset = -u.amin(-1, keepdim=True)
    s = (u.amax(-1, keepdim=True) + offset) / top
    for _ in range(9):
        q = ((u + offset) / s.clamp_min(2**-24)).round().clamp(0, top)
        avg = (h * q).sum(-1, keepdim=True) / hsum
        diff = q - avg
        s = (
            (h * diff * (u - mu)).sum(-1, keepdim=True)
            / ((h * diff.square()).sum(-1, keepdim=True) + 0.01)
        ).clamp_min(2**-24)
        offset = s * avg - mu
    s = s.half().float()
    offset = offset.half().float()
    q = ((u + offset) / s).round().clamp(0, top)
    if mode != "dash":
        limit = 2 ** (bits - 1)
        centered = (u + offset - limit * s).flatten(1)
        grid = Grid((q - limit).flatten(1).char(), s.squeeze(-1).half(), 128)
        if mode == "affine10":
            from .grid import curvature

            codes = solver(centered, curvature(x, 0.1), grid).codes
        else:
            z, d, _ = curvature_factors(
                x, 4, "fixed40" if mode == "affine40" else "global"
            )
            codes = round_dual(
                centered, grid, z, *dual_blocks(z, d, 128), solver=solver
            ).codes
        q = codes.float().unflatten(1, (-1, 128)) + limit
    return (q * s - offset).flatten(1).half()


def awq(layer, cal, args):
    from pathlib import Path
    import sys
    from .evaluation import step, linear_weights, set_weight

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / ".cache"))
    from awq_reference.quantize.auto_scale import auto_scale_block, apply_scale
    from awq_reference.quantize.auto_clip import auto_clip_layer
    from awq_reference.quantize.quantizer import pseudo_quantize_tensor

    feats = {name: [] for name in linear_weights(layer)}
    stride = args.context // args.samples
    hooks = [
        layer.get_submodule(k).register_forward_pre_hook(
            lambda m, a, name=k: feats[name].append(
                a[0][:, stride - 1 :: stride].contiguous().clone()
            )
        )
        for k in feats
    ]
    step(layer, cal, args.batch)
    for h in hooks:
        h.remove()
    feats = {k: torch.cat(v) for k, v in feats.items()}
    conf = {"zero_point": True, "q_group_size": 128}
    positions = torch.arange(stride - 1, args.context, stride, device="cuda")[None]
    # Reindex the sampled subsequence for the short rotary cache.
    scales = auto_scale_block(
        layer,
        {"position_ids": torch.arange(positions.size(1), device="cuda")[None]},
        args.bits,
        conf,
        feats,
    )
    apply_scale(layer, scales, feats)
    layer.cuda()
    for k, w in linear_weights(layer).items():
        if not ("q_proj" in k or "k_proj" in k):
            bound = auto_clip_layer(
                w, feats[k], args.bits, conf, n_sample_token=len(cal) * args.samples
            )
            w = w.unflatten(1, (-1, 128)).clamp(-bound, bound).flatten(1)
        set_weight(layer, k, pseudo_quantize_tensor(w, n_bit=args.bits, **conf))
