import os
import hashlib
import ctypes as ct
import json
import argparse
from pathlib import Path
from contextlib import ExitStack
import torch
import numpy as np
from torch import nn
from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM
from .evaluation import (
    Weights,
    choose_inputs,
    step,
    cuda_clock,
    linear_weights,
    set_weight,
    evaluate,
)
from .inputs import META, where
from .extra_ptq import signed, affine
from .grid import Grid, rtn, gptq, curvature
from .replicate_curvature import (
    curvature_factors,
    dual_blocks,
    round_dual,
    inverse_upper,
    reliability,
)

kernel = ct.CDLL(str(Path(__file__).resolve().parents[1] / ".cache/rptq.so")).launch
kernel.restype = None


def fast(w, f, grid):
    assert (
        w.shape[0] % 4 == 0
        and w.shape[1] % 128 == 0
        and grid.group == 128
        and f.dtype == torch.float32
        and w.is_cuda
        and f.is_cuda
    )
    work = w.float().clone()
    codes = torch.empty_like(grid.codes)
    for i in range(0, w.shape[1], 128):
        b = slice(i, i + 128)
        x = work[:, b].contiguous()
        factor = f[b, b].contiguous()
        s = grid.scales[:, i // 128].float().contiguous()
        q = torch.empty_like(x, dtype=torch.int8)
        e = torch.empty_like(x)
        kernel(
            len(w),
            *[ct.c_void_p(t.data_ptr()) for t in (x, factor, s, q, e)],
            ct.c_void_p(torch.cuda.current_stream().cuda_stream),
        )
        codes[:, b] = q
        if i + 128 < w.shape[1]:
            work[:, i + 128 :].addmm_(e, f[b, i + 128 :], alpha=-1)
    return Grid(codes, grid.scales, 128)


def check():
    torch.manual_seed(19)
    x = torch.randn(128, 512, device="cuda")
    w = torch.randn(128, 512, device="cuda").half()
    grid = rtn(w)
    c = x / x.square().mean(0).sqrt()
    grams = torch.stack([a.T @ a / 32 for a in c.chunk(4)])
    grams.diagonal(dim1=1, dim2=2).zero_()
    sig, noise = reliability(x, 4)
    expected = (
        sum((a * b).sum(1) for i, a in enumerate(grams) for b in grams[i + 1 :]) / 6
    )
    torch.testing.assert_close(sig, expected.clamp_min(0), atol=2e-5, rtol=1e-4)
    torch.testing.assert_close(noise, grams.var(0).sum(1) / 4)
    for mode in ["feature", "global", "dual", "uniform"]:
        z, d, _ = curvature_factors(x, 4, mode)
        h = z.T @ z + torch.diag(d)
        torch.testing.assert_close(
            h.diag(), x.square().mean(0) + 0.01 * x.square().mean()
        )
        f = inverse_upper(h)
        ref = gptq(w, f, grid).codes
        ff = fast(w, f, grid).codes
        assert torch.equal(ref, ff)
        sol = round_dual(w, grid, z, *dual_blocks(z, d, 128), solver=fast)
        diff = (sol.codes != ref).float().mean().item()
        print(mode, diff)
        assert diff < 0.001


groups = [
    ["self_attn." + c + "_proj" for c in "qkv"],
    ["self_attn.o_proj"],
    ["mlp.gate_proj", "mlp.up_proj"],
    ["mlp.down_proj"],
]


def fit(layer, values, base, cal, mode, args):
    xs = {k[0]: [] for k in groups}
    handles = []
    take = args.context // args.samples
    for name in xs:
        handles.append(
            layer.get_submodule(name).register_forward_pre_hook(
                lambda m, a, k=name: xs[k].append(
                    a[0][:, take - 1 :: take].flatten(0, 1).contiguous()
                )
            )
        )
    step(layer, cal, args.batch)
    for h in handles:
        h.remove()
    keep = []
    for names in groups:
        x = torch.cat(xs[names[0]])
        if mode in ("dash", "hybrid", "affine10", "affine40"):
            for k in names:
                set_weight(layer, k, affine(values[k], x, args.bits, fast, mode))
        elif mode.startswith("dense"):
            f = curvature(x, float(mode[5:]) / 100)
            for k in names:
                set_weight(layer, k, fast(values[k], f, base[k]).weight())
            del f
        else:
            z, d, a = curvature_factors(x, 4, mode)
            keep.append(a)
            blocks, norm = dual_blocks(z, d, 128)
            for k in names:
                set_weight(
                    layer,
                    k,
                    round_dual(
                        values[k], base[k], z, blocks, norm, solver=fast
                    ).weight(),
                )
            del blocks, norm
    return keep


def lambada(tok, args):
    path = Path(".cache/lambada_test_en.jsonl")
    path = Path(os.environ.get("LAMBADA_JSONL", path))
    if (
        hashlib.sha256(path.read_bytes()).hexdigest()
        != "4aa8d02cd17c719165fc8a7887fddd641f43fcafa4b1c806ca8abc31fabdb226"
    ):
        raise ValueError("Unexpected LAMBADA corpus")
    lines = path.read_text().splitlines()
    data = torch.zeros(args.tasks, args.context + 1, dtype=torch.long)
    info = []
    for i in np.random.default_rng(891).permutation(len(lines)):
        text = json.loads(lines[i])["text"].rstrip()
        ids, prefix = tok([text, text.rsplit(" ", 1)[0]], add_special_tokens=False)[
            "input_ids"
        ]
        n = 0
        for a, b in zip(ids, prefix):
            if a != b:
                break
            n += 1
        cut = max(0, len(ids) - args.context - 1)
        if not cut < n < len(ids):
            continue
        data[len(info), : len(ids) - cut] = torch.tensor(ids[cut:])
        info.append((int(i), n - cut, len(ids) - cut))
        if len(info) == args.tasks:
            break
    return data, info


@torch.inference_mode()
def run(name, args):
    if name == "tinytext":
        from transformers import LlamaConfig, LlamaTokenizer

        root = Path(os.environ.get("TINYLLAVA_DIR", ".cache/checkpoints/tinytext"))
        META[name] = (
            "TinyLLaVA-1.5B language decoder",
            hashlib.sha256((root / "config.json").read_bytes()).hexdigest(),
        )
        config = LlamaConfig.from_dict(json.loads((root / "config.json").read_text()))
        tok = LlamaTokenizer.from_pretrained(root)
    else:
        root = where(name)
        config = AutoConfig.from_pretrained(root)
        tok = AutoTokenizer.from_pretrained(root, use_fast=name != "mistral")
    config._attn_implementation = "sdpa"
    inputs, prov = choose_inputs(tok, args, args.seed)
    del inputs["probe"], prov["probe"]
    inputs["task"], prov["task"] = lambada(tok, args)
    with torch.device("meta"):
        net = AutoModelForCausalLM.from_config(config).eval()
    with ExitStack() as stack:
        weights = Weights(root, stack)
        embed = weights.get("model.embed_tokens.weight")
        hidden = {
            k: nn.functional.embedding(v[:, :-1].cuda(), embed).cpu()
            for k, v in inputs.items()
        }
        states = {m: hidden.copy() for m in args.methods}
        del hidden, embed
        layers = []
        start = cuda_clock()
        for i, layer in enumerate(net.model.layers):
            assert "Sdpa" in type(layer.self_attn).__name__
            layer.load_state_dict(
                {k: weights.get(f"model.layers.{i}." + k) for k in layer.state_dict()},
                assign=True,
            )
            layer.self_attn.rotary_emb = type(layer.self_attn.rotary_emb)(
                config.hidden_size // config.num_attention_heads,
                args.context,
                config.rope_theta,
                device=torch.device("cuda"),
            )
            values = linear_weights(layer)
            assert set(values) == set(sum(groups, []))
            base = {k: signed(w, args.bits) for k, w in values.items()}
            row = {
                "signed_grid_bits": sum(
                    w.numel() * (args.bits + 16 / 128) for w in values.values()
                ),
                "weights": sum(w.numel() for w in values.values()),
            }
            if not args.tag:
                row["bytes"] = sum(g.nbytes for g in base.values())
            for m, st in states.items():
                for k, w in values.items():
                    set_weight(layer, k, w)
                t = cuda_clock()
                torch.cuda.reset_peak_memory_stats()
                a = []
                if m == "awq":
                    from .extra_ptq import awq

                    assert m == args.methods[-1]
                    awq(layer, st["cal"], args)
                elif m == "rtn":
                    for k, g in base.items():
                        set_weight(layer, k, g.weight())
                elif m != "fp16":
                    a = fit(layer, values, base, st["cal"], m, args)
                row[m] = [
                    cuda_clock() - t,
                    torch.cuda.max_memory_allocated() / 2**20,
                    a,
                ]
                for k, v in st.items():
                    st[k] = step(layer, v, args.batch)[0]
            layers.append(row)
            net.model.layers[i] = nn.Identity()
            del layer, base, values, w
            print(name, i, round(cuda_clock() - start, 2), flush=True)
        net.model.norm.weight = nn.Parameter(
            weights.get("model.norm.weight"), requires_grad=False
        )
        head = weights.get(
            "model.embed_tokens.weight"
            if config.tie_word_embeddings
            else "lm_head.weight"
        )
        scores = evaluate(net, head, states, inputs)
        scores["task"] = {}
        for m, st in states.items():
            parts = [
                st["task"][j, a - 1 : b - 1] for j, (_, a, b) in enumerate(prov["task"])
            ]
            pred = torch.cat(
                [
                    nn.functional.linear(net.model.norm(h.cuda()), head)
                    .argmax(-1)
                    .cpu()
                    for h in torch.cat(parts).split(64)
                ]
            )
            matches = [
                int(torch.equal(p, inputs["task"][j, a:b]))
                for j, (p, (_, a, b)) in enumerate(
                    zip(pred.split(list(map(len, parts))), prov["task"])
                )
            ]
            scores["task"][m] = matches
            print(
                m,
                *[scores[k][m]["ppl"] for k in ["wiki", "stories"]],
                np.mean(matches),
                sum(row[m][0] for row in layers),
            )
        Path(
            f"data/validation/{name}-w{args.bits}-{args.seed}-{args.tag}.json"
            if args.tag
            else f"data/results/{name}-{args.seed}-{args.cal_windows}.json"
        ).write_text(
            json.dumps(
                dict(
                    model=META[name],
                    args=vars(args),
                    provenance=prov,
                    layers=layers,
                    heldout=scores,
                    gpu=torch.cuda.get_device_name(),
                    seconds=cuda_clock() - start,
                )
            )
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument(
        "--methods",
        nargs="+",
        default="fp16 rtn dense01 dense10 uniform global feature".split(),
    )
    for k, v in dict(
        tasks=384,
        context=128,
        cal_windows=16,
        samples=8,
        windows=64,
        batch=16,
        seed=17427,
        guard_windows=0,
    ).items():
        p.add_argument("--" + k, type=int, default=v)
    p.add_argument("--seeds", type=int, nargs="+")
    p.add_argument("--bits", type=int, choices=[3, 4], default=4)
    p.add_argument("--tag", default="")
    args = p.parse_args()
    if not args.tag and (args.bits != 4 or args.name == "tinytext"):
        p.error("Specify --tag")
    assert args.cal_windows % 4 == 0 and args.context % args.samples == 0
    check()
    if args.bits == 3:
        kernel = ct.CDLL(
            str(Path(__file__).resolve().parents[1] / ".cache/rptq3.so")
        ).launch
        kernel.restype = None
        w = torch.randn(128, 256, device="cuda").half()
        g = signed(w, 3)
        assert torch.equal(fast(w, torch.eye(256, device="cuda"), g).codes, g.codes)
    for seed in args.seeds or [args.seed]:
        args.seed = seed
        run(args.name, args)
