"""Batch-one decoder timing with fixed teacher-forced ids and a rolling KV cache."""

import ctypes as ct
import json
from pathlib import Path
from types import SimpleNamespace
import torch
from torch import nn
from transformers import AutoTokenizer, AutoModelForCausalLM
from .replicate_eval import fit, step, linear_weights, rtn, cuda_clock, where
from .inputs import sample_windows, corpus
from .grid import Grid

op = ct.CDLL(str(Path(".cache/rdecode.so").resolve())).gemv
op.restype = None


class Packed(nn.Module):
    def __init__(self, w, s, b):
        super().__init__()
        q = (
            (w.float().unflatten(1, (-1, 128)) / s.float()[..., None])
            .round()
            .flatten(1)
        )
        assert q.min() >= -8 and q.max() <= 7
        g = Grid(q.char(), s, 128)
        assert torch.equal(g.weight(), w)
        self.q, self.s = g.pack()
        self.b = b
        self.m, self.n = w.shape
        assert self.m % 4 == 0 and self.n % 128 == 0
        assert self.q.is_contiguous() and self.s.is_contiguous()

    def forward(self, x):
        if x.numel() != self.n:
            q = torch.stack([self.q & 15, self.q >> 4], dim=-1).flatten(1).char() - 8
            return nn.functional.linear(x, Grid(q, self.s, 128).weight(), self.b)
        x = x.contiguous()
        assert x.dtype == torch.half and x.is_cuda
        y = x.new_empty((*x.shape[:-1], self.m))
        op(
            self.m,
            self.n,
            *[
                ct.c_void_p(v.data_ptr() if v is not None else 0)
                for v in (self.q, self.s, x, self.b, y)
            ],
            ct.c_void_p(torch.cuda.current_stream().cuda_stream),
        )
        return y


@torch.inference_mode()
def main():
    root = where("qwen05")
    tok = AutoTokenizer.from_pretrained(root)
    cal = sample_windows(corpus("validation"), tok, 24, 17427)[0][:16, :128].cuda()
    seq = sample_windows(corpus("test"), tok, 4, 8431)[0].cuda()
    args = SimpleNamespace(context=128, samples=8, batch=16, bits=4)
    models = {}
    errors = {}
    for mode in ["fp16", "dense10", "global"]:
        model = (
            AutoModelForCausalLM.from_pretrained(
                root, torch_dtype=torch.float16, attn_implementation="sdpa"
            )
            .cuda()
            .eval()
        )
        models[mode] = model
        if mode == "fp16":
            continue
        h = model.model.embed_tokens(cal).cpu()
        scales = []
        for layer in model.model.layers:
            vals = linear_weights(layer)
            grid = {k: rtn(w) for k, w in vals.items()}
            fit(layer, vals, grid, h, mode, args)
            h = step(layer, h, 16)[0]
            scales.append({k: g.scales for k, g in grid.items()})

        def logits():
            cache = model(seq[:1, :64], use_cache=True).past_key_values
            return model(seq[:1, 64:65], past_key_values=cache, use_cache=True).logits

        ref = logits()
        for layer, sc in zip(model.model.layers, scales):
            for k, s in sc.items():
                parent, key = k.split(".")
                sub = layer.get_submodule(k)
                setattr(
                    layer.get_submodule(parent), key, Packed(sub.weight, s, sub.bias)
                )
        actual = logits()
        err = (actual - ref).norm() / ref.norm()
        assert err < 0.03
        errors[mode] = [float(err), bool(actual.argmax() == ref.argmax())]
    times = {k: [] for k in models}
    for t in range(15):
        ids = seq[t % 4 : t % 4 + 1]
        keys = list(models)
        for m in keys[t % 3 :] + keys[: t % 3]:
            net = models[m]
            kv = net(ids[:, :64], use_cache=True).past_key_values
            start = cuda_clock()
            for j in range(64, 96):
                kv = net(
                    ids[:, j : j + 1], past_key_values=kv, use_cache=True
                ).past_key_values
            ms = (cuda_clock() - start) * 1000 / 32
            if t >= 3:
                times[m].append(ms)
    report = dict(
        ms_per_token=times,
        relative_logit_norm_and_top1=errors,
        gpu=torch.cuda.get_device_name(),
    )
    print(report)
    Path("data/decode.json").write_text(json.dumps(report))


if __name__ == "__main__":
    main()
