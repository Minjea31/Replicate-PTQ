"""Layer streaming, input selection and token-level evaluation."""

import json
import math
from time import perf_counter

import numpy as np
from safetensors import safe_open
import torch
from torch import nn
import torch.nn.functional as F

from .inputs import corpus, sample_windows, stories


class Weights:
    def __init__(self, root, stack):
        index = root / "model.safetensors.index.json"
        self.keys = (
            json.loads(index.read_text())["weight_map"] if index.exists() else None
        )
        files = set(self.keys.values()) if self.keys else {"model.safetensors"}
        self.files = {
            name: stack.enter_context(safe_open(root / name, framework="pt"))
            for name in files
        }

    def get(self, key):
        name = self.keys[key] if self.keys else "model.safetensors"
        return self.files[name].get_tensor(key).to(device="cuda", dtype=torch.float16)


def choose_inputs(tokenizer, args, seed):
    inputs, provenance = {}, {}
    source = corpus("validation")
    val, indices, sha = sample_windows(
        source, tokenizer, args.cal_windows + args.guard_windows + 8, seed
    )
    for key, start, end in (
        ("cal", 0, args.cal_windows),
        ("guard", args.cal_windows, len(val) - 8),
        ("probe", len(val) - 8, len(val)),
    ):
        ids, slots = val[start:end], indices[start:end]
        if not len(ids):
            continue
        inputs[key] = ids[:, : args.context + 1].contiguous()
        provenance[key] = {"windows": slots, "token_sha256": sha}
    for key, source, heldout_seed in (
        ("wiki", corpus("test"), 75131),
        ("stories", stories(), 37159),
    ):
        ids, slots, sha = sample_windows(source, tokenizer, args.windows, heldout_seed)
        inputs[key] = ids[:, : args.context + 1].contiguous()
        provenance[key] = {"windows": slots, "token_sha256": sha}
    return inputs, provenance


def step(layer, states, batch, take=None):
    outputs, features = [], []

    def grab(_, args):
        features.append(args[0][:, take].flatten(0, 1).detach())

    handle = layer.mlp.register_forward_pre_hook(grab) if take is not None else None
    positions = torch.arange(states.shape[1], device="cuda").unsqueeze(0)
    try:
        for group in states.split(batch):
            outputs.append(
                layer(group.cuda(), position_ids=positions, use_cache=False)[0].cpu()
            )
    finally:
        if handle is not None:
            handle.remove()
    return torch.cat(outputs), torch.cat(features) if features else None


def cuda_clock():
    torch.cuda.synchronize()
    return perf_counter()


def linear_weights(layer):
    return {
        name: submodule.weight
        for name, submodule in layer.named_modules()
        if isinstance(submodule, nn.Linear)
    }


def set_weight(layer, name, weight):
    layer.get_submodule(name).weight = nn.Parameter(weight, requires_grad=False)


def evaluate(backbone, output_weight, states, inputs):
    hpart = max(16, min(128, 8_000_000 // output_weight.shape[0]))
    output = {}
    for key in ("wiki", "stories"):
        seq = inputs[key].shape[1] - 1
        labels = inputs[key][:, 1:].reshape(-1)

        def losses(method):
            result = []
            hidden = states[method][key].flatten(0, 1)
            for h, target in zip(hidden.split(hpart), labels.split(hpart)):
                values = F.linear(backbone.model.norm(h.cuda()), output_weight).float()
                result.append(
                    F.cross_entropy(values, target.cuda(), reduction="none").cpu()
                )
            return torch.cat(result).reshape(-1, seq).mean(-1).double().tolist()

        output[key] = {}
        for method in states:
            nll = losses(method)
            output[key][method] = {
                "nll_by_window": nll,
                "ppl": math.exp(float(np.mean(nll))),
                "tokens": seq * len(nll),
            }
    return output
