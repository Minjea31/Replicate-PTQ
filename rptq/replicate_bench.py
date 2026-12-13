"""Isolate solver effects on the same Qwen projection inputs and metric."""

from contextlib import ExitStack
import json
from pathlib import Path
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from .replicate_eval import (
    Weights,
    step,
    cuda_clock,
    where,
    fast,
    rtn,
    curvature_factors,
    inverse_upper,
    round_dual,
    dual_blocks,
)
from .inputs import corpus, sample_windows


@torch.inference_mode()
def main():
    root = where("qwen15")
    tok = AutoTokenizer.from_pretrained(root)
    x = sample_windows(corpus("validation"), tok, 24, 17427)[0][:16, :128]
    cfg = AutoConfig.from_pretrained(root)
    cfg._attn_implementation = "sdpa"
    with torch.device("meta"):
        layer = AutoModelForCausalLM.from_config(cfg).eval().model.layers[0]
    with ExitStack() as stack:
        weights = Weights(root, stack)
        states = torch.nn.functional.embedding(
            x.cuda(), weights.get("model.embed_tokens.weight")
        ).cpu()
        layer.load_state_dict(
            {k: weights.get("model.layers.0." + k) for k in layer.state_dict()},
            assign=True,
        )
        layer.self_attn.rotary_emb = type(layer.self_attn.rotary_emb)(
            cfg.hidden_size // cfg.num_attention_heads,
            128,
            cfg.rope_theta,
            device=torch.device("cuda"),
        )
    data = {}
    for k in ["self_attn.q_proj", "mlp.down_proj"]:
        layer.get_submodule(k).register_forward_pre_hook(
            lambda m, a, name=k: data.update(
                {name: a[0][:, 15::16].flatten(0, 1).contiguous()}
            )
        )
    step(layer, states, 16)
    rows = []
    for k, x in data.items():
        w = layer.get_submodule(k).weight
        grid = rtn(w)
        z, d, _ = curvature_factors(x, 4, "global")

        def compute(method):
            if method == "dense":
                h = z.T @ z
                h.diagonal().add_(d)
                return fast(w, inverse_upper(h), grid).codes
            return round_dual(w, grid, z, *dual_blocks(z, d, 128), solver=fast).codes

        a, b = compute("dense"), compute("token")
        row = dict(
            name=k,
            shape=list(w.shape),
            mismatch=int((a != b).sum()),
            dense=[],
            token=[],
        )
        for i in range(12):
            for m in ["dense", "token"] if i % 2 else ["token", "dense"]:
                t = cuda_clock()
                base = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                out = compute(m)
                row[m].append(
                    [
                        (cuda_clock() - t) * 1000,
                        (torch.cuda.max_memory_allocated() - base) / 2**20,
                    ]
                )
                del out
        print(k, row["mismatch"], flush=True)
        rows.append(row)
    Path("data/solver.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
