"""Verify coverage, matching held-out sets and the serialized weight budget."""

from pathlib import Path
import json
import math
import numpy as np

root = Path(__file__).resolve().parents[1] / "data"
for model, n in [("qwen05", 24), ("qwen15", 28)]:
    ref = None
    for seed, count in [(17427, 16), (20731, 16), (60913, 16)] + (
        [(17427, 64)] if n == 24 else []
    ):
        r = json.loads((root / "results" / f"{model}-{seed}-{count}.json").read_text())
        assert len(r["layers"]) == n
        assert all(lay["bytes"] * 8 == 4.125 * lay["weights"] for lay in r["layers"])
        p = r["provenance"]
        assert len(set(p["cal"]["windows"])) == count
        assert len(set(t[0] for t in p["task"])) == 384
        key = [p[k] for k in ("wiki", "stories", "task")]
        if ref is None:
            ref = key
        assert key == ref
        for m in r["args"]["methods"]:
            h = r["heldout"]
            assert len(h["task"][m]) == 384 and set(h["task"][m]) == {0, 1}
            for c in ["wiki", "stories"]:
                z = h[c][m]
                assert z["tokens"] == 8192 and len(z["nll_by_window"]) == 64
                assert math.isclose(math.exp(np.mean(z["nll_by_window"])), z["ppl"])
            if m in ["global", "feature"]:
                assert all(0 <= a <= 1 for lay in r["layers"] for a in lay[m][2])
        print(model, seed, count, "OK")
for row in json.loads((root / "solver.json").read_text()):
    assert len(row["dense"]) == len(row["token"]) == 12
    print(row["name"], row["mismatch"], "different codes out of", np.prod(row["shape"]))
