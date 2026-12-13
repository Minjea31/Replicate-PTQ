"""Cross-check evaluation identities and regenerate the validation supplement."""

import csv
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1] / "data"
out = root.parent / "paper"


def read(file):
    return json.loads((root / file).read_text())


def values(r, m):
    h = r["heldout"]
    return [np.array(h[k][m]["nll_by_window"]) for k in ("wiki", "stories")] + [
        np.array(h["task"][m])
    ]


def metrics(r, m):
    a, b, c = values(r, m)
    return [
        np.exp(a.mean()),
        np.exp(b.mean()),
        100 * c.mean(),
        sum(t[m][0] for t in r["layers"]),
        max(t[m][1] for t in r["layers"]),
    ]


def paired(rs, m, ref, rng):
    diffs = []
    for k in range(3):
        d = np.mean([values(r, m)[k] - values(r, ref)[k] for r in rs], axis=0)
        sampled = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
        vals = np.array([d.mean(), *np.percentile(sampled, [2.5, 97.5])])
        diffs.append(100 * (np.expm1(vals) if k < 2 else vals))
    return diffs


def budget(m, bits):
    return (
        bits
        + (
            32
            if m in ("dash", "hybrid", "affine10", "affine40")
            else 16 + bits
            if m == "awq"
            else 16
        )
        / 128
    )


def main():
    small = read("results/mistral-17427-16.json")
    tiny = read("validation/tinytext-w4-17427-family.json")
    repeat = read("validation/mistral-w4-20731-repeat.json")
    low = read("validation/qwen05-w3-17427-low.json")
    matched = [
        read(f"validation/qwen05-w3-{seed}-matched.json")
        for seed in [17427, 20731, 60913]
    ]
    extra = read("validation/qwen05-w4-17427-controls.json")
    first = read("results/qwen05-17427-16.json")
    assert first["provenance"] == extra["provenance"]
    assert matched[0]["provenance"] == low["provenance"]
    for m in ["dash", "hybrid"]:
        for a, b in zip(values(matched[0], m), values(low, m)):
            np.testing.assert_allclose(a, b, atol=1e-5)
    for r in matched:
        for k in ["wiki", "stories", "task"]:
            assert r["provenance"][k] == low["provenance"][k]
    all_runs = [
        ("TinyText", tiny),
        ("Mistral A", small),
        ("Mistral B", repeat),
        ("Qwen W3", low),
        ("Qwen W4", first),
        ("Qwen W4", extra),
    ] + [("Matched W3", r) for r in matched]
    with (root / "validation_summary.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            "experiment seed method windows tasks bits_per_weight wiki stories accuracy_pct fit_seconds peak_MiB".split()
        )
        for name, r in all_runs:
            args = r["args"]
            assert (
                len(r["layers"])
                == {"mistral": 32, "tinytext": 22, "qwen05": 24}[args["name"]]
            )
            for m in args["methods"]:
                a, b, c = values(r, m)
                assert len(a) == len(b) == args["windows"] and len(c) == args["tasks"]
                assert (
                    np.isfinite(a).all() and np.isfinite(b).all() and set(c) <= {0, 1}
                )
                w.writerow(
                    [
                        name,
                        args["seed"],
                        m,
                        len(a),
                        len(c),
                        budget(m, args.get("bits", 4)) if m != "fp16" else 16,
                        *metrics(r, m),
                    ]
                )
    titles = {
        "dense10": "GPTQ 10\\%",
        "global": "Pooled",
        "affine10": "D+GPTQ",
        "affine40": "D+Fixed",
        "dash": "D",
        "hybrid": "D+Pooled",
        "awq": "AWQ*",
        "uniform": "Fixed 0.8",
    }
    rows = []

    def table(label, rs, methods, bits):
        for method in methods:
            raw = np.array([metrics(r, method) for r in rs])
            vals = [
                *np.exp(np.log(raw[:, :2]).mean(0)),
                raw[:, 2].mean(),
                np.median(raw[:, 3]),
                max(raw[:, 4]),
            ]
            title = titles.get(method)
            if title is None:
                title = "Fixed " + str(int(method[5:]) / 100)
            rows.append(
                " & ".join(
                    [label, title, f"{budget(method, bits):.3f}"]
                    + [f"{v:.2f}" for v in vals]
                )
                + r"\\"
            )
        rows.append(r"\midrule")

    for label, r in [("TinyText", tiny), ("Mistral A", small), ("Mistral B", repeat)]:
        table(label, [r], ["dense10", "global"], 4)
    table("Qwen W4", [first], ["dense10", "global", "uniform"], 4)
    table("Qwen W4", [extra], extra["args"]["methods"], 4)
    table("Qwen W3", [low], ["dense10", "global"], 3)
    table("Qwen W3", matched, ["dash", "affine10", "affine40", "hybrid"], 3)
    (out / "validation_rows.tex").write_text("\n".join(rows[:-1]) + "\n")
    tests = [
        ("TinyText", [tiny], "global", "dense10"),
        ("Mistral A", [small], "global", "dense10"),
        ("Mistral B", [repeat], "global", "dense10"),
        ("W3 / pooled", [low], "global", "dense10"),
        ("W3 / vs affine GPTQ", matched, "hybrid", "affine10"),
        ("W3 / vs fixed 0.4", matched, "hybrid", "affine40"),
        ("W3 / vs diagonal", matched, "hybrid", "dash"),
    ]
    rng = np.random.default_rng(1919)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.35), layout="constrained")
    with (root / "validation_ci.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow("experiment method control metric change low high".split())
        for i, (name, rs, m, ref) in enumerate(tests):
            for j, (ax, nums) in enumerate(zip(axes, paired(rs, m, ref, rng))):
                change, lo, hi = nums
                w.writerow([name, m, ref, ["wiki", "stories", "accuracy"][j], *nums])
                color = "#047B70" if i < 3 else "#3858AE"
                ax.plot([lo, hi], [i, i], lw=2, color=color)
                ax.scatter(change, i, color=color)
    for j, ax in enumerate(axes):
        ax.axvline(0, lw=1, color="#808080")
        ax.set_title(
            ["WikiText-2 PPL (%)", "TinyStories PPL (%)", "LAMBADA (pp)"][j],
            weight="bold",
        )
        ax.set_yticks(
            range(len(tests)), [t[0] for t in tests] if j == 0 else [""] * len(tests)
        )
        ax.set_ylim(len(tests) - 0.45, -0.55)
        ax.set_xlabel("← lower is better" if j < 2 else "higher is better →")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=0.2)
    for ext in ("pdf", "png"):
        fig.savefig(out / ("validation." + ext), dpi=210, bbox_inches="tight")
    print("Matched W3 mean NLL converted to PPL, accuracy, median fitting time")
    for m in matched[0]["args"]["methods"]:
        data = np.array([metrics(r, m) for r in matched])
        print(
            m,
            np.exp(np.log(data[:, :2]).mean(0)),
            data[:, 2].mean(),
            np.median(data[:, 3]),
        )
    for m, t in read("decode.json")["ms_per_token"].items():
        assert len(t) == 12
        print(m, np.percentile(t, [50, 95]), 1000 / np.median(t))


if __name__ == "__main__":
    main()
