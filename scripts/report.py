"""Build figures, paired intervals and tables from raw measurements."""

from pathlib import Path
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

root = Path(__file__).resolve().parents[1] / "data"
out = root.parent / "paper"
out.mkdir(exist_ok=True, parents=True)
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
navy = "#162D46"
green = "#047B70"
orange = "#B84F24"
blue = "#315FB3"


def save(fig, n):
    for ext in ["pdf", "png"]:
        fig.savefig(
            out / (n + "." + ext), dpi=220, bbox_inches="tight", pad_inches=0.06
        )
    plt.close(fig)


def concept():
    fig, ax = plt.subplots(figsize=(12, 3))
    ax.set(xlim=(0, 12), ylim=(0, 3))
    ax.axis("off")
    for i, (title, caption) in enumerate(
        [
            ("Split sequences", "16 windows  /  128 positions"),
            ("Estimate reliability", "One coefficient per input group"),
            ("Shrink correlations", "Preserve the Gram diagonal"),
            ("Round in blocks", "INT4 + FP16 scale per 128"),
        ]
    ):
        x = 3 * i
        ax.add_patch(
            FancyBboxPatch(
                (x + 0.09, 0.2),
                2.68,
                2.6,
                boxstyle="round,pad=0.04,rounding_size=.12",
                fc="#F0F5FA",
                ec="none",
            )
        )
        ax.text(
            x + 0.25,
            2.46,
            str(i + 1) + "   " + title,
            weight="bold",
            color=navy,
            fontsize=10.5,
        )
        ax.text(x + 1.43, 0.43, caption, ha="center", color=navy, fontsize=8.5)
        if i < 3:
            ax.annotate(
                "",
                (x + 3.1, 1.46),
                (x + 2.75, 1.46),
                arrowprops=dict(arrowstyle="-|>", color=navy, lw=1.4),
            )
    for i, col in enumerate([blue, green, orange, "#73509B"]):
        for j in range(4):
            ax.add_patch(
                FancyBboxPatch(
                    (0.48 + j * 0.5, 1.91 - i * 0.34),
                    0.37,
                    0.18,
                    boxstyle="round,pad=.02",
                    fc=col,
                    ec="none",
                )
            )
    ax.text(
        4.44,
        1.77,
        r"$\lambda=\frac{\sum_i s_i}{\sum_i (s_i+v_i)}$",
        ha="center",
        va="center",
        color=green,
        fontsize=17,
    )
    ax.text(4.42, 1.02, "signal  /  (signal + noise)", ha="center", color=navy)
    for idx in range(2):
        for i in range(5):
            for j in range(5):
                ax.add_patch(
                    plt.Rectangle(
                        (6.25 + idx * 1.44 + 0.185 * j, 1.08 + 0.185 * (4 - i)),
                        0.174,
                        0.174,
                        color=blue if i == j else green,
                        alpha=1
                        if i == j
                        else (0.97 - 0.15 * abs(i - j)) * (0.35 if idx else 1),
                        lw=0,
                    )
                )
    ax.annotate(
        "", (7.65, 1.53), (7.22, 1.53), arrowprops=dict(arrowstyle="->", color=navy)
    )
    ax.text(10.43, 1.91, "Current      Future", ha="center", color=navy)
    for i in range(7):
        ax.add_patch(
            plt.Rectangle(
                (9.46 + i * 0.28, 1.33),
                0.245,
                0.38,
                color=orange if i < 2 else blue,
                lw=0,
            )
        )
    ax.text(
        10.43, 0.93, r"$K_R=I+Z_R D_R^{-1} Z_R^T$", ha="center", color=navy, fontsize=11
    )
    save(fig, "concept")


concept()
methods = {
    "fp16": "FP16",
    "rtn": "RTN",
    "dense01": "GPTQ 1%",
    "dense10": "GPTQ 10%",
    "uniform": "Fixed 0.8",
    "global": "Pooled",
    "feature": "Feature",
}


def metrics(r, m):
    h = r["heldout"]
    return [np.asarray(h[k][m]["nll_by_window"]) for k in ["wiki", "stories"]] + [
        np.array(h["task"][m])
    ]


def data(name):
    return [
        json.loads(p.read_text())
        for p in sorted((root / "results").glob(name + "-*-16.json"))
    ]


def summary():
    rng = np.random.default_rng(8761)
    rows = []
    diffs = []
    tex = []
    bench = []
    fig, axes = plt.subplots(2, 3, figsize=(11, 4.9), layout="constrained")
    for j, name in enumerate(["qwen05", "qwen15"]):
        runs = data(name)
        if not runs:
            return
        mod = ["0.5B", "1.5B"][j]
        for r in runs:
            for key in ["wiki", "stories", "task"]:
                assert runs[0]["provenance"][key] == r["provenance"][key]
        avg = {}
        for m, title in methods.items():
            rs = [r for r in runs if m in r["args"]["methods"]]
            if not rs:
                continue
            avg[m] = [np.mean(w, axis=0) for w in zip(*(metrics(r, m) for r in rs))]
            a, b, c = avg[m]
            times = [sum(idx[m][0] for idx in r["layers"]) for r in rs]
            mem = max(idx[m][1] for r in rs for idx in r["layers"])
            vals = [
                np.exp(a.mean()),
                np.exp(b.mean()),
                c.mean() * 100,
                np.median(times),
                mem,
            ]
            rows.append([mod, title, len(rs), *vals])
            tex.append(
                " & ".join(
                    [mod, title.replace("%", r"\%"), str(len(rs))]
                    + [
                        f"{v:.2f}" if i < 3 or len(rs) > 1 or m == "dense01" else "--"
                        for i, v in enumerate(vals)
                    ]
                )
                + r"\\"
            )
        for k, metric in enumerate(["WikiText-2", "TinyStories", "LAMBADA"]):
            ax = axes[j, k]
            ax.axvline(0, color=navy, lw=0.8)
            ax.set_title(mod + "   /   " + metric, color=navy, weight="bold")
            for ii, (m, ref, col) in enumerate(
                [
                    ("global", "dense10", green),
                    ("feature", "dense10", blue),
                    ("uniform", "dense10", orange),
                    ("global", "uniform", navy),
                ]
            ):
                d = avg[m][k] - avg[ref][k]

                def conv(x):
                    return 100 * (np.expm1(x) if k < 2 else x)

                change = conv(d.mean())
                lo, hi = np.percentile(
                    conv(d[rng.integers(0, len(d), (10000, len(d)))].mean(1)),
                    [2.5, 97.5],
                )
                diffs.append([mod, metric, m, ref, change, lo, hi])
                ax.plot([lo, hi], [ii, ii], color=col, lw=2)
                ax.scatter(change, ii, color=col, s=32)
            ax.set_yticks(
                range(4),
                [
                    "Pooled vs GPTQ 10%",
                    "Feature vs GPTQ 10%",
                    "Fixed vs GPTQ 10%",
                    "Pooled vs Fixed",
                ]
                if k == 0
                else [""] * 4,
            )
            ax.set_ylim(3.6, -0.6)
            ax.set_xlabel(
                "PPL change (%)   ← better" if k < 2 else "Accuracy (pp)   better →"
            )
            ax.grid(axis="x", alpha=0.2)
    save(fig, "intervals")
    for file, labels, table in [
        ("summary", "model method seeds wiki stories acc_pct fit_s peak_MiB", rows),
        ("paired", "model task arm control change lo hi", diffs),
    ]:
        with (root / (file + ".csv")).open("w") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(labels.split())
            writer.writerows(table)
    (out / "rows.tex").write_text("\n".join(tex))
    if (root / "solver.json").exists():
        for r in json.loads((root / "solver.json").read_text()):
            vals = [*np.median(r["dense"], 0), *np.median(r["token"], 0)]
            bench.append(
                " & ".join(
                    [str(r["shape"][1]), str(r["mismatch"])]
                    + [f"{x:.2f}" for x in vals]
                )
                + r"\\"
            )
        (out / "solver.tex").write_text("\n".join(bench))


summary()
