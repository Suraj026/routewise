"""Charts for the frozen benchmark and independent timed requests."""

from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

INK = "#142e46"
TEAL = "#007b72"
BLUE = "#355681"
RUST = "#b64622"
MUTED = "#50657b"
GRID = "#dae3e8"


def _figure(title, subtitle):
    fig = Figure(figsize=(10, 5.5), dpi=150, facecolor="white")
    fig.text(0.06, 0.90, title, color=INK, weight="bold", size=18)
    fig.text(0.06, 0.84, subtitle, color=MUTED, size=11)
    return fig


def _axis(fig, position):
    ax = fig.add_axes(position)
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=MUTED, length=0, pad=8)
    ax.set_axisbelow(True)
    return ax


def cost_quality(inputs, output):
    fig = _figure(
        "Accuracy retention and inference cost",
        "80 validation questions per cutoff    /    120 test questions at one frozen cutoff",
    )
    ax = _axis(fig, (0.115, 0.225, 0.825, 0.52))
    ax.grid(axis="y", color=GRID)
    ax.set(xlim=(-0.015, 0.775), ylim=(0.842, 1.026))
    ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.set_yticks([0.85, 0.90, 0.95, 1])
    ax.set_xlabel("Estimated inference cost reduction", color=INK, labelpad=8)
    ax.set_ylabel("Accuracy retained", color=INK, labelpad=9)
    ax.axhline(0.95, color=MUTED, lw=1, ls="--")
    ax.text(0.756, 0.955, "95% target", ha="right", color=MUTED, size=9)
    for name, label, color, marker in [
        ("ml", "Learned router · validation", TEAL, "o"),
        ("rule", "Word rule · validation", BLUE, "s"),
    ]:
        points = [p["metrics"] for p in inputs.validation_sweeps[name]]
        ax.plot(
            [float(m["cost_reduction"]) for m in points],
            [m["quality_retention"] for m in points],
            color=color,
            lw=1.7,
            ms=3.6,
            marker=marker,
            label=label,
        )
    m = inputs.test_point["metrics"]
    x, y = float(m["cost_reduction"]), m["quality_retention"]
    ax.scatter(
        x,
        y,
        s=105,
        zorder=4,
        marker="D",
        edgecolor="white",
        color=RUST,
        label="Learned router · test",
    )
    ax.annotate(
        f"{x:.2%} lower cost\n{y:.2%} retained",
        xy=(x, y),
        xytext=(0.29, 0.88),
        ha="center",
        color=RUST,
        weight="bold",
        size=10,
        arrowprops={"arrowstyle": "-", "color": RUST, "shrinkB": 8},
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.15),
        frameon=False,
        ncol=3,
        fontsize=9.5,
    )
    fig.text(
        0.06,
        0.045,
        f"Both axes use GPT-OSS 120B as the baseline. The learned cutoff was fixed at {inputs.test_point['cutoff']:.2f} before testing.",
        color=MUTED,
        size=10,
    )
    fig.savefig(output)


def routing(groups, output):
    fig = _figure(
        "Where the learned router sent each question",
        "Held-out prompts    /    Frozen policy    /    One selected model per question",
    )
    ax = _axis(fig, (0.18, 0.185, 0.76, 0.53))
    ax.set(xlim=(0, 1), ylim=(-0.55, 2.55))
    ax.set_xticks([])
    ax.set_yticks(
        [2, 1, 0], ["Overall", "MMLU", "GSM8K"], size=12, weight="bold", color=INK
    )
    for i, key in enumerate(("pooled", "mmlu", "gsm8k")):
        stats = groups[key]["strategies"]["ml"]
        n = stats["count"]
        small = round(n * stats["small_rate"])
        for count, start, color in ((small, 0, TEAL), (n - small, small, BLUE)):
            if count:
                ax.barh(2 - i, count / n, left=start / n, height=0.58, color=color)
                ax.text(
                    (start + count / 2) / n,
                    2 - i,
                    f"{count}  ·  {count / n:.0%}",
                    color="white",
                    ha="center",
                    va="center",
                    weight="bold",
                    size=10,
                )
    fig.text(0.18, 0.75, "●  Qwen3 235B", color=TEAL, weight="bold", size=11)
    fig.text(0.41, 0.75, "●  GPT-OSS 120B", color=BLUE, weight="bold", size=11)
    fig.text(
        0.06,
        0.07,
        "Numbers show requests and share of each row. The test contains 60 questions from each dataset.",
        color=MUTED,
        size=10,
    )
    fig.savefig(output)


def latency(probes, output):
    available = [
        (label, p)
        for label, p in probes.items()
        if p != "unavailable" and p["matched_pairs"]
    ]
    if not available:
        return
    fig = _figure(
        "Gateway latency on matched prompts",
        "Client wall time in seconds    /    Cache bypassed    /    Lower is faster",
    )
    labels = [
        f"{'AWS' if label == 'aws' else 'Local'}  ·  {p['matched_pairs']} pairs"
        for label, p in available
    ]
    limit = (
        max(
            p["latency"][s][key]
            for _, p in available
            for s in ("strong", "intelligent")
            for key in ("mean_ms", "p95_ms")
        )
        * 1.29
        / 1000
    )
    for j, (key, title) in enumerate(
        (("mean_ms", "Mean"), ("p95_ms", "95th percentile"))
    ):
        ax = _axis(fig, (0.205 + j * 0.40, 0.20, 0.345, 0.52))
        ax.set_title(title, loc="left", color=INK, weight="bold", size=12, pad=10)
        values = [
            p["latency"][s][key] / 1000
            for _, p in available
            for s in ("strong", "intelligent")
        ]
        ax.set(xlim=(0, limit), ylim=(len(labels) - 0.5, -0.5))
        ax.set_yticks(
            range(len(labels)), labels if j == 0 else [], weight="bold", color=INK
        )
        ax.set_xticks([])
        for i, value in enumerate(values):
            y = i // 2 + (-0.15 if i % 2 == 0 else 0.15)
            color = TEAL if i % 2 else BLUE
            ax.barh(y, value, height=0.24, color=color)
            ax.annotate(
                f"{value:.2f} s",
                (value, y),
                xytext=(5, 0),
                textcoords="offset points",
                va="center",
                color=color,
                weight="bold",
                size=10,
            )
    fig.text(0.06, 0.136, "●  Strong only", color=BLUE, weight="bold", size=11)
    fig.text(0.26, 0.136, "●  Learned router", color=TEAL, weight="bold", size=11)
    fig.text(
        0.06,
        0.058,
        "Each pair includes two successful requests for the same prompt. Small samples make P95 sensitive to outliers.",
        color=MUTED,
        size=10,
    )
    fig.savefig(output)


def plot_all(inputs, data, output):
    cost_quality(inputs, output / "cost-quality.png")
    routing(data["groups"], output / "routing.png")
    latency(inputs.probes, output / "latency.png")
