from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter


def plot_curve(ml, rule, output):
    fig = Figure(figsize=(10, 5.8), dpi=160, facecolor="white")
    ax = fig.add_axes((0.1, 0.18, 0.85, 0.62))
    fig.text(
        0.1,
        0.91,
        "Cost and quality on validation questions",
        size=18,
        weight="bold",
        color="#152f46",
    )
    fig.text(
        0.1,
        0.85,
        f"RouteWise   /   {ml.best.metrics.count} paired questions   /   Each point is a routing cutoff",
        size=10,
        color="#526577",
    )
    ax.axhline(
        0.95,
        color="#506477",
        linestyle="--",
        linewidth=1.2,
        label="95% retention target",
    )
    for sweep, label, color, marker in [
        (rule, "Word count", "#ba5b16", "s"),
        (ml, "Logistic regression", "#006b85", "o"),
    ]:
        points = [
            p.metrics for p in sweep.points if p.metrics.cost_reduction is not None
        ]
        ax.plot(
            [float(p.cost_reduction) for p in points],
            [p.quality_retention for p in points],
            marker=marker,
            markersize=4,
            linewidth=1.3,
            alpha=0.85,
            color=color,
            label=f"{label}   ·   {sweep.best.cutoff if sweep.best.cutoff is not None else 'always strong'}",
        )
        best = sweep.best.metrics
        if best.cost_reduction is not None:
            ax.scatter(
                float(best.cost_reduction),
                best.quality_retention,
                s=55,
                marker=marker,
                color=color,
                edgecolor="white",
                linewidth=1.2,
                zorder=5,
            )
    ax.set_xlabel("Estimated cost reduction vs. GPT-OSS 120B", labelpad=9)
    ax.set_ylabel("Accuracy retained vs. GPT-OSS 120B", labelpad=9)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    ax.grid(color="#e2e9ed")
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7, colors="#405369")
    ax.legend(frameon=False, loc="lower left")
    fig.text(
        0.1,
        0.035,
        "Large markers show selected cutoffs. Costs use recorded tokens and Oregon reference prices.",
        size=9,
        color="#526577",
    )
    fig.savefig(output)
