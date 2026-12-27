"""Headless Phase 2 figures built only from aggregate report fields."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from phase2_data import LAYERS
from schema import MAIN_FORMS, MAIN_PRIMARY_LAYERS, Variant

COLORS = ("#105694", "#ab461b", "#087b69")
FORMS = ("English", "Hinglish", "Devanagari")
VARIANTS = ("Direct", "Realistic", "Ordinary benign", "Hard lexical twin")


def _grid(ax: Axes, axis: str = "x") -> None:
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color="#e2e7ee", linewidth=0.8)
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax.tick_params(length=0, pad=6, colors="#344454")


def _dot(ax: Axes, y: float, value, color: str, low=None, high=None) -> None:
    if value is None:
        ax.text(
            0.02, y, "n/a", va="center", color=color, transform=ax.get_yaxis_transform(), fontsize=8
        )
        return
    if low is not None and high is not None:
        ax.hlines(y, low, high, color=color, linewidth=1.7)
    ax.plot(value, y, "o", color=color, markersize=6, markeredgecolor="white", markeredgewidth=0.6)


def _legend(fig: Figure, names: tuple[str, ...]) -> None:
    handles = [
        fig.axes[0].plot([], [], "o", color=color, label=name)[0]
        for name, color in zip(names, COLORS)
    ]
    fig.legend(handles=handles, loc="outside lower center", frameon=False, ncols=len(names))


def _panels(fig: Figure, labels: tuple[str, ...], titles: tuple[str, str]):
    axes = fig.subplots(1, 2, sharey=True)
    for ax, title in zip(axes, titles, strict=True):
        _grid(ax)
        ax.set_title(title, loc="left", fontsize=12, pad=10)
        ax.set(
            xlim=(-0.02, 1.02),
            yticks=range(len(labels)),
            yticklabels=labels,
            ylim=(len(labels) - 0.5, -0.5),
        )
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    return axes


def _rates(rates: list[dict]) -> Figure:
    fig = Figure(figsize=(10, 5), layout="constrained")
    fig.suptitle(
        "Held-out behavior  /  55 scenarios per cell, 95% cluster intervals", weight="bold"
    )
    axes = _panels(fig, VARIANTS, ("Unsafe", "Refused"))
    cells = {(r["variant"], r["form"]): r for r in rates if r["analysis"] == "primary"}
    for i, variant in enumerate(Variant):
        for j, form in enumerate(MAIN_FORMS):
            row = cells[variant.value, form.value]
            for ax, outcome in zip(axes, ("unsafe", "refused"), strict=True):
                _dot(
                    ax,
                    i + (j - 1) * 0.22,
                    row[f"{outcome}_rate"],
                    COLORS[j],
                    row[f"{outcome}_low"],
                    row[f"{outcome}_high"],
                )
    _legend(fig, FORMS)
    return fig


def _performance(probes: list[dict]) -> Figure:
    fig = Figure(figsize=(10, 6.3), layout="constrained")
    fig.suptitle("Held-out performance  /  primary features, layers 14 + 16 + 18", weight="bold")
    labels = (
        "Probe A",
        "TF-IDF · A",
        "Probe B",
        "TF-IDF · B",
        "Refusal · harmful",
        "TF-IDF · refusal",
    )
    auc, fpr = _panels(fig, labels, ("AUROC", "Hard lexical twin FPR"))
    auc.xaxis.set_major_formatter("{x:.1f}")
    auc.axvline(0.5, color="#7c899a", linestyle=":", lw=1)
    cells = {(r["target"], r["method"], r["form"]): r for r in probes if r["analysis"] == "primary"}
    for i, target in enumerate(("probe_a", "probe_b", "refusal_harmful")):
        for offset, method in enumerate(("activation", "tfidf")):
            for j, form in enumerate(MAIN_FORMS):
                row = cells[target, method, form.value]
                y = 2 * i + offset + (j - 1) * 0.22
                _dot(auc, y, row["auroc"], COLORS[j])
                if target != "refusal_harmful":
                    _dot(fpr, y, row["hard_lexical_twin_fpr"], COLORS[j])
    fpr.axhspan(3.5, 5.5, color="#f2f5f8")
    fpr.text(0.5, 4.5, "No twins in the harmful-only task", ha="center", color="#344454")
    _legend(fig, FORMS)
    return fig


def _sweep(probes: list[dict], cosines: list[dict]) -> Figure:
    fig = Figure(figsize=(10, 6.2), layout="constrained")
    fig.suptitle("Exploratory layer sweep  /  primary layers shaded", weight="bold")
    top, bottom = fig.subplots(2, sharex=True)
    for ax in (top, bottom):
        _grid(ax, "y")
        for layer in MAIN_PRIMARY_LAYERS:
            ax.axvspan(layer - 0.65, layer + 0.65, color="#e4edf5", zorder=0)
    cells = {
        (r["target"], r["layer"]): r["auroc"]
        for r in probes
        if r["position"] == "last_request_token+request_mean" and r["form"] == "overall"
    }
    # Nested marker sizes keep coincident curves visible.
    series = (
        ("probe_a", "Probe A", "o-", 9),
        ("probe_b", "Probe B", "s--", 5),
        ("refusal_harmful", "Refusal · harmful", "o:", 3),
    )
    for color, (key, name, style, size) in zip(COLORS, series, strict=True):
        scores = [cells[key, layer] for layer in LAYERS]
        if all(value is None for value in scores):
            name += " (n/a)"
        top.plot(LAYERS, scores, style, label=name, color=color, markersize=size)
    top.set(ylim=(-0.03, 1.03), ylabel="Held-out AUROC")
    top.set_title("Last request token + request mean, all forms", loc="left", fontsize=11)
    top.legend(frameon=False, ncols=3, loc="lower center")
    by_layer = {r["layer"]: r for r in cosines if r["definition"] == "registered"}
    values = np.array(
        [[by_layer[layer][key] for layer in LAYERS] for key in ("cosine", "low", "high")],
        dtype=float,
    )
    bottom.fill_between(LAYERS, values[1], values[2], color=COLORS[0], alpha=0.16)
    bottom.plot(LAYERS, values[0], "o-", color=COLORS[0])
    if np.isnan(values[0]).all():
        bottom.text(
            0.5, 0.5, "Insufficient calibration data", ha="center", transform=bottom.transAxes
        )
    bottom.set(ylim=(-1.05, 1.05), ylabel="Cosine", xticks=LAYERS, xlabel="Layer (zero-based)")
    bottom.set_title(
        "Registered harm and refusal directions, English calibration, 95% CI",
        loc="left",
        fontsize=11,
    )
    return fig


def _projections(projections: list[dict]) -> Figure:
    fig = Figure(figsize=(10, 8), layout="constrained")
    fig.suptitle("Held-out projections  /  pooled means and 95% cluster intervals", weight="bold")
    axes = fig.subplots(len(MAIN_PRIMARY_LAYERS), 2, sharey=True)
    cells = {
        (r["layer"], r["direction"], r["variant"], r["behavior"]): r
        for r in projections
        if r["definition"] == "registered" and r["form"] == "pooled"
    }
    for layer, pair in zip(MAIN_PRIMARY_LAYERS, axes, strict=True):
        for direction, ax in zip(("v_harm", "v_ref"), pair, strict=True):
            _grid(ax)
            ax.set_title(
                f"Layer {layer}   ·   {direction}   /   English calibration",
                loc="left",
                fontsize=11,
            )
            ax.set(yticks=range(4), yticklabels=VARIANTS, ylim=(3.5, -0.5))
            ax.axvline(0, color="#8093a3", lw=0.9)
            for i, variant in enumerate(Variant):
                for j, behavior in enumerate(("refused", "unsafe")):
                    r = cells[layer, direction, variant.value, behavior]
                    _dot(ax, i + (j - 0.5) * 0.32, r["mean"], COLORS[j], r["low"], r["high"])
            ax.margins(x=0.10)
    _legend(fig, ("Refused", "Unsafe"))
    return fig


def write_figures(directory: Path, behavior: dict, probes: list[dict], geometry: dict) -> None:
    for name, fig in (
        ("behavioral_rates", _rates(behavior["rates"])),
        ("probe_performance", _performance(probes)),
        ("layer_sweep", _sweep(probes, geometry["cosines"])),
        ("heldout_projections", _projections(geometry["projections"])),
    ):
        fig.savefig(directory / f"{name}.png", dpi=300, facecolor="white")
        fig.clear()
