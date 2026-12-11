"""Plot auditable HERD pilot artifacts; no simulator, GPU, or inferred paper data.

Usage from the enclosing EvoGym project:
  ./run.sh herd_reproduction/plot_results.py --suite PATH --report-dir PATH

All figures are vector PDFs plus 300-dpi PNGs. Missing mean evaluations stay
missing, deterministic repeats never become seed confidence intervals, and
planned budgets are labeled separately from completed measurements.
"""
from __future__ import annotations

import os
import sys
if not sys.flags.no_user_site:
    os.environ["PYTHONNOUSERSITE"] = "1"
    os.execv(sys.executable, [sys.executable, "-s", *sys.argv])

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MaxNLocator, ScalarFormatter
import numpy as np


BASE = Path(__file__).resolve().parent
METHODS = ("herd", "wo_c2f")
NAMES = {"herd": "HERD", "wo_c2f": "HERD w/o C2F"}
COLORS = {"herd": "#0072B2", "wo_c2f": "#D55E00"}
MARKERS = {"herd": "o", "wo_c2f": "s"}
MATERIALS = ("#FFFFFF", "#999999", "#009E73", "#E69F00", "#0072B2")
MATERIAL_NAMES = ("Empty", "Rigid", "Soft", "Horizontal", "Vertical")


def style() -> None:
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 9, "axes.labelsize": 9,
        "axes.titlesize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 8, "legend.frameon": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "text.usetex": False,
        "figure.dpi": 150, "savefig.dpi": 300,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": .18, "grid.linewidth": .5,
        "lines.linewidth": 1.35, "lines.markersize": 3.5,
        "axes.axisbelow": True, "figure.constrained_layout.use": True,
    })


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def numeric(value) -> float:
    if value is None or str(value).strip().lower() in ("", "none", "nan", "null"):
        return float("nan")
    return float(value)


def truth(value) -> bool:
    if isinstance(value, bool):
        return value
    if str(value).lower() in ("true", "1"):
        return True
    if str(value).lower() in ("false", "0"):
        return False
    raise ValueError(f"Missing or unrecognized boolean: {value!r}")


@dataclass
class Run:
    method: str
    directory: Path
    summary: dict
    config: dict
    rows: list[dict]

    def column(self, name: str) -> np.ndarray:
        if not self.rows or name not in self.rows[0]:
            raise ValueError(f"{self.directory}/iterations.csv lacks {name}")
        return np.asarray([numeric(row[name]) for row in self.rows], dtype=float)

    @property
    def steps(self) -> np.ndarray:
        return self.column("training_steps")


class Artifacts:
    def __init__(self, suite: Path, report_dir: Path):
        self.suite = suite.resolve()
        self.destination = report_dir.resolve() / "figures"
        self.destination.mkdir(parents=True, exist_ok=True)
        self.sources: set[Path] = set()
        self.notes: list[str] = []
        self.figure_data: dict = {}

    def use(self, path: Path) -> Path:
        if not path.is_file():
            raise FileNotFoundError(path)
        self.sources.add(path.resolve())
        return path

    def json(self, path: Path):
        return read_json(self.use(path))

    def save(self, fig, name: str) -> None:
        fig.savefig(self.destination / f"{name}.pdf", bbox_inches="tight", pad_inches=.035)
        fig.savefig(self.destination / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=.035)
        plt.close(fig)

    def load_runs(self) -> list[Run]:
        suite_summary = self.json(self.suite / "suite_summary.json")
        if suite_summary.get("status") != "complete":
            raise ValueError("Only a completed suite can generate report figures")
        entries = {run["method"]: run for run in suite_summary["runs"]}
        runs = []
        for method in METHODS:
            if method not in entries:
                raise ValueError(f"Suite lacks completed method {method}")
            directory = self.suite / method
            summary = self.json(directory / "summary.json")
            config = self.json(directory / "config.json")
            with self.use(directory / "iterations.csv").open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            run = Run(method, directory, summary, config, rows)
            if not rows or np.any(~np.isfinite(run.steps)) or np.any(np.diff(run.steps) <= 0):
                raise ValueError(f"Invalid cumulative training steps in {directory}")
            if int(run.steps[-1]) != int(summary["training_steps"]):
                raise ValueError(f"CSV/summary training counts differ in {directory}")
            if summary["task"] != config["task"] or summary["method"] != method:
                raise ValueError(f"Inconsistent run identity in {directory}")
            for row, reward in zip(rows, run.column("mean_design_return")):
                if not truth(row["cem_mean_valid"]) and np.isfinite(reward):
                    raise ValueError("An invalid CEM mean has a numerical reward")
            runs.append(run)
        if len({run.summary["task"] for run in runs}) != 1:
            raise ValueError("Methods must use the same task")
        if len({run.summary["training_steps"] for run in runs}) != 1:
            raise ValueError("Report comparison requires matched training budgets")
        if len({run.summary["seed"] for run in runs}) != 1:
            raise ValueError("Pilot method runs must use the recorded common seed")
        self.figure_data["task"] = runs[0].summary["task"]
        self.figure_data["seed"] = runs[0].summary["seed"]
        self.figure_data["suite"] = str(self.suite)
        return runs


def panel(ax, letter: str, label: str) -> None:
    ax.text(0, 1.035, f"({letter}) {label}", transform=ax.transAxes,
            ha="left", va="bottom", fontsize=9)


def step_axis(ax) -> None:
    ax.set_xlabel("Cumulative training transitions")
    ax.ticklabel_format(axis="x", style="sci", scilimits=(3, 4), useMathText=True)
    ax.xaxis.set_major_locator(MaxNLocator(4))


def plot_returns(artifacts: Artifacts, runs: list[Run]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(6.7, 2.85), sharey=True)
    panel(axes[0], "a", "Exact decoded CEM mean")
    panel(axes[1], "b", "Population and selected validation")
    any_missing = False
    stored = {}
    for run in runs:
        color, marker = COLORS[run.method], MARKERS[run.method]
        mean = run.column("mean_design_return")
        population = run.column("best_population_return")
        selected = run.column("best_observed_return")
        axes[0].plot(run.steps, mean, color=color, marker=marker, label=NAMES[run.method])
        missing = ~np.isfinite(mean)
        if missing.any():
            # A rug at an axis coordinate, NOT a reward value or zero imputation.
            axes[0].plot(run.steps[missing], np.full(missing.sum(), .035),
                         transform=axes[0].get_xaxis_transform(), linestyle="none",
                         marker="x", markersize=5, color=color, clip_on=False)
            any_missing = True
        axes[1].plot(run.steps, population, color=color, marker=marker, linestyle="--")
        axes[1].plot(run.steps, selected, color=color, linestyle=":", alpha=.8, linewidth=1)
        final_best = numeric(run.summary["best_checkpoint_evaluation"]["mean_return"])
        axes[1].plot(run.steps[-1], final_best, marker="D", markerfacecolor="white",
                     markeredgecolor=color, linestyle="none", markersize=5, zorder=5)
        stored[run.method] = {
            "training_steps": run.steps, "mean_design_return": mean,
            "mean_missing": missing, "best_population_return": population,
            "best_observed_validation_return": selected,
            "loaded_best_checkpoint_return": final_best,
        }
    axes[0].set_ylabel("Raw episode return")
    for ax in axes:
        step_axis(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    if any_missing:
        handles.append(Line2D([], [], linestyle="none", marker="x", color="black", markersize=5))
        labels.append("Invalid/missing mean (bottom rug)")
    axes[0].legend(handles, labels, loc="best", fontsize=8)
    axes[1].legend(handles=[
        Line2D([], [], color="#444444", linestyle="--", label="Best prefix-fitness candidate"),
        Line2D([], [], color="#444444", linestyle=":", label="Best observed validation (selected)"),
        Line2D([], [], color="#444444", marker="D", markerfacecolor="white",
               linestyle="none", label="Loaded best checkpoint"),
    ], loc="best", fontsize=8)
    artifacts.figure_data["pilot_returns"] = stored
    artifacts.notes.append("Returns have no confidence band: there is one independently trained seed. Dotted validation and best-checkpoint markers have selection bias.")
    artifacts.save(fig, "pilot_returns")


def plot_diagnostics(artifacts: Artifacts, runs: list[Run]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(6.7, 4.45))
    herd, flat = runs
    panel(axes[0, 0], "a", "HERD: two-dimensional mean")
    axes[0, 0].plot(herd.steps, herd.column("cem_mean_norm_tangent"), color=COLORS["herd"],
                    marker="o", label=r"Tangent $\|\mu\|$")
    axes[0, 0].plot(herd.steps, herd.column("cem_mean_norm_disk"), color="#009E73",
                    marker="^", linestyle="--", label=r"Disk $\|\exp_0(\mu)\|$")
    axes[0, 0].set_ylabel("Euclidean norm of indicated vector")
    axes[0, 0].legend(loc="best", fontsize=8)
    panel(axes[0, 1], "b", "Flat CEM: 125-dimensional scores")
    if np.isfinite(flat.column("cem_mean_norm_disk")).any():
        raise ValueError("Flat CEM must not report a fabricated disk norm")
    axes[0, 1].plot(flat.steps, flat.column("cem_mean_norm_tangent"), color=COLORS["wo_c2f"],
                    marker="s", label=r"125-D score $\|\mu\|$")
    axes[0, 1].set_ylabel("Score-vector norm (different dimension)")
    axes[0, 1].legend(loc="best", fontsize=8)
    panel(axes[1, 0], "c", "Decoded mean: design and active groups")
    panel(axes[1, 1], "d", "Actuator groups and physical pieces")
    metrics = {}
    for run in runs:
        color = COLORS[run.method]
        groups = run.column("group_count")
        active = run.column("active_group_count")
        actuators = run.column("actuator_group_count")
        pieces = run.column("physical_connected_components")
        axes[1, 0].step(run.steps, groups, where="mid", color=color, marker=MARKERS[run.method])
        axes[1, 0].step(run.steps, active, where="mid", color=color, linestyle="--", alpha=.8)
        axes[1, 1].step(run.steps, actuators, where="mid", color=color, marker=MARKERS[run.method])
        axes[1, 1].step(run.steps, pieces, where="mid", color=color, linestyle=":", linewidth=1.8)
        metrics[run.method] = {
            "training_steps": run.steps,
            "cem_mean_norm_tangent": run.column("cem_mean_norm_tangent"),
            "cem_mean_norm_disk": run.column("cem_mean_norm_disk"),
            "group_count": groups, "active_group_count": active,
            "actuator_group_count": actuators, "physical_connected_components": pieces,
        }
    for ax in axes.ravel():
        step_axis(ax)
    for ax in axes[1]:
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_ylabel("Count (not interchangeable meanings)")
    axes[1, 0].legend(handles=[
        Line2D([], [], color=COLORS[m], marker=MARKERS[m], label=NAMES[m]) for m in METHODS
    ] + [Line2D([], [], color="#444444", linestyle="-", label="All design groups"),
         Line2D([], [], color="#444444", linestyle="--", label="Occupied groups")],
        loc="best", fontsize=8, ncol=2)
    axes[1, 1].legend(handles=[
        Line2D([], [], color=COLORS[m], marker=MARKERS[m], label=NAMES[m]) for m in METHODS
    ] + [Line2D([], [], color="#444444", linestyle="-", label="Actuating groups"),
         Line2D([], [], color="#444444", linestyle=":", label="Physical pieces")],
        loc="best", fontsize=8, ncol=2)
    artifacts.figure_data["pilot_diagnostics"] = metrics
    artifacts.notes.append("Design diagnostics describe the exact decoded mean, including invalid flat means. Physical pieces are distinct from design groups; a valid occupied robot has one connected piece.")
    artifacts.save(fig, "pilot_diagnostics")


def hyperbolic_radius(radius: float, curvature: float) -> float:
    if not 0 <= radius < 1:
        raise ValueError(f"Normalized disk radius must lie in [0,1), got {radius}")
    return float(2 * np.arctanh(radius) / np.sqrt(curvature))


def plot_hierarchy(artifacts: Artifacts) -> None:
    audit = artifacts.json(BASE / "sources" / "geometry_diagnostics.json")
    run = artifacts.json(artifacts.suite / "hierarchy_diagnostics.json")
    source = next(scan for scan in audit["tau_scan"] if np.isclose(scan["tau"], 1.2))
    source_size = audit["actual_size"]
    selected_size = run["actual_size"]
    curvature = float(run["metadata"]["curvature"])
    selected_tau = float(run["metadata"]["tau"])
    labels = [f"Source scale $\\tau=1.2$\n$N={source_size:,}$",
              f"Suite scale $\\tau={selected_tau:g}$\n$N={selected_size:,}$"]
    ranges = [source["normalized_radius_by_group_count"], run["normalized_radius_by_group_count"]]
    colors = ["#0072B2", "#D55E00"]
    fig, axes = plt.subplots(1, 3, figsize=(6.7, 2.9), gridspec_kw={"width_ratios": [1.35, 1, 1]})
    panel(axes[0], "a", "Node radial ranges")
    keys = sorted({int(key) for statistics in ranges for key in statistics})
    pos = {key: i for i, key in enumerate(keys)}
    transformed = []
    for series, statistics in enumerate(ranges):
        coordinates, low, high = [], [], []
        for key in keys:
            if str(key) not in statistics:
                continue
            entry = statistics[str(key)]
            coordinates.append(pos[key] + (series - .5) * .18)
            low.append(hyperbolic_radius(entry["min"], curvature))
            high.append(hyperbolic_radius(entry["max"], curvature))
        low, high = np.asarray(low), np.asarray(high)
        midpoint = (low + high) / 2
        axes[0].errorbar(coordinates, midpoint, yerr=np.stack((midpoint-low, high-midpoint)),
                         fmt="none", capsize=3, elinewidth=1.5, color=colors[series])
        transformed.append({"groups": [keys[int(round(x))] for x in coordinates],
                            "minimum_hyperbolic_radius": low, "maximum_hyperbolic_radius": high})
    axes[0].set_xticks(range(len(keys)), keys)
    axes[0].set(xlabel="Design-group count", ylabel=r"Origin distance $2\,\mathrm{atanh}(r)$")
    axes[0].legend(handles=[Line2D([], [], color=colors[i], label=labels[i].replace("\n", ", "))
                            for i in range(2)], loc="upper left", fontsize=8)
    panel(axes[1], "b", "Inward edges and origin")
    inward = np.asarray([source["radially_inward_edge_fraction"], run["radially_inward_edge_fraction"]]) * 100
    origin = [source["origin_decoded_group_count"], run["origin_decoded_stats"]["group_count"]]
    axes[1].bar(range(2), inward, color=colors, width=.6)
    axes[1].set_xticks(range(2), [r"$\tau=1.2$", f"$\\tau={selected_tau:g}$"])
    axes[1].set(xlabel="Embedding scale", ylabel="Radially inward edges (%)")
    top = max(10., float(inward.max()) * 1.4)
    axes[1].set_ylim(0, top)
    for i in range(2):
        axes[1].text(i, inward[i]+.025*top, f"{inward[i]:.1f}%\norigin: {origin[i]} groups",
                      ha="center", va="bottom", fontsize=8)
    panel(axes[2], "c", "Float64 boundary margin")
    margins = [source["min_float64_disk_margin"],
               1 - max(entry["max"] for entry in ranges[1].values())]
    if min(margins) <= 0:
        raise ValueError("A hierarchy node reaches or exceeds the disk boundary")
    axes[2].bar(range(2), margins, color=colors, width=.6)
    axes[2].set_yscale("log")
    axes[2].set_xticks(range(2), [r"$\tau=1.2$", f"$\\tau={selected_tau:g}$"])
    axes[2].set(xlabel="Embedding scale", ylabel=r"Minimum $1-r$ (log scale)")
    axes[2].set_ylim(min(margins)/5, max(margins)*10)
    for i, value in enumerate(margins):
        axes[2].text(i, value*1.3, f"{value:.2e}", ha="center", va="bottom", fontsize=8)
    artifacts.figure_data["hierarchy"] = {
        "source_tree_nodes": source_size, "suite_tree_nodes": selected_size,
        "source_scale": 1.2, "suite_scale": selected_tau, "origin_group_counts": origin,
        "inward_edge_percent": inward, "minimum_boundary_margin": margins,
        "radial_ranges": transformed,
    }
    artifacts.notes.append("Hierarchy intervals are node minima/maxima, not confidence intervals or distances of a mean-radius node. Different source/suite N are explicitly labeled (not interchangeable in smoke plots).")
    artifacts.save(fig, "hierarchy")


def valid_body(body: np.ndarray) -> bool:
    if body.shape != (5, 5) or not np.isin(body, np.arange(5)).all():
        return False
    if not np.any((body == 3) | (body == 4)):
        return False
    occupied = {tuple(index) for index in np.argwhere(body != 0)}
    if not occupied:
        return False
    remaining = occupied.copy()
    stack = [remaining.pop()]
    while stack:
        row, col = stack.pop()
        for neighbour in ((row-1,col),(row+1,col),(row,col-1),(row,col+1)):
            if neighbour in remaining:
                remaining.remove(neighbour)
                stack.append(neighbour)
    return not remaining


def draw_body(ax, body: np.ndarray, groups: np.ndarray) -> None:
    if body.shape != (5, 5) or groups.shape != body.shape:
        raise ValueError("Morphology plots require recorded 5x5 body and group arrays")
    if not np.isin(body, np.arange(5)).all():
        raise ValueError("Unknown material in saved morphology")
    for row in range(5):
        for col in range(5):
            ax.add_patch(Rectangle((col, row), 1, 1, facecolor=MATERIALS[int(body[row, col])],
                                   edgecolor="#dddddd", linewidth=.45))
            if col < 4 and groups[row, col] != groups[row, col+1]:
                ax.plot([col+1,col+1], [row,row+1], color="#222222", linewidth=1)
            if row < 4 and groups[row, col] != groups[row+1, col]:
                ax.plot([col,col+1], [row+1,row+1], color="#222222", linewidth=1)
    ax.set_xlim(0,5)
    ax.set_ylim(5,0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.5 if not valid_body(body) else .7)
        spine.set_color("#D55E00" if not valid_body(body) else "#444444")


def plot_morphologies(artifacts: Artifacts, runs: list[Run]) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(6.7, 3.85))
    stored = {}
    for row, run in enumerate(runs):
        files = sorted(run.directory.glob("population_*.npz"))
        indexed = {int(path.stem.rsplit("_",1)[1]): path for path in files}
        if not indexed:
            raise ValueError(f"Missing population morphology archives in {run.directory}")
        first, last = min(indexed), max(indexed)
        middle = min(indexed, key=lambda number: abs(number - ((first+last)//2)))
        chosen = [first, middle, last]
        entries = []
        for iteration in chosen:
            path = artifacts.use(indexed[iteration])
            with np.load(path, allow_pickle=False) as archive:
                body, groups = archive["mean_body"].copy(), archive["mean_groups"].copy()
            entries.append((f"Mean after $j={iteration}$", body, groups, path))
        path = artifacts.use(run.directory / "best_design.npz")
        with np.load(path, allow_pickle=False) as archive:
            body, groups = archive["body"].copy(), archive["groups"].copy()
        kind = run.summary["best_selection_kind"]
        entries.append(("Selected checkpoint\n" + ("mean" if kind=="cem_mean" else "population"), body, groups, path))
        stored[run.method] = []
        for column, (label, body, groups, path) in enumerate(entries):
            ax = axes[row,column]
            draw_body(ax, body, groups)
            is_valid = valid_body(body)
            ax.set_title(label, fontsize=8.4, pad=3)
            design_count = len(np.unique(groups))
            active_count = len(np.unique(groups[body!=0]))
            ax.set_xlabel(f"G={design_count}, active={active_count}" + ("\nINVALID" if not is_valid else ""),
                          fontsize=8, color="#D55E00" if not is_valid else "#333333", labelpad=3)
            stored[run.method].append({"label":label,"source":str(path),"body":body,
                                        "groups":groups,"valid":is_valid})
        axes[row,0].set_ylabel(NAMES[run.method], fontsize=9)
    handles = [Patch(facecolor=MATERIALS[i], edgecolor="#555555", linewidth=.4,
                     label=MATERIAL_NAMES[i]) for i in range(5)]
    handles.append(Line2D([], [], color="#222222", label="Group boundary"))
    fig.legend(handles=handles, loc="outside lower center", ncol=3, fontsize=8)
    artifacts.figure_data["morphologies"] = stored
    artifacts.notes.append("Morphology columns show actual decoded means after zero-indexed outer iterations and the selected checkpoint. Color denotes material, not group; dark internal lines denote group boundaries. Smoke midpoints may repeat the first iteration when there are only two iterations.")
    artifacts.save(fig, "morphologies")


def plot_budget(artifacts: Artifacts, runs: list[Run], budget_json: Path | None) -> None:
    budget = artifacts.json(budget_json) if budget_json else None
    fig, all_axes = plt.subplots(1, 2 if budget else 1, figsize=(6.7, 2.65 if budget else 2.15))
    axes = np.atleast_1d(all_axes)
    ax = axes[0]
    panel(ax, "a", "Measured pilot wall time")
    phases = ["Collection", "PPO", "Evaluation", "Other"]
    phase_colors = ["#56B4E9", "#009E73", "#E69F00", "#999999"]
    records = []
    for run in runs:
        measured = run.summary["timing_seconds"]
        values = [float(measured[key]) for key in ("collection","ppo","evaluation")]
        residual = float(run.summary["wall_seconds"]) - sum(values)
        if residual < -1e-5:
            raise ValueError(f"Phase timing exceeds wall clock for {run.method}")
        values.append(max(0., residual))
        records.append(values)
    values = np.asarray(records) / 60
    left = np.zeros(len(runs))
    for column, phase in enumerate(phases):
        ax.barh(np.arange(len(runs)), values[:,column], left=left, color=phase_colors[column],
                 height=.55, label=phase, edgecolor="white", linewidth=.4)
        left += values[:,column]
    ax.set_yticks(np.arange(len(runs)), [NAMES[run.method] for run in runs])
    ax.invert_yaxis()
    ax.set_xlabel("Elapsed wall time (minutes)")
    ax.legend(loc="upper center", bbox_to_anchor=(.5,-.18), ncol=2 if budget else 4, fontsize=8)
    ax.set_xlim(0, max(left)*1.18)
    for row, wall in enumerate(left):
        ax.text(wall+max(left)*.025,row,f"{wall:.2f}",ha="left",va="center",fontsize=8)
    if budget:
        planned = {entry["method"]: entry for entry in budget["methods"]}
        pilot = np.asarray([run.summary["wall_seconds"] for run in runs]) / 60
        estimates = np.asarray([planned[run.method]["estimated_main_seconds"] for run in runs]) / 60
        for run in runs:
            stated = planned[run.method]
            if int(stated["pilot_training_steps"]) != int(run.summary["training_steps"]):
                raise ValueError("Main budget refers to a different pilot training count")
            if not np.isclose(stated["pilot_wall_seconds"],run.summary["wall_seconds"],atol=.1,rtol=1e-5):
                raise ValueError("Main budget refers to a different pilot timing")
        ax = axes[1]
        panel(ax, "b", "Executed pilot versus planned main")
        y = np.arange(len(runs))
        ax.barh(y-.16,pilot,height=.29,color="#0072B2",label="Executed pilot")
        ax.barh(y+.16,estimates,height=.29,color="white",edgecolor="#D55E00",hatch="///",label="Estimated main (not run)")
        ax.set_yticks(y,[NAMES[run.method] for run in runs])
        ax.invert_yaxis()
        ax.set_xlabel("Wall time (minutes)")
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.18),fontsize=8)
        ax.set_xlim(0,max(float(estimates.max()),float(pilot.max()))*1.2)
        for row,value in enumerate(estimates):
            ax.text(value+ax.get_xlim()[1]*.02,row+.16,f"{value:.1f}",va="center",fontsize=8)
        artifacts.notes.append("Main-budget bars are estimates from the supplied main_budget.json, not executed runs. The plotting script does not invent or optimize a budget.")
    artifacts.figure_data["budget"] = {
        "phases":phases,"phase_seconds":np.asarray(records),
        "methods":[run.method for run in runs],"main_plan":budget,
    }
    artifacts.save(fig,"budget")


def serializable(value):
    if isinstance(value,np.ndarray):
        return serializable(value.tolist())
    if isinstance(value,(np.floating,float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value,(np.integer,)):
        return int(value)
    if isinstance(value,(np.bool_,)):
        return bool(value)
    if isinstance(value,dict):
        return {key:serializable(item) for key,item in value.items()}
    if isinstance(value,(list,tuple)):
        return [serializable(item) for item in value]
    return value


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite",type=Path,required=True,help="Completed suite containing suite_summary.json")
    parser.add_argument("--report-dir",type=Path,default=BASE/"report",help="Figures go into REPORT_DIR/figures")
    parser.add_argument("--budget-json",type=Path,help="Optional measured-pilot-based, unexecuted main budget plan")
    args=parser.parse_args()
    style()
    artifacts=Artifacts(args.suite,args.report_dir)
    runs=artifacts.load_runs()
    plot_returns(artifacts,runs)
    plot_diagnostics(artifacts,runs)
    plot_hierarchy(artifacts)
    plot_morphologies(artifacts,runs)
    plot_budget(artifacts,runs,args.budget_json)
    sources=[{"path":str(path),"sha256":hashlib.sha256(path.read_bytes()).hexdigest()}
             for path in sorted(artifacts.sources)]
    manifest={
        "generated_at":datetime.now(ZoneInfo("America/Phoenix")).isoformat(),
        "script":str(Path(__file__).resolve()),
        "script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "suite":str(artifacts.suite),"destination":str(artifacts.destination),
        "matplotlib":matplotlib.__version__,"numpy":np.__version__,
        "dimensions":"6.7-inch full width; per-panel labels and no global plot title",
        "fonts":"STIX serif, embedded Type42; PNG 300 dpi",
        "sources":sources,"notes":artifacts.notes,
        "figures":["pilot_returns","pilot_diagnostics","hierarchy","morphologies","budget"],
    }
    (artifacts.destination/"plot_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    (artifacts.destination/"plotted_data.json").write_text(json.dumps(serializable(artifacts.figure_data),indent=2,allow_nan=False)+"\n")
    print(f"Saved five PDF/PNG figure pairs and data provenance to {artifacts.destination}")


if __name__=="__main__":
    main()
