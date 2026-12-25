r"""Figures of the paper (Figures 1-3 and A1-A11, PDF and PNG at 200 dpi).

Input: the tables of evaluation_metrics.py, statistical_analysis.py and concept_level_metrics.py, and the corpus for
the timeline.

The score of an idea is the mean of the two ratings of a judge. Each idea is paired with the CoT idea of the same input
set and model. Differences from CoT: mean paired difference with its 95% t interval. Net share of a criterion: share of
pairs in which the condition scored higher minus share in which it scored lower (reversed for unsupported
statements), with a 95% bootstrap interval over the input sets.

Usage:
    python paper_figures.py --conditions "Kuhn, adapted=#f47230=METRICS=STATISTICS" ... \
        --nocot METRICS=STATISTICS --concepts FOLDER --length FOLDER --rejections FOLDER \
        --papers papers.parquet --judges opus56="Opus 5.6" sonnet56="Sonnet 5.6" --out NEW_FOLDER

Requirements: matplotlib, numpy, pandas, scipy
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import spearmanr, t as student_t

CRITERIA = ["grounding", "feasibility", "clarity", "coherence", "specificity", "motivation", "novelty"]
MEASURES = CRITERIA + ["unsupported"]
LABELS = {"grounding": "Grounding", "feasibility": "Feasibility", "clarity": "Clarity", "coherence": "Coherence",
          "specificity": "Specificity", "motivation": "Motivation", "novelty": "Novelty",
          "unsupported": "Unsupported statements"}
SETUPS = {"opus55": ("Opus 5.5", "o"), "opus55_steps": ("Opus 5.5, steps", "s"), "sonnet55": ("Sonnet 5.5", "^"),
          "fable52": ("Fable 5.2", "D")}
SETUP_OFFSETS = dict(zip(SETUPS, np.linspace(0.27, -0.27, len(SETUPS))))  # vertical offsets of the models in a row
SET_KEYS = ["field", "month", "input_set"]
FIELD_ORDER = ["ai", "ml", "si", "econ"]
FIELD_ROWS = {"ai": "Artificial\nintelligence", "ml": "Machine\nlearning", "si": "Social and\ninformation networks",
              "econ": "Economics"}
FIELD_NAMES = {"ai": "Artificial intelligence", "ml": "Machine learning", "si": "Social and information networks",
               "econ": "Economics"}
FIELD_TITLES = {"ai": "Artificial intelligence", "ml": "Machine learning", "si": "Social and information\nnetworks",
                "econ": "Economics"}
MONTHS = [f"2024-{month:02d}" for month in range(1, 13)]
COT_NAME, COT_COLOR = "Plain CoT", "#666666"
NOCOT_NAME, NOCOT_COLOR = "No CoT", "#a6a6a6"
PAIR_COT, PAIR_SV_COT = "#257de0", "#f47230"  # CoT and SV-CoT in the figures of one model
INK, INK_SECONDARY, GRID = "#191919", "#666666", "#e3e3e3"
WIDTH = 6.3  # text width of the paper (inches)
BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED = 2000, 2026  # bootstrap of the net shares in Figure 1
FIELDS_X_LABEL = "Difference from CoT (95% CI) for all scientific domains"
CONCEPT_PANELS = [("concepts", "Concepts per idea", 1), ("concepts_per_100", "Concepts per 100 words", 1),
                  ("new_links", "New links (%)", 100), ("overlap", "Overlap between ideas (mean Jaccard, %)", 100)]
CONCEPT_AXIS_ENDS = {"new_links": 69.67}  # x-axis end of the new-links panel of Figure A4 (%)
TIMELINE_GROUPS = {"artificial_intelligence": "Artificial intelligence", "machine_learning": "Machine learning",
                   "social_information_networks": "Social and information networks", "economics": "Economics"}
TIMELINE_PERIODS = [("2021-01", "2023-12", "#595959", "2021–2023"),
                    ("2024-01", "2024-12", "#c99700", "2024: inputs drawn"),
                    ("2025-01", "2025-12", "#2f6fd0", "2025"), ("2026-01", "2026-12", "#d4d4d4", "2026: not used")]
FAILURE_FIELDS = [("AI", "AI"), ("ML", "ML"), ("SI", "SIN"), ("Econ", "Econ"), ("All", "All")]
FAILURE_CONDITIONS = [("CoT", "Plain CoT"), ("Kuhn, adapted", "Kuhn, adapted"), ("Kuhn, original", "Kuhn, original"),
                      ("Popper", "Popper's values"), ("Keas", "Keas's values"), ("No CoT", "No CoT")]
FAILURE_SETUPS = [(label, label) for label, _ in SETUPS.values()]
FAILURE_RAMP = LinearSegmentedColormap.from_list("blue", ["#f5f9fe", "#cce3fd", "#84b9f3", "#338ced", "#1b64be",
                                                          "#0f4a96"])
FAILURE_LIMIT = 8.0  # share of failed calls (%) at the darkest colour
JITTER_SEED = 0  # seed of the horizontal jitter of the points in Figure A3


# ---------------------------------------------------------------- style and shared helpers

def style(font_size=8.5):
    """Set the Matplotlib style of the figures: serif text, thin grey axes and embedded fonts."""
    plt.rcParams.update({"font.family": "serif", "font.size": font_size, "axes.edgecolor": INK_SECONDARY,
                         "axes.labelcolor": INK, "xtick.color": INK_SECONDARY, "ytick.color": INK, "text.color": INK,
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0, "pdf.fonttype": 42})


def interval(values):
    """Return the mean and the half width of its 95% confidence interval (t distribution)."""
    values = np.asarray(values, float)
    values = values[~np.isnan(values)]
    if len(values) < 2:
        return (float(np.mean(values)) if len(values) else np.nan), np.nan
    half_width = student_t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values))
    return float(values.mean()), float(half_width)


def clean_axis(axis, grid="x", spines=("top", "right", "left"), below=True):
    """Add grid lines (behind the data if below is True) and hide the given axis lines."""
    if grid:
        axis.grid(axis=grid, color=GRID, lw=0.5)
    if below:
        axis.set_axisbelow(True)
    axis.spines[list(spines)].set_visible(False)


def save(figure, path, tight=False):
    """Save the figure as PDF and PNG (200 dpi) and close it; tight=True removes the empty margins."""
    bounding_box = "tight" if tight else None
    figure.savefig(path + ".pdf", bbox_inches=bounding_box)
    figure.savefig(path + ".png", dpi=200, bbox_inches=bounding_box)
    plt.close(figure)


def estimate(axis, point, low, high, height, color, line_width, size, edge_width, marker="o"):
    """Plot an estimate as a dot on the line of its confidence interval."""
    axis.plot([low, high], [height, height], color=color, lw=line_width, zorder=2)
    axis.scatter(point, height, s=size, marker=marker, color=color, edgecolor="white", linewidth=edge_width, zorder=3)


def dumbbell(axis, cot_value, sv_cot_value, height, size, edge_width):
    """Plot the CoT and SV-CoT values of one row as two dots joined by a grey line."""
    axis.plot([cot_value, sv_cot_value], [height, height], color=GRID, lw=2, zorder=1)
    axis.scatter(cot_value, height, s=size, color=PAIR_COT, zorder=2, edgecolor="white", linewidth=edge_width)
    axis.scatter(sv_cot_value, height, s=size, color=PAIR_SV_COT, zorder=2, edgecolor="white", linewidth=edge_width)


def legend_conditions(figure, conditions, anchor=(0.5, 1.0), font_size=7.5, column_spacing=0.8):
    """Add the legend of the conditions (one coloured dot each) in one row above the panels."""
    handles = [plt.Line2D([], [], marker="o", ls="", color=condition["color"], label=condition["name"], markersize=6)
               for condition in conditions]
    figure.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False, bbox_to_anchor=anchor,
                  fontsize=font_size, columnspacing=column_spacing, handletextpad=0.3)


def legend_setups(figure, anchor=(0.5, 1.0)):
    """Add the legend of the models (one marker each) in one row above the panels."""
    handles = [plt.Line2D([], [], marker=marker, ls="", color=INK_SECONDARY, label=label, markersize=5.5)
               for label, marker in SETUPS.values()]
    figure.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False, bbox_to_anchor=anchor,
                  fontsize=7.5)


def scaffold_legend(marker_size):
    """Return the legend entries of CoT and SV-CoT for the figures of one model."""
    return [plt.Line2D([], [], marker="o", ls="", color=PAIR_COT, label="Plain CoT", markersize=marker_size),
            plt.Line2D([], [], marker="o", ls="", color=PAIR_SV_COT, label="SV-CoT", markersize=marker_size)]


def measure_heights(order=MEASURES):
    """Return the vertical positions of the measures, with a gap before unsupported statements."""
    return [len(order) - row + (0 if measure != "unsupported" else -0.4) for row, measure in enumerate(order)]


# ---------------------------------------------------------------- data

def idea_scores(metrics):
    """Return the mean of the two ratings per parsed idea, judge and measure, with the structure of the idea."""
    ideas = pd.read_csv(os.path.join(metrics, "ideas.csv"))
    ratings = pd.read_csv(os.path.join(metrics, "scores.csv"))
    scores = ratings.groupby(["call", "judge"], as_index=False)[MEASURES].mean()
    return scores.merge(ideas[ideas.parsed][["call", "scaffold", "setup", "sources", "idea_words"] + SET_KEYS],
                        on="call")


def load_condition(name, color, metrics, statistics, scaffold):
    """Load the idea scores of one condition and the paired tests of its run."""
    scores = idea_scores(metrics)
    return {"name": name, "color": color, "scaffold": scaffold, "scores": scores[scores.scaffold == scaffold],
            "paired": pd.read_csv(os.path.join(statistics, "paired.csv"))}


def pairs(condition, cot, judge):
    """Pair the ideas of a condition with the CoT ideas of the same input set and model, for one judge. The columns
    d_<measure> contain the difference condition minus CoT."""
    condition_scores = condition["scores"][condition["scores"].judge == judge]
    cot_scores = cot["scores"][cot["scores"].judge == judge]
    merged = condition_scores.merge(cot_scores, on=SET_KEYS + ["setup"], suffixes=("", "_cot"))
    for measure in MEASURES:
        merged[f"d_{measure}"] = merged[measure] - merged[f"{measure}_cot"]
    return merged


def paired_differences(scores, cot_scores, setup, judge, measure):
    """Return the differences condition minus CoT over the input sets in which both ideas were judged."""
    condition_part = scores[(scores.setup == setup) & (scores.judge == judge)]
    cot_part = cot_scores[(cot_scores.setup == setup) & (cot_scores.judge == judge)]
    merged = condition_part.merge(cot_part, on=SET_KEYS, suffixes=("_condition", "_cot"))
    return (merged[f"{measure}_condition"] - merged[f"{measure}_cot"]).to_numpy()


def net_shares(condition, judge):
    """Return the net share of pairs (higher minus lower, in %) per measure and model, with the sign reversed for
    unsupported statements."""
    paired = condition["paired"][condition["paired"].judge == judge]
    shares = {}
    for measure in MEASURES:
        part = paired[paired.measure == measure]
        values = 100 * (part.higher - part.lower) / part.pairs
        shares[measure] = (-values if measure == "unsupported" else values).to_numpy()
    return shares


def ranked_criteria(condition, cot, judge):
    """Order the criteria by their mean difference from CoT over the models, largest gain first, unsupported statements
    last."""
    setups = [setup for setup in SETUPS if not condition["scores"][condition["scores"].setup == setup].empty]
    gains = {measure: np.mean([np.mean(paired_differences(condition["scores"], cot["scores"], setup, judge, measure))
                               for setup in setups]) for measure in CRITERIA}
    return sorted(CRITERIA, key=lambda measure: -gains[measure]) + ["unsupported"]


# ---------------------------------------------------------------- Figure 1: net share of pairs per criterion

def net_share_bootstrap(condition, cot, judge, measure):
    """Return the mean net share over the models (in %) and its 95% bootstrap interval. Whole input sets are resampled,
    so that the pairs of all models from one input set stay together."""
    merged = pairs(condition, cot, judge)
    sets = merged[SET_KEYS].drop_duplicates().reset_index(drop=True)
    sets["set_position"] = np.arange(len(sets))
    merged = merged.merge(sets, on=SET_KEYS)
    setups = [setup for setup in SETUPS if setup in set(merged.setup)]
    signs, present = np.zeros((len(sets), len(setups))), np.zeros((len(sets), len(setups)))
    sign = -1 if measure == "unsupported" else 1
    for column, setup in enumerate(setups):
        part = merged[merged.setup == setup]
        positions = part["set_position"].to_numpy()
        signs[positions, column] = sign * np.sign(part[f"d_{measure}"].to_numpy())
        present[positions, column] = 1
    point = float(np.mean(100 * signs.sum(axis=0) / present.sum(axis=0)))
    generator = np.random.default_rng(BOOTSTRAP_SEED)
    counts = np.stack([np.bincount(generator.integers(0, len(sets), len(sets)), minlength=len(sets))
                       for _ in range(BOOTSTRAP_SAMPLES)])
    means = (100 * (counts @ signs) / (counts @ present)).mean(axis=1)
    return point, float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def net_share_figure(conditions, cot, judges, path):
    """Plot Figure 1: the net share of pairs per criterion and condition, one panel per judge."""
    style(8)
    reference = net_shares(conditions[0], list(judges)[0])
    order = sorted(MEASURES, key=lambda measure: -np.mean(reference[measure]))
    labels = {**LABELS, "unsupported": "Fewer unsupported statements"}
    offsets = np.linspace(0.3, -0.3, len(conditions))
    figure, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.6), sharex=True, sharey=True)
    for axis, (judge, judge_name) in zip(axes, judges.items()):
        for offset, condition in zip(offsets, conditions):
            for row, measure in enumerate(order):
                point, low, high = net_share_bootstrap(condition, cot, judge, measure)
                estimate(axis, point, low, high, len(order) - 1 - row + offset, condition["color"], 1.2, 18, 0.5)
        axis.axvline(0, color=INK_SECONDARY, lw=0.6, zorder=1)
        axis.set_yticks(range(len(order)), [labels[measure] for measure in reversed(order)])
        axis.set_xlim(-100, 100)
        axis.set_title(f"Judge: {judge_name}", fontsize=8.5, loc="left")
        clean_axis(axis)
    figure.supxlabel("Pairs in which the condition scored higher minus pairs in which it scored lower than CoT (%)",
                     fontsize=8, y=0.01)
    legend_conditions(figure, conditions)
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    save(figure, path)


# ---------------------------------------------------------------- Figure 2: mean novelty against mean feasibility

def trade_off_figure(rows, judges, path):
    """Plot Figure 2: mean novelty against mean feasibility per condition and model, one panel per judge."""
    style(8)
    figure, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.4), sharex=True, sharey=True)
    for axis, (judge, judge_name) in zip(axes, judges.items()):
        points = []
        for condition in rows:
            scores = condition["scores"][condition["scores"].judge == judge]
            for setup, (_, marker) in SETUPS.items():
                part = scores[scores.setup == setup]
                if part.empty:
                    continue
                novelty, novelty_half = interval(part.novelty)
                feasibility, feasibility_half = interval(part.feasibility)
                axis.plot([novelty - novelty_half, novelty + novelty_half], [feasibility] * 2, color=condition["color"],
                          lw=0.8, alpha=0.7, zorder=2)
                axis.plot([novelty] * 2, [feasibility - feasibility_half, feasibility + feasibility_half],
                          color=condition["color"], lw=0.8, alpha=0.7, zorder=2)
                axis.scatter(novelty, feasibility, s=28, marker=marker, color=condition["color"], edgecolor="white",
                             linewidth=0.5, zorder=3)
                points.append((novelty, feasibility))
        rho = spearmanr([point[0] for point in points], [point[1] for point in points])[0]
        axis.text(0.97, 0.97, f"Spearman {rho:.2f}".replace("-", "−"), transform=axis.transAxes, ha="right",
                  va="top", fontsize=7.5, color=INK_SECONDARY)
        axis.set_xlabel("Mean novelty (1–10)")
        axis.set_title(f"Judge: {judge_name}", fontsize=8.5, loc="left")
        clean_axis(axis, grid="both", spines=("top", "right"))
    axes[0].set_ylabel("Mean feasibility (1–10)")
    legend_conditions(figure, rows)
    legend_setups(figure, anchor=(0.5, 0.94))
    figure.tight_layout(rect=(0, 0, 1, 0.86))
    save(figure, path)


# ---------------------------------------------------------------- Figure 3: differences per research domain

def fields_figure(conditions, cot, judges, path):
    """Plot Figure 3: the difference from CoT in feasibility, novelty and unsupported statements per research domain."""
    style(7.5)
    measures = ["feasibility", "novelty", "unsupported"]
    offsets = np.linspace(0.3, -0.3, len(conditions))
    figure, axes = plt.subplots(len(judges), len(measures), figsize=(WIDTH, 5.2), sharey=True, squeeze=False)
    for row, (judge, judge_name) in enumerate(judges.items()):
        frames = {condition["name"]: pairs(condition, cot, judge) for condition in conditions}
        for column, measure in enumerate(measures):
            axis = axes[row][column]
            for offset, condition in zip(offsets, conditions):
                merged = frames[condition["name"]]
                for position, field in enumerate(FIELD_ORDER):
                    mean, half = interval(merged.loc[merged.field == field, f"d_{measure}"])
                    estimate(axis, mean, mean - half, mean + half, len(FIELD_ORDER) - 1 - position + offset,
                             condition["color"], 1.0, 14, 0.4)
            axis.axvline(0, color=INK_SECONDARY, lw=0.6, zorder=1)
            for boundary in range(len(FIELD_ORDER) - 1):
                axis.axhline(boundary + 0.5, color=GRID, lw=0.5, zorder=0)
            axis.set_yticks(range(len(FIELD_ORDER)), [FIELD_ROWS[field] for field in reversed(FIELD_ORDER)])
            axis.tick_params(axis="y", length=0)
            clean_axis(axis, grid=None, below=False)
            panel_measure = "Unsupported" if measure == "unsupported" else LABELS[measure]
            axis.set_title(f"{panel_measure}, {judge_name}", fontsize=8, loc="left")
    figure.supxlabel(FIELDS_X_LABEL, fontsize=8, y=0.01)
    legend_conditions(figure, conditions)
    figure.tight_layout(rect=(0, 0.02, 1, 0.95))
    save(figure, path)


# ---------------------------------------------------------------- Figure A1: benchmark timeline

def period_color(month):
    """Return the colour of the period of a month in Figure A1."""
    for first, last, color, _ in TIMELINE_PERIODS:
        if first <= month <= last:
            return color
    raise ValueError(month)


def timeline_figure(papers, path):
    """Plot Figure A1: the abstracts per month in each field, coloured by period."""
    style(8)
    papers = papers[papers.group.isin(TIMELINE_GROUPS)]
    months = [period.strftime("%Y-%m") for period in pd.period_range(papers.month.min(), papers.month.max(), freq="M")]
    counts = papers.groupby(["group", "month"]).size()
    figure, axes = plt.subplots(2, 2, figsize=(WIDTH, 3.5), sharex=True)
    for axis, (group, name) in zip(axes.flat, TIMELINE_GROUPS.items()):
        values = [int(counts.get((group, month), 0)) for month in months]
        axis.bar(range(len(months)), values, width=0.8, color=[period_color(month) for month in months], linewidth=0)
        axis.set_title(f"{name} ({sum(values):,})", fontsize=8.5, loc="left")
        axis.tick_params(axis="x", length=0)
        clean_axis(axis, grid="y", spines=("top", "right"))
    januaries = [index for index, month in enumerate(months) if month.endswith("-01")]
    for axis in axes[1]:
        axis.set_xticks(januaries, [months[index][:4] for index in januaries])
    for axis in axes[:, 0]:
        axis.set_ylabel("Abstracts per month")
    handles = [plt.Rectangle((0, 0), 1, 1, color=color, label=label) for _, _, color, label in TIMELINE_PERIODS]
    figure.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 1.0),
                  columnspacing=1.0, handlelength=1.2)
    figure.tight_layout(rect=(0, 0, 1, 0.87))
    save(figure, path)


# ---------------------------------------------------------------- Figures A2, A3 and A9: one model, CoT and SV-CoT

def single_model_pairs(metrics, setup, judges):
    """Return the ideas and scores of the input sets in which both the CoT and the SV-CoT idea of one model were parsed
    and judged by both judges."""
    ideas = pd.read_csv(os.path.join(metrics, "ideas.csv"))
    ratings = pd.read_csv(os.path.join(metrics, "scores.csv"))
    ideas = ideas[(ideas.setup == setup) & ideas.scaffold.isin(["cot", "sv_cot"])]
    scored = ratings[ratings.judge.isin(judges)].groupby("call").judge.nunique()
    usable = ideas[ideas.parsed & ideas.call.isin(scored[scored == len(judges)].index)]
    counts = usable.groupby(SET_KEYS).scaffold.nunique()
    paired_ideas = usable.set_index(SET_KEYS).loc[counts[counts == 2].index].reset_index()
    judged = ratings[ratings.call.isin(paired_ideas.call) & ratings.judge.isin(judges)]
    scores = judged.groupby(["call", "judge"], as_index=False)[CRITERIA].mean()
    return paired_ideas, scores.merge(paired_ideas[["call", "scaffold"] + SET_KEYS], on="call")


def structure_figure(paired_ideas, path):
    """Plot Figure A3: the cited abstracts and the words per idea for the CoT and SV-CoT idea of each input set."""
    style(9)
    panels = [("sources", "Abstracts the idea builds on"), ("idea_words", "Words in the idea")]
    wide = paired_ideas.pivot_table(index=SET_KEYS, columns="scaffold", values=["sources", "idea_words"])
    jitter = np.random.default_rng(JITTER_SEED).uniform(-0.07, 0.07, size=len(wide))
    figure, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.4))
    for axis, (column, label) in zip(axes, panels):
        values, offsets = wide[column], jitter
        if column == "sources":
            keep = (values["cot"] > 0).to_numpy()
            values, offsets = values[keep], jitter[keep]
        for index, (_, row) in enumerate(values.iterrows()):
            axis.plot([0 + offsets[index], 1 + offsets[index]], [row["cot"], row["sv_cot"]], color=GRID, lw=1, zorder=1)
        axis.scatter(0 + offsets, values["cot"], s=18, color=PAIR_COT, zorder=2, edgecolor="white", linewidth=0.6)
        axis.scatter(1 + offsets, values["sv_cot"], s=18, color=PAIR_SV_COT, zorder=2, edgecolor="white",
                     linewidth=0.6)
        axis.plot([0, 1], [values["cot"].mean(), values["sv_cot"].mean()], color=INK, lw=1.6, zorder=3)
        axis.set_xticks([0, 1], ["Plain CoT", "SV-CoT"])
        axis.set_xlim(-0.35, 1.35)
        axis.set_title(label, fontsize=9, color=INK, loc="left")
        clean_axis(axis, grid="y", spines=("top", "right"))
    axes[0].set_yticks(range(0, max(7, int(np.nanmax(wide["sources"].to_numpy())) + 1)))
    figure.tight_layout()
    save(figure, path)


def field_structure_figure(paired_ideas, path):
    """Plot Figure A2: the mean number of cited abstracts and of words per idea in each research domain."""
    style(9)
    panels = [("sources", "Abstracts the idea builds on"), ("idea_words", "Words in the idea")]
    wide = paired_ideas.pivot_table(index=SET_KEYS, columns="scaffold", values=["sources", "idea_words"])
    figure, axes = plt.subplots(1, 2, figsize=(6.6, 2.2), sharey=True)
    for axis, (column, label) in zip(axes, panels):
        values = wide[column]
        if column == "sources":
            values = values[values["cot"] > 0]
        means = values.groupby(level="field").mean()
        for row, field in enumerate(FIELD_ORDER):
            dumbbell(axis, means.loc[field, "cot"], means.loc[field, "sv_cot"], row, 30, 0.8)
        axis.set_yticks(range(len(FIELD_ORDER)), [FIELD_NAMES[field] for field in FIELD_ORDER])
        axis.set_title(label, fontsize=9, color=INK, loc="left")
        clean_axis(axis)
    axes[0].invert_yaxis()
    figure.legend(handles=scaffold_legend(6), loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.6, 1.08))
    figure.tight_layout(rect=(0, 0, 1, 0.86))
    save(figure, path, tight=True)


def field_criteria_figure(scores, judges, path):
    """Plot Figure A9: the mean score per criterion of CoT and SV-CoT ideas in each research domain, for each judge."""
    style(8)
    means = scores.groupby(["judge", "field", "scaffold"])[CRITERIA].mean()
    figure, axes = plt.subplots(2, 4, figsize=(6.6, 4.4), sharex=True, sharey=True)
    for row_index, (judge, judge_name) in enumerate(judges.items()):
        for column_index, field in enumerate(FIELD_ORDER):
            axis = axes[row_index, column_index]
            for row, criterion in enumerate(CRITERIA):
                dumbbell(axis, means.loc[(judge, field, "cot"), criterion],
                         means.loc[(judge, field, "sv_cot"), criterion], row, 20, 0.6)
            axis.set_xlim(3.5, 9.5)
            axis.set_xticks([4, 6, 8])
            clean_axis(axis)
            if row_index == 0:
                axis.set_title(FIELD_TITLES[field], fontsize=8, color=INK, loc="left")
            if column_index == 0:
                axis.set_ylabel(f"Judge: {judge_name}", fontsize=8)
            if row_index == 1:
                axis.set_xlabel("Mean score (1–10)", fontsize=7)
    axes[0, 0].set_yticks(range(len(CRITERIA)), [criterion.capitalize() for criterion in CRITERIA])
    axes[0, 0].invert_yaxis()
    figure.legend(handles=scaffold_legend(5), loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.55, 1.02))
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    save(figure, path, tight=True)


# ---------------------------------------------------------------- Figure A4: concept-level metrics

def concepts_figure(paired, sets, path, font_size=7.5):
    """Plot Figure A4: the concept-level metrics of CoT and SV-CoT per model, with the p values. The x axes start at
    zero and end at 1.18 times the largest value of the panel or at CONCEPT_AXIS_ENDS."""
    style(font_size)
    table = pd.concat([paired, sets], ignore_index=True)
    setups = [setup for setup in SETUPS if setup in set(table.setup)]
    figure, axes = plt.subplots(len(CONCEPT_PANELS) // 2, 2, figsize=(WIDTH, 4.0), sharey=True)
    for axis, (measure, title, scale) in zip(axes.ravel(), CONCEPT_PANELS):
        panel = table[table.measure == measure]
        axis.set_xlim(0, CONCEPT_AXIS_ENDS.get(measure, 1.18 * scale * panel[["cot", "sv_cot"]].to_numpy().max()))
        for row, setup in enumerate(setups):
            values = panel[panel.setup == setup].iloc[0]
            height = len(setups) - 1 - row
            dumbbell(axis, values["cot"] * scale, values["sv_cot"] * scale, height, 30, 0.8)
            axis.text(1.0, height + 0.3, "p < 0.001" if values.p < 0.001 else f"p = {values.p:.3f}",
                      transform=axis.get_yaxis_transform(), ha="right", va="center", fontsize=font_size - 1.5,
                      color=INK_SECONDARY)
        axis.set_title(title, fontsize=font_size, color=INK, loc="left")
        axis.set_yticks(range(len(setups)))
        axis.set_yticklabels([SETUPS[setup][0] for setup in reversed(setups)])
        axis.set_ylim(-0.6, len(setups) - 0.3)
        clean_axis(axis, below=False)
    figure.legend(handles=scaffold_legend(6), loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.01))
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    save(figure, path)


# ---------------------------------------------------------------- Figure A5: difference per criterion and condition

def condition_differences_figure(conditions, cot_scores, judges, setup, path):
    """Plot Figure A5: the difference from CoT per criterion and condition for one model."""
    style()
    heights = measure_heights()
    offsets = np.linspace(0.3, -0.3, len(conditions)) if len(conditions) > 1 else [0.0]
    figure, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.4 + 0.15 * len(conditions)), sharex=True, sharey=True)
    for axis, (judge, judge_name) in zip(axes, judges.items()):
        for height, measure in zip(heights, MEASURES):
            for offset, condition in zip(offsets, conditions):
                mean, half = interval(paired_differences(condition["scores"], cot_scores, setup, judge, measure))
                estimate(axis, mean, mean - half, mean + half, height + offset, condition["color"], 1.2, 18, 0.5)
        axis.axvline(0, color=INK_SECONDARY, lw=0.6, zorder=1)
        axis.axhline(1.1, color=GRID, lw=0.8, zorder=0)
        axis.set_yticks(heights, [LABELS[measure] for measure in MEASURES])
        axis.set_xlabel("Difference from plain CoT (95% CI)")
        axis.set_title(f"Judge: {judge_name}", fontsize=8.5, loc="left")
        clean_axis(axis)
    crowded = len(conditions) > 5
    legend_conditions(figure, conditions, font_size=7.5 if crowded else None, column_spacing=0.8 if crowded else 1.2)
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    save(figure, path)


# ---------------------------------------------------------------- Figure A6: comparison at equal idea length

def length_figure(table, setup, judges, path):
    """Plot Figure A6: the raw and length-adjusted differences for one model, one panel per judge."""
    style(7.5)
    figure, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.1), sharey=True)
    for axis, (judge, judge_name) in zip(axes, judges.items()):
        rows = table[(table.setup == setup) & (table.judge == judge)].set_index("measure")
        for position, measure in enumerate(MEASURES):
            height, row = len(MEASURES) - 1 - position, rows.loc[measure]
            axis.plot([row.adjusted_low, row.adjusted_high], [height - 0.12] * 2, color=PAIR_SV_COT, lw=1.4, zorder=2)
            axis.scatter(row.raw, height + 0.12, s=26, color=INK_SECONDARY, zorder=3, edgecolor="white", linewidth=0.6)
            axis.scatter(row.adjusted, height - 0.12, s=26, color=PAIR_SV_COT, zorder=3, edgecolor="white",
                         linewidth=0.6)
        axis.axvline(0, color=INK_SECONDARY, lw=0.6)
        axis.set_yticks(range(len(MEASURES)))
        axis.set_yticklabels([LABELS[measure] for measure in reversed(MEASURES)])
        axis.set_xlabel("SV-CoT minus CoT")
        axis.set_title(f"Judge: {judge_name}", fontsize=7.5, loc="left")
        clean_axis(axis, below=False)
    handles = [plt.Line2D([], [], marker="o", ls="", color=INK_SECONDARY, label="Raw difference", markersize=6),
               plt.Line2D([], [], marker="o", ls="-", color=PAIR_SV_COT, label="At equal length (95% CI)",
                          markersize=6)]
    figure.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.02))
    figure.tight_layout(rect=(0, 0.07, 1, 1))
    save(figure, path)


# ---------------------------------------------------------------- Figures A7 and A8: models

def setup_rows_panel(axis, rows, values_of, title):
    """Plot one row per condition with one marker per model: the mean and its 95% confidence interval."""
    for position, condition in enumerate(rows):
        for setup, offset in SETUP_OFFSETS.items():
            values = np.asarray(values_of(condition, setup), float)
            if len(values) == 0:
                continue
            mean, half = interval(values)
            estimate(axis, mean, mean - half, mean + half, len(rows) - 1 - position + offset, condition["color"], 1.0,
                     16, 0.4, SETUPS[setup][1])
    for boundary in range(len(rows) - 1):
        axis.axhline(boundary + 0.5, color=GRID, lw=0.5, zorder=0)
    axis.set_yticks(range(len(rows)), [condition["name"] for condition in reversed(rows)])
    axis.set_title(title, fontsize=8.5, loc="left")
    axis.tick_params(axis="y", length=0)
    clean_axis(axis, grid=None, below=False)


def model_differences_figure(condition, cot, judges, path):
    """Plot Figure A7: the difference from CoT per criterion and model, one panel per judge."""
    style(8)
    order = ranked_criteria(condition, cot, list(judges)[0])
    heights = measure_heights(order)
    figure, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.7), sharex=True, sharey=True)
    for axis, (judge, judge_name) in zip(axes, judges.items()):
        for height, measure in zip(heights, order):
            for setup, offset in SETUP_OFFSETS.items():
                mean, half = interval(paired_differences(condition["scores"], cot["scores"], setup, judge, measure))
                estimate(axis, mean, mean - half, mean + half, height + offset, condition["color"], 1.0, 20, 0.5,
                         SETUPS[setup][1])
        axis.axvline(0, color=INK_SECONDARY, lw=0.6, zorder=1)
        axis.axhline(1.1, color=GRID, lw=0.8, zorder=0)
        axis.set_yticks(heights, [LABELS[measure] for measure in order])
        axis.set_title(f"Judge: {judge_name}", fontsize=8.5, loc="left")
        clean_axis(axis)
    figure.supxlabel(f"{condition['name']}: difference from plain CoT (95% CI)", fontsize=8, y=0.01)
    legend_setups(figure)
    figure.tight_layout(rect=(0, 0.02, 1, 0.94))
    save(figure, path)


def models_structure_figure(rows, path):
    """Plot Figure A8: the cited abstracts and the words per idea for each condition and model."""
    style(8)
    height = 1.0 + 0.5 * len(rows)
    figure, axes = plt.subplots(1, 2, figsize=(WIDTH, height), sharey=True)

    def ideas(condition, setup):
        return condition["scores"][condition["scores"].setup == setup].drop_duplicates("call")

    setup_rows_panel(axes[0], rows, lambda condition, setup: ideas(condition, setup).query("sources > 0").sources,
                     "Abstracts the idea builds on")
    setup_rows_panel(axes[1], rows, lambda condition, setup: ideas(condition, setup).idea_words, "Words in the idea")
    legend_setups(figure)
    figure.tight_layout(rect=(0, 0, 1, 1 - 0.3 / height))
    save(figure, path)


# ---------------------------------------------------------------- Figure A10: differences per month

def months_figure(conditions, cot, judges, path):
    """Plot Figure A10: the difference from CoT in feasibility and novelty per month of the input abstracts."""
    style(7.5)
    measures = ["feasibility", "novelty"]
    figure, axes = plt.subplots(len(judges), len(measures), figsize=(WIDTH, 4.4), sharex=True, squeeze=False)
    for row, (judge, judge_name) in enumerate(judges.items()):
        for condition in conditions:
            merged = pairs(condition, cot, judge)
            for column, measure in enumerate(measures):
                means = [merged.loc[merged.month == month, f"d_{measure}"].mean() for month in MONTHS]
                axes[row][column].plot(range(len(MONTHS)), means, color=condition["color"], lw=1.2, marker="o",
                                       markersize=3, zorder=2)
        for column, measure in enumerate(measures):
            axis = axes[row][column]
            axis.axhline(0, color=INK_SECONDARY, lw=0.6, zorder=1)
            clean_axis(axis, grid="y", spines=("top", "right"))
            axis.set_title(f"{LABELS[measure]} ({judge_name})", fontsize=8, loc="left")
            axis.set_ylabel("Difference from plain CoT")
    for axis in axes[-1]:
        axis.set_xticks(range(len(MONTHS)), [str(month) for month in range(1, 13)])
        axis.set_xlabel("Month of the input abstracts (2024)")
    legend_conditions(figure, conditions)
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    save(figure, path)


# ---------------------------------------------------------------- Figure A11: failed generation calls

def failure_grid(table, key, rows):
    """Return the failed and total calls per row and research domain, with a last column for all domains."""
    failed = np.zeros((len(rows), len(FAILURE_FIELDS)), int)
    calls = np.zeros((len(rows), len(FAILURE_FIELDS)), int)
    for row, (name, _) in enumerate(rows):
        part = table[table[key] == name]
        for column, (field, _) in enumerate(FAILURE_FIELDS[:-1]):
            cell = part[part.field == field]
            failed[row, column], calls[row, column] = int(cell.failed.sum()), int(cell.calls.sum())
        failed[row, -1], calls[row, -1] = failed[row, :-1].sum(), calls[row, :-1].sum()
    return failed, calls


def failure_heatmap(axis, failed, calls, rows, title):
    """Plot the failed and total calls in each cell, coloured by the share of failed calls."""
    shares = 100 * failed / calls
    axis.imshow(shares, cmap=FAILURE_RAMP, vmin=0, vmax=FAILURE_LIMIT, aspect="auto")
    for row in range(shares.shape[0]):
        for column in range(shares.shape[1]):
            axis.text(column, row, f"{failed[row, column]}/{calls[row, column]}", ha="center", va="center",
                      fontsize=6.5, color="white" if shares[row, column] > FAILURE_LIMIT / 2 else INK)
    axis.axvline(len(FAILURE_FIELDS) - 1.5, color="white", lw=2)
    axis.set_xticks(range(len(FAILURE_FIELDS)), [label for _, label in FAILURE_FIELDS], fontsize=7.5)
    axis.set_yticks(range(len(rows)), [label for _, label in rows])
    axis.tick_params(length=0)
    axis.xaxis.tick_top()
    axis.spines[:].set_visible(False)
    axis.set_title(title, fontsize=8.5, loc="left", pad=16)


def failures_figure(by_field, by_model_field, path):
    """Plot Figure A11: the failed generation calls per condition and per model in each research domain."""
    style(8)
    figure, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.5), layout="constrained")
    failure_heatmap(axes[0], *failure_grid(by_field, "condition", FAILURE_CONDITIONS), FAILURE_CONDITIONS,
                    "By condition")
    failure_heatmap(axes[1], *failure_grid(by_model_field, "setup", FAILURE_SETUPS), FAILURE_SETUPS, "By model")
    color_bar = figure.colorbar(plt.cm.ScalarMappable(cmap=FAILURE_RAMP, norm=plt.Normalize(0, FAILURE_LIMIT)),
                                ax=axes, shrink=0.85, pad=0.01, aspect=25)
    color_bar.set_label("Failed calls (%)", fontsize=7.5)
    color_bar.outline.set_visible(False)
    save(figure, path)


# ---------------------------------------------------------------- all figures

def main():
    parser = argparse.ArgumentParser(description="The figures of the paper.")
    parser.add_argument("--conditions", nargs="+", required=True, metavar="NAME=COLOR=METRICS=STATISTICS",
                        help="one per SV-CoT value list, in legend order: name, colour, and the output folders of "
                             "evaluation_metrics.py and statistical_analysis.py compare; the CoT ideas are "
                             "taken from the first")
    parser.add_argument("--nocot", required=True, metavar="METRICS=STATISTICS", help="the run without chain of thought")
    parser.add_argument("--concepts", required=True, help="concept_level_metrics.py, main condition")
    parser.add_argument("--length", required=True, help="statistical_analysis.py length, main condition")
    parser.add_argument("--rejections", required=True, help="statistical_analysis.py rejections")
    parser.add_argument("--papers", required=True, help="papers.parquet of the SciTIDE corpus")
    parser.add_argument("--judges", nargs=2, required=True, metavar="JUDGE=NAME", help="in the order of the panels")
    parser.add_argument("--setup", default="opus55", help="setup of the figures for one model")
    parser.add_argument("--out", required=True, help="new output folder (must not exist)")
    arguments = parser.parse_args()
    judges = dict(judge.split("=", 1) for judge in arguments.judges)
    os.makedirs(arguments.out)

    def output_path(name):
        return os.path.join(arguments.out, name)

    value_lists, cot, main_metrics = [], None, None
    for specification in arguments.conditions:
        name, color, metrics, statistics = specification.split("=")
        value_lists.append(load_condition(name, color, metrics, statistics, "sv_cot"))
        if cot is None:
            cot, main_metrics = load_condition(COT_NAME, COT_COLOR, metrics, statistics, "cot"), metrics
    nocot_metrics, nocot_statistics = arguments.nocot.split("=")
    nocot = load_condition(NOCOT_NAME, NOCOT_COLOR, nocot_metrics, nocot_statistics, "nocot")
    compared, rows = value_lists + [nocot], [nocot, cot] + value_lists

    net_share_figure(compared, cot, judges, output_path("fig_criteria_net_share_ci"))
    trade_off_figure(rows, judges, output_path("fig_tradeoff_means"))
    fields_figure(compared, cot, judges, output_path("fig_fields_conditions"))
    timeline_figure(pd.read_parquet(arguments.papers, columns=["group", "month"]), output_path("fig_scitide_timeline"))
    paired_ideas, scores = single_model_pairs(main_metrics, arguments.setup, list(judges))
    field_structure_figure(paired_ideas, output_path("fig_field_structure"))
    structure_figure(paired_ideas, output_path("fig_structure"))
    concepts_figure(pd.read_csv(os.path.join(arguments.concepts, "paired.csv")),
                    pd.read_csv(os.path.join(arguments.concepts, "sets.csv")),
                    output_path("fig_concepts_appendix_four"))
    condition_differences_figure(compared, cot["scores"], judges, arguments.setup,
                                 output_path("fig_condition_differences"))
    length_figure(pd.read_csv(os.path.join(arguments.length, "length.csv")), arguments.setup, judges,
                  output_path("fig_length_appendix"))
    model_differences_figure(value_lists[0], cot, judges, output_path("fig_model_differences"))
    models_structure_figure(rows, output_path("fig_models_structure"))
    field_criteria_figure(scores, judges, output_path("fig_field_criteria"))
    months_figure(compared, cot, judges, output_path("fig_months_conditions"))
    failures_figure(pd.read_csv(os.path.join(arguments.rejections, "by_field.csv")),
                    pd.read_csv(os.path.join(arguments.rejections, "by_model_field.csv")),
                    output_path("fig_failures_fields"))
    print(f"14 figures -> {arguments.out}")


if __name__ == "__main__":
    main()
