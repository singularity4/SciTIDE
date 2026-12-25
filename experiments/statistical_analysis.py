"""Statistical comparison of the conditions.

The score of an idea is the mean of the two ratings of a judge. A pair consists of the ideas of two scaffolds for the
same input set and model. Paired differences: two-sided Wilcoxon signed-rank test, with a Bonferroni correction over
the 16 tests of a model (8 measures, 2 judges). Agreement: Spearman correlation. Differences between research domains
or months: Kruskal-Wallis test.

Commands:
    compare     a scaffold against a baseline (default SV-CoT against CoT): scores, structure of the ideas, agreement
                of the judges, research domains and months (Table III)
    length      comparison at equal idea length: regression on the word difference, and bins of 20 words with a
                permutation test (5,000 permutations, seed 2026 per test)
    gains       difference from CoT per criterion and condition for one model (Table V)
    rejections  outcome of every generation call; failed calls per condition, model and research domain

concept_level_metrics.py and temporal_similarity.py compare the concept-level metrics and the temporal similarity.

Usage:
    python statistical_analysis.py compare --metrics METRICS --out NEW_FOLDER [--compare sv_cot cot]
    python statistical_analysis.py length --metrics METRICS --out NEW_FOLDER
    python statistical_analysis.py gains --conditions NAME=STATISTICS ... --out NEW_FILE [--setup opus55]
    python statistical_analysis.py rejections --runs CONDITION=RUN=SCAFFOLD ... --out NEW_FOLDER

Requirements: numpy, pandas, scipy
"""

import argparse
import json
import os
import re

import numpy as np
import pandas as pd
from scipy.stats import kruskal, spearmanr, t as student_t, wilcoxon

CRITERIA = ["grounding", "feasibility", "clarity", "coherence", "specificity", "motivation", "novelty"]
MEASURES = CRITERIA + ["unsupported"]
STRUCTURE = ["sources", "idea_words", "method_words"]
KEYS = ["field", "month", "input_set", "setup"]
SET_KEYS = ["field", "month", "input_set"]
SETUPS = {"opus55": "Opus 5.5", "opus55_steps": "Opus 5.5, steps", "sonnet55": "Sonnet 5.5", "fable52": "Fable 5.2"}
FIELD_LABELS = {"ai": "AI", "ml": "ML", "si": "SI", "econ": "Econ"}
SEED, PERMUTATIONS = 2026, 5000
BIN_WORDS, MIN_PER_BIN = 20, 3
FAILURES = ["stop_not_completed", "safeguard_block", "api_error", "unparsed", "no_answer"]
CALL_PATTERN = re.compile(r"^(?P<field>[a-z]+)_(?P<month>\d{4}-\d{2})_(?P<set>s\d+)_(?P<scaffold>sv_cot|nocot|cot)_"
                          r"(?P<setup>[A-Za-z0-9_.-]+)$")
SAFEGUARD_DETAIL = re.compile(r"Details: `\[([^\]]+)\]`")


# ---------------------------------------------------------------- shared helpers

def paired_test(treatment_values, baseline_values, treatment, baseline):
    """Compare paired values of two scaffolds with the two-sided Wilcoxon signed-rank test. Returns the means, the mean
    difference (treatment minus baseline), the numbers of higher, equal and lower pairs, and the p value."""
    difference = treatment_values - baseline_values
    higher, same, lower = int((difference > 0).sum()), int((difference == 0).sum()), int((difference < 0).sum())
    p_value = (wilcoxon(treatment_values, baseline_values, zero_method="zsplit").pvalue
               if len(difference) and same < len(difference) else np.nan)
    return {"pairs": len(difference), baseline: baseline_values.mean(), treatment: treatment_values.mean(),
            "difference": difference.mean(), "higher": higher, "same": same, "lower": lower, "p": p_value}


def pairs_of(table, value_columns, keys=KEYS):
    """Place the values of the two scaffolds for the same input set and model side by side and drop incomplete pairs."""
    return table.pivot_table(index=keys, columns="scaffold", values=value_columns, aggfunc="first").dropna()


def idea_scores(ideas, ratings):
    """Return the mean of the two ratings per idea and judge, with the scaffold, field, month, input set and setup."""
    mean = ratings.groupby(["call", "judge"], as_index=False)[MEASURES].mean()
    return mean.merge(ideas[["call", "scaffold"] + KEYS], on="call")


def markdown(table, columns=None, digits=3, number_format="f"):
    """Format a table as Markdown with rounded numbers."""
    columns = list(table.columns) if columns is None else columns
    lines = ["| " + " | ".join(map(str, columns)) + " |", "|" + "---|" * len(columns)]
    for _, row in table[columns].iterrows():
        cells = [f"{value:.{digits}{number_format}}" if isinstance(value, float) else str(value) for value in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def read_metrics(folder, scaffolds):
    """Read ideas.csv and scores.csv of evaluation_metrics.py for the given scaffolds."""
    ideas = pd.read_csv(os.path.join(folder, "ideas.csv"))
    ideas = ideas[ideas.scaffold.isin(scaffolds)]
    ratings = pd.read_csv(os.path.join(folder, "scores.csv"))
    return ideas, ratings[ratings.call.isin(ideas.call)]


# ---------------------------------------------------------------- compare: scores and structure of the ideas

def paired_table(scores, treatment, baseline):
    """Run the paired test for every measure, model and judge, with the Bonferroni correction over the tests of a
    model."""
    rows = []
    for (setup, judge), group in scores.groupby(["setup", "judge"]):
        wide = pairs_of(group, MEASURES)
        for measure in MEASURES:
            rows.append({"setup": setup, "judge": judge, "measure": measure,
                         **paired_test(wide[(measure, treatment)], wide[(measure, baseline)], treatment, baseline)})
    table = pd.DataFrame(rows)
    table["p_bonferroni"] = (table["p"] * table.groupby("setup")["p"].transform("count")).clip(upper=1)
    return table


def listed_sources(group, treatment, baseline):
    """Return the numbers of cited abstracts of both ideas, for the pairs in which the baseline idea cites at least
    one."""
    wide = pairs_of(group, ["sources"])
    return wide[wide[("sources", baseline)] > 0]


def structure_table(ideas, treatment, baseline):
    """Run the paired test for the cited abstracts and the words of the idea and of its method, per model.
    sources_listed uses only the pairs in which the baseline idea cites at least one abstract."""
    rows = []
    for setup, group in ideas[ideas.parsed].groupby("setup"):
        for measure in STRUCTURE:
            wide = pairs_of(group, [measure])
            rows.append({"setup": setup, "measure": measure,
                         **paired_test(wide[(measure, treatment)], wide[(measure, baseline)], treatment, baseline)})
        listed = listed_sources(group, treatment, baseline)
        rows.append({"setup": setup, "measure": "sources_listed",
                     **paired_test(listed[("sources", treatment)], listed[("sources", baseline)], treatment, baseline)})
    return pd.DataFrame(rows)


def sources_by_field_table(ideas, treatment, baseline):
    """Return the mean difference in cited abstracts per research domain (pairs in which the baseline idea cites at
    least one abstract) and the Kruskal-Wallis test across domains."""
    rows = []
    for setup, group in ideas[ideas.parsed].groupby("setup"):
        listed = listed_sources(group, treatment, baseline)
        difference = listed[("sources", treatment)] - listed[("sources", baseline)]
        field_of_pair = difference.index.get_level_values("field")
        groups = {field: difference[field_of_pair == field] for field in sorted(set(field_of_pair))}
        test = kruskal(*groups.values())
        rows.append({"setup": setup, "pairs": len(difference), "kruskal_h": test.statistic, "kruskal_p": test.pvalue,
                     **{field: values.mean() for field, values in groups.items()}})
    return pd.DataFrame(rows)


def direction_table(scores, treatment, baseline):
    """Count the pairs in which the differences of both judges have the same sign, per model and measure."""
    rows = []
    first_judge, second_judge = sorted(scores.judge.unique())
    for setup, group in scores.groupby("setup"):
        wide = group.pivot_table(index=KEYS, columns=["judge", "scaffold"], values=MEASURES).dropna()
        for measure in MEASURES:
            first = wide[(measure, first_judge, treatment)] - wide[(measure, first_judge, baseline)]
            second = wide[(measure, second_judge, treatment)] - wide[(measure, second_judge, baseline)]
            rows.append({"setup": setup, "measure": measure, "pairs": len(wide),
                         "same_direction": int(((np.sign(first) == np.sign(second)) & (first != 0)).sum())})
    return pd.DataFrame(rows)


def agreement_table(scores):
    """Return the Spearman correlation between the scores of the two judges, per model and measure."""
    rows = []
    judges = sorted(scores.judge.unique())
    wide = scores.pivot_table(index=["call", "setup"], columns="judge", values=MEASURES).dropna()
    for setup in sorted(scores.setup.unique()):
        part = wide.xs(setup, level="setup")
        for measure in MEASURES:
            rows.append({"setup": setup, "measure": measure, "ideas": len(part), "judges": " vs ".join(judges),
                         "spearman": spearmanr(part[(measure, judges[0])], part[(measure, judges[1])]).statistic})
    return pd.DataFrame(rows)


def ratings_table(ratings):
    """Return the Spearman correlation between the two ratings of each judge."""
    if ratings["rating"].nunique() < 2:
        return pd.DataFrame(columns=["judge", "measure", "ideas", "spearman"])
    rows = []
    wide = ratings.pivot_table(index=["call", "judge"], columns="rating", values=MEASURES).dropna()
    for judge in sorted(ratings.judge.unique()):
        part = wide.xs(judge, level="judge")
        for measure in MEASURES:
            rows.append({"judge": judge, "measure": measure, "ideas": len(part),
                         "spearman": spearmanr(part[(measure, 1)], part[(measure, 2)]).statistic})
    return pd.DataFrame(rows)


def by_group_table(scores, group_column, treatment, baseline):
    """Return the mean paired difference per research domain or month and the Kruskal-Wallis test across them."""
    rows = []
    for (setup, judge), group in scores.groupby(["setup", "judge"]):
        wide = pairs_of(group, MEASURES)
        group_of_pair = wide.index.get_level_values(group_column)
        for measure in MEASURES:
            difference = wide[(measure, treatment)] - wide[(measure, baseline)]
            groups = {name: difference[group_of_pair == name] for name in sorted(set(group_of_pair))}
            test = kruskal(*groups.values()) if len(groups) > 1 else None
            rows.append({"setup": setup, "judge": judge, "measure": measure,
                         "kruskal_h": test.statistic if test else np.nan, "kruskal_p": test.pvalue if test else np.nan,
                         **{name: values.mean() for name, values in groups.items()}})
    return pd.DataFrame(rows)


def run_compare(arguments):
    """Compare a scaffold with a baseline and write the tables and summary.md."""
    treatment, baseline = arguments.compare
    ideas, ratings = read_metrics(arguments.metrics, [treatment, baseline])
    os.makedirs(arguments.out)
    scores = idea_scores(ideas, ratings)
    tables = {"paired": paired_table(scores, treatment, baseline),
              "structure": structure_table(ideas, treatment, baseline),
              "sources_fields": sources_by_field_table(ideas, treatment, baseline),
              "agreement": agreement_table(scores), "directions": direction_table(scores, treatment, baseline),
              "ratings": ratings_table(ratings),
              "fields": by_group_table(scores, "field", treatment, baseline),
              "months": by_group_table(scores, "month", treatment, baseline)}
    for name, table in tables.items():
        table.to_csv(os.path.join(arguments.out, f"{name}.csv"), index=False, float_format="%.4f", mode="x")
    counts = (ideas.groupby(["setup", "scaffold"])["parsed"].agg(["count", "sum"]).reset_index()
              .rename(columns={"count": "calls", "sum": "parsed"}))
    title = "SV-CoT against CoT" if (treatment, baseline) == ("sv_cot", "cot") else f"{treatment} against {baseline}"
    tested = ["pairs", baseline, treatment, "difference", "higher", "same", "lower", "p"]
    sections = [
        ("Ideas per setup and scaffold", markdown(counts, ["setup", "scaffold", "calls", "parsed"])),
        (f"{title} (paired by input set; p: Wilcoxon, zsplit; Bonferroni over 16 tests per setup)",
         markdown(tables["paired"], ["setup", "judge", "measure"] + tested + ["p_bonferroni"])),
        ("Structure of the ideas", markdown(tables["structure"], ["setup", "measure"] + tested)),
        ("Sources per research domain (pairs in which the baseline idea lists sources; Kruskal-Wallis)",
         markdown(tables["sources_fields"])),
        ("Agreement of the two judges (Spearman)",
         markdown(tables["agreement"], ["setup", "measure", "ideas", "spearman"])),
        ("Pairs in which both judges find a difference in the same direction", markdown(tables["directions"])),
        ("Rating 1 against rating 2", markdown(tables["ratings"], ["judge", "measure", "ideas", "spearman"])),
    ]
    with open(os.path.join(arguments.out, "summary.md"), "x") as handle:
        handle.write("\n\n".join(f"## {name}\n\n{body}" for name, body in sections) + "\n")
    print(f"{len(ideas)} ideas, {len(ratings)} ratings -> {arguments.out}")


# ---------------------------------------------------------------- length: the comparison at equal idea length

def adjusted_difference(score_difference, word_difference):
    """Regress the score difference on the word difference (per 100 words). Returns the intercept with its 95%
    confidence interval and p value."""
    design = np.column_stack([np.ones(len(word_difference)), word_difference / 100])
    coefficients = np.linalg.lstsq(design, score_difference, rcond=None)[0]
    residuals = score_difference - design @ coefficients
    degrees_of_freedom = len(score_difference) - 2
    covariance = (residuals @ residuals / degrees_of_freedom) * np.linalg.inv(design.T @ design)
    standard_error = np.sqrt(covariance[0, 0])
    margin = student_t.ppf(0.975, degrees_of_freedom) * standard_error
    p_value = 2 * student_t.sf(abs(coefficients[0] / standard_error), degrees_of_freedom)
    return coefficients[0], coefficients[0] - margin, coefficients[0] + margin, p_value


def matched_difference(words, values, is_treatment):
    """Compare ideas of similar length within bins of 20 words. Returns the weighted mean difference (treatment minus
    baseline), its permutation p value and the number of ideas used."""
    generator = np.random.default_rng(SEED)
    bins = (words // BIN_WORDS).astype(int)
    eligible = np.zeros(len(words), bool)
    for word_bin in np.unique(bins):
        members = bins == word_bin
        if (members & is_treatment).sum() >= MIN_PER_BIN and (members & ~is_treatment).sum() >= MIN_PER_BIN:
            eligible |= members
    if not eligible.any():
        return np.nan, np.nan, 0
    bins, values, is_treatment = bins[eligible], values[eligible], is_treatment[eligible]
    groups = [np.flatnonzero(bins == word_bin) for word_bin in np.unique(bins)]

    def statistic(labels):
        return sum(len(group) * (values[group][labels[group]].mean() - values[group][~labels[group]].mean())
                   for group in groups) / len(values)
    observed = statistic(is_treatment)
    exceed = 0
    for _ in range(PERMUTATIONS):
        labels = is_treatment.copy()
        for group in groups:
            labels[group] = generator.permutation(labels[group])
        exceed += abs(statistic(labels)) >= abs(observed) - 1e-12
    return observed, (exceed + 1) / (PERMUTATIONS + 1), int(eligible.sum())


def length_table(ideas, ratings):
    """Return the raw, length-adjusted and length-matched differences between SV-CoT and CoT per model, judge and
    measure."""
    scores = ratings.groupby(["call", "judge"], as_index=False)[MEASURES].mean()
    scores = scores.merge(ideas[["call", "scaffold", "setup", "idea_words"] + SET_KEYS], on="call")
    rows = []
    for (setup, judge), group in scores.groupby(["setup", "judge"]):
        wide = group.pivot_table(index=SET_KEYS, columns="scaffold", values=MEASURES + ["idea_words"]).dropna()
        word_difference = (wide[("idea_words", "sv_cot")] - wide[("idea_words", "cot")]).to_numpy()
        paired_sets = set(wide.index)
        paired_ideas = group[[key in paired_sets for key in zip(*(group[column] for column in SET_KEYS))]]
        is_treatment = (paired_ideas["scaffold"] == "sv_cot").to_numpy()
        for measure in MEASURES:
            score_difference = (wide[(measure, "sv_cot")] - wide[(measure, "cot")]).to_numpy()
            adjusted, low, high, adjusted_p = adjusted_difference(score_difference, word_difference)
            matched, matched_p, matched_ideas = matched_difference(paired_ideas["idea_words"].to_numpy(),
                                                                   paired_ideas[measure].to_numpy(), is_treatment)
            rows.append({"setup": setup, "judge": judge, "measure": measure, "pairs": len(score_difference),
                         "words_difference": word_difference.mean(), "raw": score_difference.mean(),
                         "adjusted": adjusted, "adjusted_low": low, "adjusted_high": high, "adjusted_p": adjusted_p,
                         "matched": matched, "matched_p": matched_p, "matched_ideas": matched_ideas})
    return pd.DataFrame(rows)


def run_length(arguments):
    """Compare SV-CoT and CoT at equal idea length and write length.csv and summary.md."""
    ideas = pd.read_csv(os.path.join(arguments.metrics, "ideas.csv"), dtype={"call": str})
    ideas = ideas[ideas.parsed & ideas.scaffold.isin(["sv_cot", "cot"])]
    os.makedirs(arguments.out)
    table = length_table(ideas, pd.read_csv(os.path.join(arguments.metrics, "scores.csv")))
    table.to_csv(os.path.join(arguments.out, "length.csv"), index=False, mode="x")
    columns = ["setup", "judge", "measure", "pairs", "raw", "adjusted", "adjusted_p", "matched", "matched_p",
               "matched_ideas"]
    with open(os.path.join(arguments.out, "summary.md"), "x") as handle:
        handle.write("# SV-CoT against CoT at equal idea length\n\n" + markdown(table, columns, 3, "g") + "\n")
    print(f"{len(table)} rows -> {arguments.out}")


# ---------------------------------------------------------------- gains: Table V

def signed(value, digits=2):
    """Format a difference with its sign for the LaTeX table; a difference that rounds to zero has no sign."""
    return f"${0:.{digits}f}$" if round(value, digits) == 0 else f"${value:+.{digits}f}$"


def gains_table(conditions, setup, judges):
    """Return Table V as a LaTeX tabular: the difference from CoT per criterion and condition for both judges, with *
    where it remains significant after the Bonferroni correction. Rows are ordered by the gain of the first condition
    with the first judge."""
    reference = conditions[0][1]
    reference = reference[(reference.setup == setup) & (reference.judge == judges[0])].set_index("measure")
    order = sorted(CRITERIA, key=lambda measure: -reference.loc[measure, "difference"]) + ["unsupported"]
    labels = {**{measure: measure.capitalize() for measure in CRITERIA}, "unsupported": "Unsupported statements"}
    lines = ["\\begin{tabular}{@{}l" + "r" * len(conditions) + "@{}}", "\\toprule",
             "Criterion & " + " & ".join(name for name, _ in conditions) + " \\\\", "\\midrule"]
    for measure in order:
        cells = []
        for _, paired in conditions:
            part = paired[(paired.setup == setup) & (paired.measure == measure)]
            results = [part[part.judge == judge].iloc[0] for judge in judges]
            cells.append(" / ".join(signed(result.difference) + ("*" if result.p_bonferroni < 0.05 else "\\phantom{*}")
                                    for result in results))
        lines.append(f"{labels[measure]} & " + " & ".join(cells) + " \\\\")
    return "\n".join(lines + ["\\bottomrule", "\\end{tabular}"]) + "\n"


def run_gains(arguments):
    """Write Table V for the given conditions to a LaTeX file."""
    conditions = []
    for item in arguments.conditions:
        name, statistics = item.split("=", 1)
        conditions.append((name, pd.read_csv(os.path.join(statistics, "paired.csv"))))
    with open(arguments.out, "x") as handle:
        handle.write(gains_table(conditions, arguments.setup, arguments.judges))
    print(f"{len(conditions)} conditions -> {arguments.out}")


# ---------------------------------------------------------------- rejections: outcome of every generation call

def outcome_of(raw, parsed):
    """Classify the outcome of a generation call from its stored output and whether its answer was parsed."""
    if "result" not in raw and "is_error" not in raw:
        return "no_answer"
    answer = raw.get("result") or ""
    if raw.get("is_error"):
        return "safeguard_block" if answer.startswith("API Error") and "safeguards" in answer else "api_error"
    if raw.get("safety_stops"):
        return "stop_completed" if parsed else "stop_not_completed"
    return "success" if parsed else "unparsed"


def call_rows(folder, source):
    """Return one row per stored generation call of a run (folder gen/)."""
    rows = []
    for name in sorted(os.listdir(folder)):
        if not name.endswith(".raw.json"):
            continue
        call_name = name[: -len(".raw.json")]
        with open(os.path.join(folder, name)) as handle:
            text = handle.read()
        try:
            raw = json.loads(text) if text.strip() else {}
        except ValueError:
            raw = {}
        answer = raw.get("result") or ""
        outcome = outcome_of(raw, os.path.exists(os.path.join(folder, call_name + ".parsed.json")))
        parts = CALL_PATTERN.match(call_name)
        parts = parts.groupdict() if parts else {}
        usage = raw.get("modelUsage") or {}
        detail = SAFEGUARD_DETAIL.search(answer)
        rows.append({
            "source": source, "call": call_name,
            "field": parts.get("field", ""), "month": parts.get("month", ""), "input_set": parts.get("set", ""),
            "scaffold": parts.get("scaffold", ""), "setup": parts.get("setup", ""),
            "models_answered": ";".join(sorted(usage)), "outcome": outcome,
            "safety_stops": raw.get("safety_stops", ""), "turns": raw.get("num_turns", ""),
            "safeguard_detail": detail.group(1) if detail else "",
            "duration_s": (round(raw["duration_ms"] / 1000, 1) if isinstance(raw.get("duration_ms"), (int, float))
                           else ""),
            "output_tokens": (sum((value or {}).get("outputTokens", 0) or 0 for value in usage.values())
                              if usage else ""),
            "answer_chars": len(answer),
            "answer_start": "" if outcome in ("success", "stop_completed") else " ".join(answer[:300].split()),
        })
    return rows


def failure_counts(table, keys):
    """Count the calls and the failed calls, grouped by the given keys."""
    return table.groupby(keys, sort=False).agg(calls=("failed", "size"), failed=("failed", "sum")).reset_index()


def run_rejections(arguments):
    """Classify every generation call of the runs and count the failed calls per condition, model and field. Each run is
    given as CONDITION=RUN=SCAFFOLD; only the calls of that scaffold are counted, so that CoT calls shared by several
    runs are counted once."""
    os.makedirs(arguments.out)
    frames = []
    for item in arguments.runs:
        condition, run, scaffold = item.split("=")
        calls = pd.DataFrame(call_rows(os.path.join(run, "gen"), os.path.basename(os.path.normpath(run))))
        frames.append(calls[calls.scaffold == scaffold].assign(condition=condition))
    calls = pd.concat(frames, ignore_index=True)
    calls["failed"] = calls.outcome.isin(FAILURES)
    calls.to_csv(os.path.join(arguments.out, "calls.csv"), index=False, mode="x")
    by_field = failure_counts(calls, ["condition", "field"])
    by_field["field"] = by_field.field.map(FIELD_LABELS)
    by_model_field = failure_counts(calls, ["setup", "field"])
    by_model_field["setup"] = by_model_field.setup.map(SETUPS)
    by_model_field["field"] = by_model_field.field.map(FIELD_LABELS)
    kinds = calls[calls.failed].groupby(["condition", "setup", "outcome"]).size().rename("calls").reset_index()
    kinds["setup"] = kinds.setup.map(SETUPS)
    for name, frame in [("by_field", by_field), ("by_model_field", by_model_field), ("kinds", kinds)]:
        frame.to_csv(os.path.join(arguments.out, f"{name}.csv"), index=False, mode="x")
    lines = ["# Rejection statistics", "", f"Generation calls: {len(calls)}, failed {int(calls.failed.sum())}.", "",
             "## Kinds of failure", "", markdown(kinds), "",
             "## Generation, per condition and field", "", markdown(by_field), "",
             "## Generation, per model and field (all conditions)", "", markdown(by_model_field), ""]
    with open(os.path.join(arguments.out, "summary.md"), "x") as handle:
        handle.write("\n".join(lines))
    print(f"{len(calls)} calls -> {arguments.out}")


def main():
    parser = argparse.ArgumentParser(description="Statistical comparison of the conditions.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ["compare", "length"]:
        command = commands.add_parser(name)
        command.add_argument("--metrics", required=True, help="output folder of evaluation_metrics.py")
        command.add_argument("--out", required=True, help="new output folder (must not exist)")
        if name == "compare":
            command.add_argument("--compare", nargs=2, default=["sv_cot", "cot"], metavar=("TREATMENT", "BASELINE"))
    gains = commands.add_parser("gains")
    gains.add_argument("--conditions", nargs="+", required=True, metavar="NAME=STATISTICS",
                       help="condition name and the output folder of the compare command")
    gains.add_argument("--setup", default="opus55")
    gains.add_argument("--judges", nargs=2, default=["opus56", "sonnet56"])
    gains.add_argument("--out", required=True, help="new LaTeX file")
    rejections = commands.add_parser("rejections")
    rejections.add_argument("--runs", nargs="+", required=True, metavar="CONDITION=RUN=SCAFFOLD")
    rejections.add_argument("--out", required=True, help="new output folder (must not exist)")
    arguments = parser.parse_args()
    {"compare": run_compare, "length": run_length, "gains": run_gains,
     "rejections": run_rejections}[arguments.command](arguments)


if __name__ == "__main__":
    main()
