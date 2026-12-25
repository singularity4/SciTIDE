"""Temporal similarity of the generated ideas to published papers (Tables IV and VI).

The papers labelled by the two judges (run_judges.py --stages similarity) are ranked together by cosine similarity,
without the input abstracts of the idea, and the 5 and 50 most similar papers are kept. An idea is excluded when an
unlabelled paper could belong to these papers or when a label is missing (temporal_coverage.csv).

Counts per idea and judge: papers labelled related, similar or different, and papers that both judges label similar.
SV-CoT and CoT are compared on the related papers per idea with the two-sided Wilcoxon signed-rank test over the pairs
of ideas of the same input set and model (p values not corrected).

Output: temporal_labels.csv, temporal_ranking.csv, temporal_coverage.csv, temporal_ideas.csv, related.csv (Table VI),
labels.csv (Table IV), similar_both.csv, summary.md

Usage:
    python temporal_similarity.py --similarity SIMILARITY_OUTPUT --metrics METRICS --out NEW_FOLDER

Requirements: numpy, pandas, scipy, scikit-learn (for data_load.py)
"""

import argparse
import os
import re

import numpy as np
import pandas as pd

import data_load
from evaluation_metrics import write_csv
from statistical_analysis import KEYS, markdown, paired_test, pairs_of

TEMPORAL_JUDGES = ["opus56", "sonnet56"]
PAPER_COUNTS = (5, 50)              # 5 papers in the main evaluation, 50 in the sensitivity analysis
LABEL_COLUMNS = ["call", "judge", "period", "period_rank", "arxiv_id", "month", "cosine", "input", "label"]
SIMILARITY_FILE = re.compile(r"^(?P<call>.+)_(?P<period>[PF])_b(?P<group>\d{2})\.json$")


# ---------------------------------------------------------------- labels of the judges

def label_rows(generation_call, judge, papers, labels):
    """Return one row per paper of a judge call with the judge's label (empty if missing)."""
    return [{"call": generation_call, "judge": judge, "period": paper["set"], "period_rank": paper["rank"],
             "arxiv_id": paper["arxiv_id"], "month": paper["month"], "cosine": paper["cos"],
             "input": bool(paper["input"]), "label": labels.get(str(paper["n"]), "")} for paper in papers]


def collect_similarity_labels(folder):
    """Read the labels of the similarity judges from the folders candidates/ and judge/."""
    rows = []
    for name in sorted(os.listdir(os.path.join(folder, "candidates"))):
        match = SIMILARITY_FILE.match(name)
        if not match:
            continue
        papers = data_load.read_json(os.path.join(folder, "candidates", name))
        for judge in TEMPORAL_JUDGES:
            answer = os.path.join(folder, "judge", f"{name[: -len('.json')]}__{judge}.parsed.json")
            if os.path.exists(answer):
                rows += label_rows(match["call"], judge, papers, data_load.read_json(answer))
    return rows


# ---------------------------------------------------------------- joint ranking and counts

def joint_ranking(labels, largest_count):
    """Rank the labelled papers of each idea, without its input abstracts, by cosine similarity (ties by arXiv
    identifier) and keep the first largest_count. Also returns the lowest labelled cosine similarity of each period."""
    papers = labels.drop_duplicates(["call", "arxiv_id"])[["call", "arxiv_id", "month", "cosine", "period",
                                                           "period_rank", "input"]]
    last_labelled = papers.groupby(["call", "period"])["cosine"].min().unstack()
    others = papers[~papers.input].sort_values(["call", "cosine", "arxiv_id"], ascending=[True, False, True])
    others = others.assign(joint_rank=others.groupby("call").cumcount() + 1)
    return others[others.joint_rank <= largest_count].drop(columns="input"), last_labelled


def ranking_coverage(ranking, last_labelled, labels, paper_counts):
    """List the ideas whose ranking of paper_count papers may miss an unlabelled paper, and the ideas with a missing
    label among these papers, per judge."""
    rows = []
    for paper_count in paper_counts:
        part = ranking[ranking.joint_rank <= paper_count]
        last_cosine = part.groupby("call")["cosine"].min()
        papers_ranked = part.groupby("call").size()
        for generation_call in sorted(set(ranking.call)):
            complete = papers_ranked.get(generation_call, 0) == paper_count and all(
                last_cosine[generation_call] > last_labelled.at[generation_call, period]
                for period in last_labelled.columns if not np.isnan(last_labelled.at[generation_call, period]))
            if not complete:
                rows.append({"paper_count": paper_count, "call": generation_call, "judge": "",
                             "reason": "ranking incomplete"})
        merged = part.merge(labels[["call", "judge", "arxiv_id", "label"]], on=["call", "arxiv_id"])
        expected = {judge: set(part.call) for judge in TEMPORAL_JUDGES}
        for (judge, generation_call), group in merged.groupby(["judge", "call"]):
            if len(group) == papers_ranked[generation_call] and (group.label != "").all():
                expected[judge].discard(generation_call)
        for judge, generation_calls in expected.items():
            rows += [{"paper_count": paper_count, "call": generation_call, "judge": judge,
                      "reason": "missing label"} for generation_call in sorted(generation_calls)]
    return pd.DataFrame(rows, columns=["paper_count", "call", "judge", "reason"])


def ranking_with_labels(ranking, labels):
    """Add one label column per judge (for example label_opus56) to the joint ranking."""
    wide = labels.pivot_table(index=["call", "arxiv_id"], columns="judge", values="label", aggfunc="first")
    wide.columns = [f"label_{judge}" for judge in wide.columns]
    return ranking.merge(wide.reset_index(), on=["call", "arxiv_id"], how="left")


def temporal_counts(ranked, coverage, ideas, paper_counts):
    """Count the related, similar and different papers, and the papers both judges label similar, among the paper_count
    most similar papers of each idea, per judge. Ideas listed in the coverage table are excluded."""
    rows = []
    for paper_count in paper_counts:
        part = ranked[ranked.joint_rank <= paper_count]
        excluded = coverage[coverage.paper_count == paper_count]
        both = (part[f"label_{TEMPORAL_JUDGES[0]}"] == "similar") & (part[f"label_{TEMPORAL_JUDGES[1]}"] == "similar")
        similar_both = both.groupby(part.call).sum()
        for judge in TEMPORAL_JUDGES:
            left_out = set(excluded[(excluded.reason == "ranking incomplete") | (excluded.judge == judge)].call)
            labels = part[f"label_{judge}"]
            for generation_call, group in labels.groupby(part.call):
                if generation_call in left_out:
                    continue
                rows.append({"call": generation_call, "judge": judge, "paper_count": paper_count,
                             "related": int((group == "related").sum()),
                             "similar": int((group == "similar").sum()),
                             "different": int((group == "different").sum()),
                             "similar_both": int(similar_both.get(generation_call, 0))})
    counts = pd.DataFrame(rows)
    return counts.merge(ideas[["call", "scaffold"] + KEYS], on="call")


# ---------------------------------------------------------------- SV-CoT against CoT: Tables IV and VI

def temporal_related_table(counts):
    """Compare the number of related papers per idea between SV-CoT and CoT, per judge, number of papers and model
    (Table VI)."""
    rows = []
    for (judge, paper_count, setup), group in counts.groupby(["judge", "paper_count", "setup"]):
        wide = pairs_of(group, ["related"])
        rows.append({"judge": judge, "paper_count": paper_count, "setup": setup,
                     **paired_test(wide[("related", "sv_cot")], wide[("related", "cot")], "sv_cot", "cot")})
    return pd.DataFrame(rows)


def temporal_label_table(counts):
    """Sum the labels of the most similar papers over the paired ideas, per judge, number of papers, model and scaffold
    (Table IV)."""
    rows = []
    for (judge, paper_count, setup), group in counts.groupby(["judge", "paper_count", "setup"]):
        wide = pairs_of(group, ["similar", "related", "different"])
        for scaffold in ["cot", "sv_cot"]:
            rows.append({"judge": judge, "paper_count": paper_count, "setup": setup, "scaffold": scaffold,
                         "ideas": len(wide),
                         **{label: int(wide[(label, scaffold)].sum())
                            for label in ["similar", "related", "different"]}})
    return pd.DataFrame(rows)


def temporal_similar_both_table(counts):
    """Count the ideas with a paper that both judges label similar, and the number of such papers, per number of papers,
    model and scaffold."""
    one_judge = counts[counts.judge == counts.judge.min()]
    return (one_judge.groupby(["paper_count", "setup", "scaffold"])
            .agg(ideas=("call", "size"),
                 ideas_with_similar_both=("similar_both", lambda values: int((values > 0).sum())),
                 papers=("similar_both", "sum")).reset_index())


def main():
    parser = argparse.ArgumentParser(description="Temporal similarity of the generated ideas.")
    parser.add_argument("--similarity", required=True, help="output folder of run_judges.py --stages similarity")
    parser.add_argument("--metrics", required=True, help="output folder of evaluation_metrics.py (ideas.csv)")
    parser.add_argument("--out", required=True, help="new output folder (must not exist)")
    arguments = parser.parse_args()
    out = arguments.out
    os.makedirs(out)

    write_csv(os.path.join(out, "temporal_labels.csv"), collect_similarity_labels(arguments.similarity), LABEL_COLUMNS)
    labels = pd.read_csv(os.path.join(out, "temporal_labels.csv"), dtype={"arxiv_id": str}, keep_default_na=False)
    labels["cosine"] = labels["cosine"].astype(float)
    labels["input"] = labels["input"].astype(str) == "True"
    ranking, last_labelled = joint_ranking(labels, max(PAPER_COUNTS))
    coverage = ranking_coverage(ranking, last_labelled, labels, PAPER_COUNTS)
    coverage.to_csv(os.path.join(out, "temporal_coverage.csv"), index=False)
    ranked = ranking_with_labels(ranking, labels)
    ranked.to_csv(os.path.join(out, "temporal_ranking.csv"), index=False)
    ideas = pd.read_csv(os.path.join(arguments.metrics, "ideas.csv"))
    temporal_counts(ranked, coverage, ideas, PAPER_COUNTS).to_csv(os.path.join(out, "temporal_ideas.csv"), index=False)

    counts = pd.read_csv(os.path.join(out, "temporal_ideas.csv"))
    coverage = pd.read_csv(os.path.join(out, "temporal_coverage.csv"))
    tables = {"related": temporal_related_table(counts), "labels": temporal_label_table(counts),
              "similar_both": temporal_similar_both_table(counts)}
    for name, table in tables.items():
        table.to_csv(os.path.join(out, f"{name}.csv"), index=False, float_format="%.4f", mode="x")
    sections = [
        ("Related papers among the most similar papers, SV-CoT against CoT (paired by input set; p: Wilcoxon, zsplit, "
         "uncorrected)", markdown(tables["related"], ["judge", "paper_count", "setup", "pairs", "cot", "sv_cot",
                                                      "difference", "higher", "same", "lower", "p"])),
        ("Labels of the most similar papers, summed over the ideas of the pairs", markdown(tables["labels"])),
        ("Papers that both judges label similar, all ideas", markdown(tables["similar_both"])),
        ("Coverage exceptions (left out of the counts)",
         markdown(coverage) if len(coverage) else "None: every ranking is complete and every paper is labelled."),
    ]
    with open(os.path.join(out, "summary.md"), "x") as handle:
        handle.write("\n\n".join(f"## {name}\n\n{body}" for name, body in sections) + "\n")
    print(f"{len(labels)} labels ({len(coverage)} coverage exceptions), {counts.call.nunique()} ideas -> {out}")


if __name__ == "__main__":
    main()
