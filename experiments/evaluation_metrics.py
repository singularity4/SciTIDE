"""Evaluation metrics of the generated ideas.

Collect the answers of the models and the judges into three tables:
    ideas.jsonl, ideas.csv      one row per generation call: the parsed idea (none for a failed call), the number of
                                cited abstracts, the number of reasoning steps (opus55_steps), and the number of words
                                in the idea and in its method
    scores.csv                  one row per rating: the seven scores and the number of unsupported statements

statistical_analysis.py and temporal_similarity.py use these tables.

Usage:
    python evaluation_metrics.py --runs RUN [RUN ...] --out NEW_FOLDER

Requirements: numpy, pandas, scikit-learn (for data_load.py)
"""

import argparse
import csv
import json
import os

import data_load


# ---------------------------------------------------------------- ideas and scores on the evaluation criteria

def collect_ideas(run, setups=None):
    """Return one record per generation call of a run (for the given setups), with the parsed idea and its structure."""
    ideas = []
    for generation_call in data_load.generation_calls(run):
        parts = data_load.GENERATION_CALL_PATTERN.match(generation_call).groupdict()
        if setups and parts["setup"] not in setups:
            continue
        raw = data_load.read_json(os.path.join(run, "gen", generation_call + ".raw.json"))
        parsed_path = os.path.join(run, "gen", generation_call + ".parsed.json")
        parsed = data_load.read_json(parsed_path) if os.path.exists(parsed_path) else None
        idea = (parsed or {}).get("idea") or {}
        steps = (parsed or {}).get("steps") or []
        ideas.append({
            "call": generation_call, "field": parts["field"], "month": parts["month"],
            "input_set": int(parts["input_set"]),
            "scaffold": parts["scaffold"], "setup": parts["setup"],
            "models": ";".join(sorted(raw.get("modelUsage") or {})), "parsed": parsed is not None,
            "idea": {key: idea.get(key) for key in data_load.IDEA_KEYS} if parsed else None,
            "steps": steps if parsed else None,
            "sources": len(idea.get("sources") or []) if parsed else "",
            "n_steps": len(steps) if parsed else "",
            "idea_words": (sum(data_load.word_count(idea.get(key)) for key in data_load.IDEA_TEXT_KEYS)
                           if parsed else ""),
            "method_words": data_load.word_count(idea.get("method")) if parsed else "",
            "run": run,
        })
    return ideas


def collect_run_ideas(runs, setups=None):
    """Return the records of the generation calls of several runs; a call that appears in more than one run is taken
    from the first."""
    ideas, seen = [], set()
    for run in runs:
        for idea in collect_ideas(run, setups):
            if idea["call"] not in seen:
                seen.add(idea["call"])
                ideas.append(idea)
    return ideas


def collect_scores(ideas):
    """Return one row per idea, judge and rating, with the seven scores and the unsupported statements."""
    rows = []
    answers_of_run = {}
    for idea in ideas:
        if not idea["parsed"]:
            continue
        folder = os.path.join(idea["run"], data_load.CRITERIA_FOLDER)
        if folder not in answers_of_run:
            answers_of_run[folder] = data_load.judge_answers(folder)
        for judge_part, name in answers_of_run[folder].get(idea["call"], []):
            judge, rating = judge_part.rsplit("_r", 1)
            answer = data_load.read_json(os.path.join(folder, name))
            statements = answer.get("unsupported_statements") or []
            rows.append({"call": idea["call"], "judge": judge, "rating": int(rating),
                         **{criterion: answer.get(criterion) for criterion in data_load.CRITERIA},
                         "unsupported": len(statements), "unsupported_text": " | ".join(map(str, statements))})
    return rows


# ---------------------------------------------------------------- output

def write_csv(path, rows, columns):
    """Write rows (dictionaries) to a new CSV file with the given columns."""
    with open(path, "x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Evaluation metrics of the generated ideas.")
    parser.add_argument("--runs", nargs="+", required=True,
                        help="run folders with inputs/, gen/ and the answers of the judges; a call found in several "
                             "folders is taken from the first")
    parser.add_argument("--out", required=True, help="new output folder (must not exist)")
    parser.add_argument("--setups", nargs="+", help="setups to include (default: all)")
    arguments = parser.parse_args()
    os.makedirs(arguments.out)

    ideas = collect_run_ideas(arguments.runs, arguments.setups)
    with open(os.path.join(arguments.out, "ideas.jsonl"), "x") as handle:
        for idea in ideas:
            record = {key: idea[key] for key in ["call", "field", "month", "input_set", "scaffold", "setup", "models",
                                                 "parsed", "idea", "steps"]}
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    write_csv(os.path.join(arguments.out, "ideas.csv"), ideas,
              ["call", "field", "month", "input_set", "scaffold", "setup", "models", "parsed", "sources", "n_steps",
               "idea_words", "method_words"])
    scores = collect_scores(ideas)
    write_csv(os.path.join(arguments.out, "scores.csv"), scores,
              ["call", "judge", "rating"] + data_load.CRITERIA + ["unsupported", "unsupported_text"])
    print(f"{len(ideas)} generation calls ({sum(idea['parsed'] for idea in ideas)} ideas read), "
          f"{len(scores)} answers on the evaluation criteria -> {arguments.out}")


if __name__ == "__main__":
    main()
