r"""Evaluation of the generated ideas by two LLM judges (Claude Opus 5.6 and Claude Sonnet 5.6).

The judges see the title, research question, method, hypothesis and cited abstracts of each parsed idea, but not its
reasoning steps. Each call runs in a new session of the Claude Code command line without tools.

Evaluation criteria (prompts/judge_evaluation_criteria.txt): each call sends the prompt, the ten numbered titles and
abstracts of the input set, and the idea. The judge scores grounding, feasibility, clarity, coherence, specificity,
motivation and novelty from 1 to 10 and lists the statements not supported by the cited abstracts. Each judge rates
every idea twice.

Temporal similarity (prompts/judge_similarity.txt): the papers most similar to the idea in 2021-2024 (P) and in 2025
(F), including its input abstracts, are split into groups of five in order of similarity. Each call sends the prompt,
the idea, and the titles and abstracts of one group without their dates. The judge labels each paper as similar,
related or different. temporal_similarity.py ranks the labelled papers of both periods together, without the input
abstracts.

Output (calls named <field>_<month>_s<set>_<scaffold>_<setup>):
    RUN/rubric/<call>__<judge>_r<rating>.raw.json, .parsed.json    scores (rubric/ is the name in the stored runs)
    RUN/sent/criteria_<call>.txt                                   text of each call
    OUT/candidates/<call>_<period>_b<k>.json                       papers of group k
    OUT/sent/similarity_<call>_<period>_b<k>.txt                   text of each call
    OUT/judge/<call>_<period>_b<k>__<judge>.raw.json, .parsed.json labels of group k
    RUN/logs/, OUT/logs/                                           progress of the run

Usage:
    python run_judges.py --papers papers.parquet --run RUN --empty EMPTY_FOLDER
    python run_judges.py --papers papers.parquet --run RUN --empty EMPTY_FOLDER --stages similarity \
        --setups opus55 --scaffolds sv_cot cot --similarity-out OUT

Requirements: numpy, pandas, scikit-learn, and the Claude Code command line (claude), signed in
"""

import argparse
import concurrent.futures
import json
import pathlib
import time

import data_load
from run_experiments import ROUNDS, SCAFFOLDS, SETUPS, WORKERS, ModelCaller, is_settled, write_atomic

JUDGES = {"opus56": "claude-opus-5-6", "sonnet56": "claude-sonnet-5-6"}
RATINGS_PER_JUDGE = 2
STAGES = ["criteria", "similarity"]
PERIODS = ("P", "F")


def criteria_call_text(field, input_set, idea, titles, abstracts):
    """Return the text of a call on the evaluation criteria: the prompt with the field name, the ten numbered titles and
    abstracts of the input set, and the idea in JSON format."""
    prompt = data_load.read_prompt("judge_evaluation_criteria").replace("FIELD", data_load.FIELD_NAMES[field])
    return (prompt + "\n\nAbstracts:\n\n" + data_load.numbered_abstracts(input_set, titles, abstracts)
            + "\n\nResearch idea:\n" + json.dumps(idea, ensure_ascii=False))


def similarity_call_text(idea, papers, corpus):
    """Return the text of a temporal similarity call: the prompt, the idea without its sources, and the numbered titles
    and abstracts of a group of five papers."""
    numbered_papers = "\n\n".join(f"[{paper['n']}] {paper['title']}\n"
                                  f"{data_load.collapse_whitespace(corpus.abstract[paper['row']])}"
                                  for paper in papers)
    return (data_load.read_prompt("judge_similarity") + "\n\nResearch idea:\n"
            + json.dumps({key: idea[key] for key in data_load.IDEA_TEXT_KEYS}, ensure_ascii=False)
            + "\n\nAbstracts:\n\n" + numbered_papers)


def read_idea(run, generation_call):
    """Return the title, research question, method, hypothesis and sources of a generated idea."""
    generated = data_load.read_json(pathlib.Path(run) / "gen" / f"{generation_call}.parsed.json").get("idea") or {}
    return {key: generated.get(key) for key in data_load.IDEA_KEYS}


def answered_calls(run, scaffolds, setups):
    """Return the generation calls with a parsed idea as (call, field, input set), in the order of the rounds."""
    calls = []
    for month, set_number in ROUNDS:
        for field in data_load.FIELD_NAMES:
            key = data_load.input_set_key(field, month, set_number)
            for scaffold in scaffolds:
                for setup in setups:
                    generation_call = f"{key}_{scaffold}_{setup}"
                    if (pathlib.Path(run) / "gen" / f"{generation_call}.parsed.json").exists():
                        calls.append((generation_call, field, key))
    return calls


def criteria_calls(caller, generation_call, field, key, titles, abstracts):
    """Write the text of the calls on the evaluation criteria for one idea. Returns the judge calls that still need an
    answer."""
    idea = read_idea(caller.folder, generation_call)
    input_set = data_load.read_input_set(caller.folder, key)
    text = criteria_call_text(field, input_set, idea, titles, abstracts)
    write_atomic(caller.folders["sent"] / f"criteria_{generation_call}.txt", text)
    calls = []
    for judge, model in JUDGES.items():
        for rating in range(1, RATINGS_PER_JUDGE + 1):
            stem = caller.folders[data_load.CRITERIA_FOLDER] / f"{generation_call}__{judge}_r{rating}"
            if not is_settled(stem):
                calls.append((model, text, stem))
    return calls


def run_criteria_evaluation(arguments, scaffolds, setups, titles, abstracts):
    """Score every idea of the run on the seven evaluation criteria, twice by each judge."""
    caller = ModelCaller(arguments.run, arguments.empty, [data_load.CRITERIA_FOLDER])
    caller.log("start the judges on the evaluation criteria")
    caller.preflight(JUDGES)
    calls = []
    for generation_call, field, key in answered_calls(arguments.run, scaffolds, setups):
        if not caller.stop_reason:
            calls += criteria_calls(caller, generation_call, field, key, titles, abstracts)
    with concurrent.futures.ThreadPoolExecutor(WORKERS) as executor:
        judged = caller.run_calls(executor, calls)
    caller.log(f"end: {caller.stop_reason or 'normal'}; answers read {judged}/{len(calls)}; "
               f"elapsed {(time.time() - caller.start) / 60:.1f} min")


def run_similarity_evaluation(arguments, scaffolds, setups, similarity):
    """Select the most similar papers of each idea per period and send them to both judges in groups of five (output in
    --similarity-out)."""
    papers_per_period = arguments.similarity_papers
    group_count = papers_per_period // data_load.PAPERS_PER_GROUP_AND_PERIOD
    caller = ModelCaller(arguments.similarity_out, arguments.empty, ["candidates", "judge"])
    run = pathlib.Path(arguments.run)
    caller.log(f"start temporal similarity with {papers_per_period} papers per period ({group_count} groups)")
    generation_calls = sorted(answered_calls(run, scaffolds, setups))
    texts = {}
    for generation_call, _, key in generation_calls:
        idea = read_idea(run, generation_call)
        input_set = data_load.read_input_set(run, key)
        ranked = similarity.most_similar(idea, set(input_set.arxiv_id), papers_per_period)
        for period in PERIODS:
            for group_number in range(1, group_count + 1):
                papers = data_load.similarity_group(ranked, period, group_number)
                name = f"{generation_call}_{period}_b{group_number:02d}"
                write_atomic(caller.folders["candidates"] / f"{name}.json",
                             json.dumps(papers, indent=1, ensure_ascii=False))
                text = similarity_call_text(idea, papers, similarity.corpus)
                write_atomic(caller.folders["sent"] / f"similarity_{name}.txt", text)
                texts[(generation_call, period, group_number)] = text
    caller.log(f"call texts written: {len(generation_calls)} ideas, {len(texts)} groups")
    caller.preflight(JUDGES)
    calls = [(model, texts[(generation_call, period, group_number)],
              caller.folders["judge"] / f"{generation_call}_{period}_b{group_number:02d}__{judge}")
             for group_number in range(1, group_count + 1) for generation_call, _, _ in generation_calls
             for period in PERIODS for judge, model in JUDGES.items()]
    calls = [call for call in calls if not is_settled(call[2])]
    with concurrent.futures.ThreadPoolExecutor(WORKERS) as executor:
        judged = caller.run_calls(executor, calls)
    caller.log(f"end: {caller.stop_reason or 'normal'}; answers read {judged}/{len(calls)}; "
               f"elapsed {(time.time() - caller.start) / 60:.1f} min")


def main():
    parser = argparse.ArgumentParser(
        description="LLM judges of the generated ideas: evaluation criteria and temporal similarity.")
    parser.add_argument("--papers", required=True, help="papers.parquet of the SciTIDE corpus")
    parser.add_argument("--run", required=True, help="run folder of run_experiments.py")
    parser.add_argument("--empty", required=True, help="empty working folder of the model calls")
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=["criteria"],
                        help="criteria: the evaluation criteria; similarity: the temporal similarity")
    parser.add_argument("--scaffolds", nargs="+", choices=SCAFFOLDS, default=SCAFFOLDS)
    parser.add_argument("--setups", nargs="+", choices=list(SETUPS), default=list(SETUPS))
    parser.add_argument("--similarity-papers", type=int, default=50,
                        help="papers per period labelled by the temporal similarity judges (a multiple of 5)")
    parser.add_argument("--similarity-out", help="new output folder of the temporal similarity evaluation")
    arguments = parser.parse_args()
    if arguments.similarity_papers % data_load.PAPERS_PER_GROUP_AND_PERIOD:
        parser.error("--similarity-papers must be a multiple of 5")
    if "similarity" in arguments.stages and (arguments.stages != ["similarity"] or not arguments.similarity_out):
        parser.error("temporal similarity: use --stages similarity and --similarity-out")
    scaffolds = [scaffold for scaffold in SCAFFOLDS if scaffold in arguments.scaffolds]
    setups = [setup for setup in SETUPS if setup in arguments.setups]

    papers = data_load.load_papers(arguments.papers)
    if arguments.stages == ["similarity"]:
        run_similarity_evaluation(arguments, scaffolds, setups, data_load.TfidfSimilarity(papers))
    else:
        titles, abstracts = dict(zip(papers.arxiv_id, papers.title)), dict(zip(papers.arxiv_id, papers.abstract))
        run_criteria_evaluation(arguments, scaffolds, setups, titles, abstracts)


if __name__ == "__main__":
    main()
