"""Shared functions for the SciTIDE experiments.

Load the corpus and the prompts, sample the input sets, and rank the papers by their TF-IDF cosine similarity to an
idea.

Input sets: for each field and month of 2024, 20 papers are drawn at random (seed 2027) and split into two sets of 10,
sorted by submission date (96 sets, 960 papers).

Most similar papers: the papers with the highest TF-IDF cosine similarity to the idea (title and abstract), ranked
separately for 2021-2024 and for 2025.

Usage (writes the input sets to RUN/inputs/):
    python data_load.py --papers papers.parquet --run RUN

Requirements: numpy, pandas, scikit-learn
"""

import argparse
import json
import os
import pathlib
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer

PROMPT_FOLDER = pathlib.Path(__file__).resolve().parent / "prompts"
# Folder with the scores on the evaluation criteria; the stored runs of the paper use this name
CRITERIA_FOLDER = "rubric"
FIELDS = {"ai": "artificial_intelligence", "ml": "machine_learning", "si": "social_information_networks",
          "econ": "economics"}
FIELD_NAMES = {"ai": "artificial intelligence", "ml": "machine learning", "si": "social and information networks",
               "econ": "economics"}
MONTHS = [f"2024-{month:02d}" for month in range(1, 13)]
INPUT_SEED, SETS_PER_MONTH, SET_SIZE = 2027, 2, 10
PAPERS_PER_GROUP_AND_PERIOD = 5
IDEA_KEYS = ["title", "research_question", "method", "hypothesis", "sources"]
IDEA_TEXT_KEYS = IDEA_KEYS[:4]
CRITERIA = ["grounding", "feasibility", "clarity", "coherence", "specificity", "motivation", "novelty"]
GENERATION_CALL_PATTERN = re.compile(r"^(?P<field>[a-z]+)_(?P<month>\d{4}-\d{2})_s(?P<input_set>\d+)_"
                                     r"(?P<scaffold>sv_cot|nocot|cot)_(?P<setup>[A-Za-z0-9_.-]+)$")


def collapse_whitespace(text):
    """Replace repeated spaces, tabs and line breaks in a text with a single space."""
    return " ".join(str(text).split())


def word_count(text):
    """Return the number of words in a text."""
    return len(str(text or "").split())


def read_prompt(name):
    """Return the text of prompts/<name>.txt without its final line break."""
    text = (PROMPT_FOLDER / f"{name}.txt").read_text()
    return text[:-1] if text.endswith("\n") else text


def load_papers(path, columns=("arxiv_id", "group", "month", "title", "abstract")):
    """Load papers.parquet (default columns: arxiv_id, group, month, title, abstract)."""
    return pd.read_parquet(path, columns=list(columns))


def input_set_key(field, month, set_number):
    """Return the name of an input set, for example ai_2024-01_s1."""
    return f"{field}_{month}_s{set_number}"


def sample_input_sets(papers, inputs_folder):
    """Sample the 96 input sets and save each as inputs/input_<field>_<month>_s<set>.csv. Returns the number of
    available papers per field and month."""
    inputs_folder.mkdir(parents=True, exist_ok=False)
    pool_sizes, set_count = {}, 0
    for field, group in FIELDS.items():
        for month in MONTHS:
            pool = papers[(papers.group == group) & (papers.month == month)]
            pool_sizes[(field, month)] = len(pool)
            drawn = pool.sample(n=SETS_PER_MONTH * SET_SIZE, random_state=INPUT_SEED)
            for set_index in range(SETS_PER_MONTH):
                input_set = drawn.iloc[SET_SIZE * set_index:SET_SIZE * (set_index + 1)]
                input_set = input_set.sort_values(["first_submitted", "arxiv_id"])
                assert (input_set.month == month).all()
                path = inputs_folder / f"input_{input_set_key(field, month, set_index + 1)}.csv"
                input_set[["arxiv_id", "month", "title"]].to_csv(path, index=False)
                set_count += 1
    identifiers = pd.concat([pd.read_csv(path, dtype=str) for path in inputs_folder.glob("input_*.csv")]).arxiv_id
    assert identifiers.is_unique and len(identifiers) == set_count * SET_SIZE
    return pool_sizes


def write_sampling_summary(inputs_folder, pool_sizes):
    """Write inputs/sampling.md with the number of available papers per field and month."""
    set_count = len(pool_sizes) * SETS_PER_MONTH
    lines = ["# Input sets", "",
             f"Per field and month of 2024: {SETS_PER_MONTH * SET_SIZE} papers drawn at random (seed {INPUT_SEED}), "
             f"cut into {SETS_PER_MONTH} sets of {SET_SIZE}, each sorted by first submission. {set_count} sets, "
             f"{set_count * SET_SIZE} abstracts, no paper drawn twice.", "",
             "Papers available per field and month (the pool each draw comes from):", "",
             "| month | " + " | ".join(FIELDS) + " |", "|---|" + "---|" * len(FIELDS)]
    for month in MONTHS:
        lines.append(f"| {month} | " + " | ".join(str(pool_sizes[(field, month)]) for field in FIELDS) + " |")
    (inputs_folder / "sampling.md").write_text("\n".join(lines) + "\n")


def read_input_set(run, key):
    """Load an input set: the arXiv identifier, month and title of its ten papers, in prompt order."""
    return pd.read_csv(pathlib.Path(run) / "inputs" / f"input_{key}.csv", dtype=str)


def numbered_abstracts(input_set, titles, abstracts):
    """Return the titles and abstracts of an input set as a numbered list, [1] to [10]."""
    return "\n\n".join(f"[{number}] {collapse_whitespace(titles[identifier])}\n"
                       f"{collapse_whitespace(abstracts[identifier])}"
                       for number, identifier in enumerate(input_set.arxiv_id, 1))


class TfidfSimilarity:
    """TF-IDF vectors of the papers from 2021 to 2025, used to compute their cosine similarity to an idea."""

    def __init__(self, papers):
        corpus = papers[papers.group.isin(FIELDS.values()) & (papers.month <= "2025-12")].reset_index(drop=True)
        self.corpus = corpus
        self.period_p = (corpus.month <= "2024-12").to_numpy()
        self.period_f = ((corpus.month >= "2025-01") & (corpus.month <= "2025-12")).to_numpy()
        self.hasher = HashingVectorizer(stop_words="english", ngram_range=(1, 2), n_features=2 ** 21,
                                        alternate_sign=False, norm=None)
        self.weighting = TfidfTransformer(sublinear_tf=True)
        texts = (corpus.title.map(collapse_whitespace) + ". " + corpus.abstract.map(collapse_whitespace)).tolist()
        self.vectors = self.weighting.fit_transform(self.hasher.transform(texts))

    def similarities(self, idea):
        """Return the cosine similarity of an idea (title, research question, method, hypothesis) to every paper."""
        idea_text = " ".join(str(idea.get(key)) for key in IDEA_TEXT_KEYS)
        query = self.weighting.transform(self.hasher.transform([idea_text]))
        return (self.vectors @ query.T).toarray().ravel()

    def most_similar(self, idea, input_identifiers, papers_per_period):
        """Return the papers with the highest cosine similarity to an idea in each period (P: 2021-2024, F: 2025). Each
        paper is a dictionary with its period (set), row, cosine similarity (cos), arXiv identifier, month, title, input
        flag and rank."""
        similarities = self.similarities(idea)
        ranked = {}
        for mask, period in [(self.period_p, "P"), (self.period_f, "F")]:
            rows = np.where(mask)[0]
            top_rows = rows[np.argsort(-similarities[rows])[:papers_per_period]]
            ranked[period] = [{"set": period, "row": int(row), "cos": round(float(similarities[row]), 4),
                               "arxiv_id": self.corpus.arxiv_id[row], "month": self.corpus.month[row],
                               "title": collapse_whitespace(self.corpus.title[row]),
                               "input": self.corpus.arxiv_id[row] in input_identifiers, "rank": rank}
                              for rank, row in enumerate(top_rows, 1)]
        return ranked


def similarity_group(ranked, period, group_number, group_size=PAPERS_PER_GROUP_AND_PERIOD):
    """Return group k of a period for the similarity judge: the papers ranked group_size*(k-1)+1 to group_size*k,
    numbered from 1."""
    start, end = group_size * (group_number - 1), group_size * group_number
    return [dict(paper, n=number) for number, paper in enumerate(ranked[period][start:end], 1)]


def read_json(path):
    """Load a JSON file."""
    with open(path) as handle:
        return json.load(handle)


def generation_calls(run):
    """Return the names of the generation calls of a run with a stored answer
    (<field>_<month>_s<set>_<scaffold>_<setup>)."""
    names = sorted(name[: -len(".raw.json")] for name in os.listdir(os.path.join(run, "gen"))
                   if name.endswith(".raw.json"))
    return [name for name in names if GENERATION_CALL_PATTERN.match(name)]


def judge_answers(folder):
    """Return the parsed answers of the judges in a folder, grouped by generation call: {call: [(judge and rating, file
    name), ...]}."""
    answers = {}
    for name in sorted(os.listdir(folder)):
        if name.endswith(".parsed.json") and "__" in name:
            generation_call, judge_part = name[: -len(".parsed.json")].split("__", 1)
            answers.setdefault(generation_call, []).append((judge_part, name))
    return answers


def main():
    parser = argparse.ArgumentParser(description="Input sets of the SV-CoT study.")
    parser.add_argument("--papers", required=True, help="papers.parquet of the SciTIDE corpus")
    parser.add_argument("--run", required=True, help="run folder; its inputs/ folder is created")
    arguments = parser.parse_args()
    inputs_folder = pathlib.Path(arguments.run) / "inputs"
    papers = load_papers(arguments.papers, ["arxiv_id", "group", "month", "first_submitted", "title"])
    pool_sizes = sample_input_sets(papers, inputs_folder)
    write_sampling_summary(inputs_folder, pool_sizes)
    print(f"{len(pool_sizes) * SETS_PER_MONTH} input sets, {len(pool_sizes) * SETS_PER_MONTH * SET_SIZE} abstracts "
          f"-> {inputs_folder}")


if __name__ == "__main__":
    main()
