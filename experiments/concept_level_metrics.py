r"""Concept-level metrics of the generated ideas (Appendix F).

The concepts of an idea are extracted from its title, research question, method and hypothesis with the method of
sci_concepts.py; only concepts that occur in at least five abstracts are kept. As a check, the concepts of 40 papers of
2021-2024 are extracted again and compared with the stored ones.

Two concepts are linked when they occur in the same abstract (Krenn et al., 2023). Earlier papers: submitted up to the
date of the newest input abstract of the idea. Later papers: submitted after that date and before 2026.

Metrics per idea:
    concepts            number of different concepts
    concepts_per_100    concepts per 100 words
    from_inputs         share of concepts that occur in the input abstracts
    links               concept pairs whose two concepts both occur in earlier papers
    new_links           share of these pairs that never occur together in an earlier abstract
    links_later         share of the new pairs that occur together in a later abstract

Comparison of two scaffolds (default SV-CoT and CoT): each metric with the two-sided Wilcoxon signed-rank test over
the pairs of ideas of the same input set and model; the overlap between ideas (mean Jaccard index of the concept sets)
with a permutation test that exchanges the two ideas of an input set (5,000 permutations, seed 2026 per model).

Output: validation.csv, idea_concepts.csv, idea_measures.csv, paired.csv (Figure A4), sets.csv, summary.md

Usage:
    python concept_level_metrics.py --runs RUN --concepts SCI_CONCEPTS_OUTPUT --corpus papers.parquet \
        --sci-concepts sci_concepts.py --out NEW_FOLDER

Requirements: numpy, pandas, scipy, and spaCy with en_core_web_sm and the other requirements of sci_concepts.py
"""

import argparse
import importlib.util
import os

import numpy as np
import pandas as pd
from scipy import sparse

import data_load
from evaluation_metrics import collect_run_ideas
from statistical_analysis import KEYS, PERMUTATIONS, SEED, SET_KEYS, SETUPS, markdown, paired_test

LAST_DAY = "2025-12-31"             # last day of the later papers; papers of 2026 are not used
VALIDATION_PERIOD = ("2021-01", "2024-12")
VALIDATION_PAPERS, VALIDATION_SEED = 40, 2026
CONCEPT_MEASURES = ["concepts", "concepts_per_100", "from_inputs", "links", "new_links", "links_later"]


# ---------------------------------------------------------------- concepts of the ideas

def load_sci_concepts(path):
    """Import sci_concepts.py and load the spaCy model it uses."""
    import spacy
    specification = importlib.util.spec_from_file_location("sci_concepts", path)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    module._SPACY_MODEL = spacy.load("en_core_web_sm")
    return module


def text_keys(module, thesaurus, text):
    """Return the candidate concepts of a text after the thesaurus, as (key, weight) pairs ordered by weight, without
    repeats."""
    seen, keys = set(), []
    for key, _, weight in module.candidates_for_text(module.normalise_whitespace(text)):
        key = thesaurus.get(key, key)
        if key and key not in seen:
            seen.add(key)
            keys.append((key, weight))
    return keys


def day_numbers(dates):
    """Convert dates (YYYY-MM-DD) into days since 1970-01-01."""
    return pd.to_datetime(pd.Series(dates)).to_numpy().astype("datetime64[D]").astype(np.int64)


class ConceptNetwork:
    """Concepts of the corpus papers, and for each concept its papers of the four fields up to 2025, in order of
    submission."""

    def __init__(self, concepts_folder):
        self.papers = pd.read_csv(os.path.join(concepts_folder, "papers_small.csv.gz"), dtype={"arxiv_id": str})
        self.concepts = pd.read_csv(os.path.join(concepts_folder, "concepts.csv"), dtype={"key": str, "label": str},
                                    keep_default_na=False)
        paper_concepts = pd.read_parquet(os.path.join(concepts_folder, "paper_concepts.parquet"),
                                         columns=["paper", "concept_id"])
        self.id_of_key = dict(zip(self.concepts["key"], self.concepts["concept_id"]))
        self.label_of_id = dict(zip(self.concepts["concept_id"], self.concepts["label"]))
        self.row_of_id = pd.Series(np.arange(len(self.papers)), index=self.papers["arxiv_id"])
        self.concepts_of_paper = paper_concepts.groupby("paper")["concept_id"].apply(lambda ids: set(ids.tolist()))
        in_fields = self.papers["group"].isin(data_load.FIELDS.values()).to_numpy()
        self.days = day_numbers(self.papers["first_submitted"])
        up_to_last_day = in_fields & (self.papers["first_submitted"] <= LAST_DAY).to_numpy()
        occurrences = paper_concepts[up_to_last_day[paper_concepts["paper"].to_numpy()]]
        occurrences = occurrences.assign(day=self.days[occurrences["paper"].to_numpy()]).sort_values(
            ["concept_id", "day", "paper"])
        self.papers_of_concept = {concept: group["paper"].to_numpy()
                                  for concept, group in occurrences.groupby("concept_id")}
        month = self.papers["first_submitted"].str[:7]
        self.in_validation_period = (in_fields & month.between(*VALIDATION_PERIOD).to_numpy())

    def link_measures(self, concepts, cutoff_day):
        """Return links, new_links and links_later of the concepts of an idea, with the date of its newest input paper
        as the cutoff."""
        present = [concept for concept in concepts if concept in self.papers_of_concept
                   and self.days[self.papers_of_concept[concept][0]] <= cutoff_day]
        links = new = later = 0
        for index, first in enumerate(present):
            for second in present[index + 1:]:
                links += 1
                together = np.intersect1d(self.papers_of_concept[first], self.papers_of_concept[second],
                                          assume_unique=True)
                together_days = self.days[together]
                if (together_days <= cutoff_day).any():
                    continue
                new += 1
                later += bool((together_days > cutoff_day).any())
        return {"links": links, "new_links": new / links if links else np.nan,
                "links_later": later / new if new else np.nan}


def validate_extraction(module, thesaurus, network, corpus_path):
    """Extract the concepts of 40 papers of 2021-2024 again and compare them with the stored concepts (Jaccard
    index)."""
    corpus = pd.read_parquet(corpus_path, columns=["arxiv_id", "title", "abstract"]).set_index("arxiv_id")
    sample = network.papers[network.in_validation_period].sample(n=VALIDATION_PAPERS, random_state=VALIDATION_SEED)
    rows = []
    for arxiv_id, row in zip(sample["arxiv_id"], network.row_of_id.loc[sample["arxiv_id"]].to_numpy()):
        keys = text_keys(module, thesaurus, corpus.at[arxiv_id, "title"] + ". " + corpus.at[arxiv_id, "abstract"])
        extracted = {network.id_of_key[key] for key, _ in keys if key in network.id_of_key}
        stored = network.concepts_of_paper.get(row, set())
        union = extracted | stored
        rows.append({"arxiv_id": arxiv_id, "stored": len(stored), "extracted": len(extracted),
                     "jaccard": len(extracted & stored) / len(union) if union else 1.0})
    return pd.DataFrame(rows)


def idea_texts(ideas):
    """Return the parsed ideas with their text: title, research question, method and hypothesis."""
    records = [idea for idea in ideas if idea["parsed"] and idea["idea"]]
    table = pd.DataFrame([{**{key: idea[key] for key in ["call", "field", "month", "input_set", "scaffold", "setup"]},
                           **{part: idea["idea"].get(part) or "" for part in data_load.IDEA_TEXT_KEYS}}
                          for idea in records])
    table["text"] = (table["title"] + ". " + table["research_question"] + " " + table["method"] + " "
                     + table["hypothesis"])
    return table


def extract_idea_concepts(module, thesaurus, network, texts):
    """Return the concepts of each idea with their identifier, label and MultipartiteRank weight."""
    rows = []
    for generation_call, text in zip(texts["call"], texts["text"]):
        rows += [{"call": generation_call, "concept_id": network.id_of_key[key],
                  "label": network.label_of_id[network.id_of_key[key]], "score": weight}
                 for key, weight in text_keys(module, thesaurus, text) if key in network.id_of_key]
    return pd.DataFrame(rows)


def idea_concept_metrics(texts, idea_concepts, network, input_folder_of_call):
    """Return the concept-level metrics of each idea."""
    concepts_of_idea = idea_concepts.groupby("call")["concept_id"].apply(lambda ids: sorted(set(ids.tolist())))
    rows = []
    for idea in texts.itertuples():
        concepts = concepts_of_idea.get(idea.call, [])
        inputs = pd.read_csv(os.path.join(input_folder_of_call[idea.call],
                                          f"input_{idea.field}_{idea.month}_s{idea.input_set}.csv"), dtype=str)
        input_rows = network.row_of_id.loc[inputs["arxiv_id"]].to_numpy()
        input_concepts = set().union(*[network.concepts_of_paper.get(row, set()) for row in input_rows])
        cutoff_day, words = int(network.days[input_rows].max()), len(idea.text.split())
        rows.append({"call": idea.call, "field": idea.field, "month": idea.month, "input_set": idea.input_set,
                     "scaffold": idea.scaffold, "setup": idea.setup, "words": words, "concepts": len(concepts),
                     "from_inputs": (np.mean([concept in input_concepts for concept in concepts]) if concepts
                                     else np.nan),
                     "newest_input": str(np.datetime64(cutoff_day, "D")), **network.link_measures(concepts, cutoff_day),
                     "concepts_per_100": 100 * len(concepts) / words})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- comparison of the two scaffolds

def jaccard_matrix(sets_matrix):
    """Return the Jaccard index of every pair of rows of a binary sparse matrix."""
    intersection = (sets_matrix @ sets_matrix.T).toarray().astype(float)
    size = np.diag(intersection)
    union = size[:, None] + size[None, :] - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def overlap_statistic(jaccard, treatment, baseline):
    """Return a function that computes the overlap between the ideas of each scaffold for a given exchange of ideas.
    Rows 0 to n-1 of the Jaccard matrix correspond to the baseline ideas of the n input sets, rows n to 2n-1 to their
    treatment ideas; an exchanged input set swaps its two ideas."""
    def overlap(swap):
        count = len(swap)
        index = np.arange(count)
        groups = {baseline: np.where(swap, count + index, index), treatment: np.where(swap, index, count + index)}
        upper = np.triu(np.ones((count, count), bool), 1)
        return {scaffold: jaccard[np.ix_(group, group)][upper].mean() for scaffold, group in groups.items()}
    return overlap


def concept_set_table(measures, concepts_of_idea, treatment, baseline):
    """Return the overlap between the ideas of each model and its permutation p value."""
    rows = []
    for setup in [setup for setup in SETUPS if setup in set(measures.setup)]:
        subset = measures[measures.setup == setup]
        scaffolds_per_set = subset.groupby(SET_KEYS).scaffold.nunique()
        sets_with_both = scaffolds_per_set[scaffolds_per_set == 2].index
        generation_calls = [generation_call for scaffold in [baseline, treatment]
                            for generation_call in
                            subset[subset.scaffold == scaffold].set_index(SET_KEYS).loc[sets_with_both, "call"]]
        column_of = {concept: index for index, concept in
                     enumerate(sorted({concept for generation_call in generation_calls
                                       for concept in concepts_of_idea.get(generation_call, [])}))}
        entries = [(row, column_of[concept]) for row, generation_call in enumerate(generation_calls)
                   for concept in concepts_of_idea.get(generation_call, [])]
        occurrences = sparse.csr_matrix((np.ones(len(entries), dtype=np.int32),
                                         ([entry[0] for entry in entries], [entry[1] for entry in entries])),
                                        shape=(len(generation_calls), len(column_of)))
        generator = np.random.default_rng(SEED)
        overlap = overlap_statistic(jaccard_matrix(occurrences), treatment, baseline)
        observed = overlap(np.zeros(len(sets_with_both), bool))
        observed_difference = abs(observed[treatment] - observed[baseline])
        exceed = 0
        for _ in range(PERMUTATIONS):
            permuted = overlap(generator.random(len(sets_with_both)) < 0.5)
            exceed += abs(permuted[treatment] - permuted[baseline]) >= observed_difference - 1e-12
        rows.append({"setup": setup, "measure": "overlap", "sets": len(sets_with_both),
                     baseline: observed[baseline], treatment: observed[treatment],
                     "difference": observed[treatment] - observed[baseline],
                     "p": (exceed + 1) / (PERMUTATIONS + 1)})
    return pd.DataFrame(rows)


def compare_scaffolds(folder, treatment, baseline):
    """Compare two scaffolds on the concept-level metrics and write paired.csv, sets.csv and summary.md. Returns the
    number of compared ideas."""
    measures = pd.read_csv(os.path.join(folder, "idea_measures.csv"), float_precision="round_trip")
    measures = measures[measures.scaffold.isin([treatment, baseline])]
    idea_concepts = pd.read_csv(os.path.join(folder, "idea_concepts.csv"))
    idea_concepts = idea_concepts[idea_concepts.call.isin(measures.call)]
    concepts_of_idea = idea_concepts.groupby("call")["concept_id"].apply(lambda ids: sorted(set(ids.tolist())))
    rows = []
    for setup in [setup for setup in SETUPS if setup in set(measures.setup)]:
        for measure in CONCEPT_MEASURES:
            wide = (measures[measures.setup == setup]
                    .pivot_table(index=KEYS, columns="scaffold", values=measure).dropna())
            rows.append({"setup": setup, "measure": measure,
                         **paired_test(wide[treatment], wide[baseline], treatment, baseline)})
    paired = pd.DataFrame(rows)
    paired.to_csv(os.path.join(folder, "paired.csv"), index=False, mode="x")
    sets = concept_set_table(measures, concepts_of_idea, treatment, baseline)
    sets.to_csv(os.path.join(folder, "sets.csv"), index=False, mode="x")
    with open(os.path.join(folder, "summary.md"), "x") as handle:
        handle.write("# Concepts and links of the ideas\n\n")
        handle.write("## Per idea (Wilcoxon signed-rank test, zsplit)\n\n" + markdown(paired, None, 3, "g") + "\n\n")
        handle.write(f"## Across ideas (permutation test, {PERMUTATIONS} permutations)\n\n"
                     + markdown(sets, None, 3, "g") + "\n")
    return len(measures)


def main():
    parser = argparse.ArgumentParser(description="Concept-level metrics of the generated ideas.")
    parser.add_argument("--runs", nargs="+", required=True,
                        help="run folders with inputs/ and gen/; a call found in several folders is taken from "
                             "the first")
    parser.add_argument("--setups", nargs="+", help="setups to include (default: all)")
    parser.add_argument("--concepts", required=True, help="output folder of sci_concepts.py")
    parser.add_argument("--corpus", required=True, help="papers.parquet of sci_concepts.py")
    parser.add_argument("--sci-concepts", required=True, help="sci_concepts.py, whose concept extraction is used")
    parser.add_argument("--compare", nargs=2, default=["sv_cot", "cot"], metavar=("TREATMENT", "BASELINE"))
    parser.add_argument("--out", required=True, help="new output folder (must not exist)")
    arguments = parser.parse_args()
    os.makedirs(arguments.out)

    ideas = collect_run_ideas(arguments.runs, arguments.setups)
    network = ConceptNetwork(arguments.concepts)
    module = load_sci_concepts(arguments.sci_concepts)
    thesaurus = module.read_thesaurus(os.path.join(module.DATA_DIR, module.THESAURUS))
    validate_extraction(module, thesaurus, network, arguments.corpus).to_csv(
        os.path.join(arguments.out, "validation.csv"), index=False)
    texts = idea_texts(ideas)
    idea_concepts = extract_idea_concepts(module, thesaurus, network, texts)
    idea_concepts.to_csv(os.path.join(arguments.out, "idea_concepts.csv"), index=False)
    input_folder_of_call = {idea["call"]: os.path.join(idea["run"], "inputs") for idea in ideas}
    idea_concept_metrics(texts, idea_concepts, network, input_folder_of_call).to_csv(
        os.path.join(arguments.out, "idea_measures.csv"), index=False)
    treatment, baseline = arguments.compare
    compared = compare_scaffolds(arguments.out, treatment, baseline)
    print(f"{len(ideas)} generation calls, {compared} ideas compared -> {arguments.out}")


if __name__ == "__main__":
    main()
