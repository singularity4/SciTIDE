# SciTIDE

A temporal benchmark for scientific ideation and discovery. The repository contains data and code (arXiv corpus, MultipartiteRank concepts, concept networks) of the paper *SciTIDE: A Temporal Benchmark for Scientific Ideation* (2026, in preparation).

![Concept network of significant links](network.png)

## Quick Start

```bash
git clone https://github.com/singularity4/SciTIDE.git
cd SciTIDE
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

Tested with Python 3.13. A GPU is used if available.

## Data

The scripts use the arXiv metadata snapshot `arxiv-metadata-oai-snapshot.json`, provided by Cornell University [Cornell-University/arxiv](https://www.kaggle.com/datasets/Cornell-University/arxiv).

## Usage

```bash
python sci_concepts.py --snapshot arxiv-metadata-oai-snapshot.json --out sci_concepts
python concept_network.py --input sci_concepts --out networks --all
python topics.py --input sci_concepts
python figures.py --input sci_concepts --networks networks
```

| Script | Description |
|---|---|
| `sci_concepts.py` | arXiv corpus, MultipartiteRank candidate concepts and concept list |
| `concept_network.py` | concept co-occurrence network and networks of significant links |
| `topics.py` | topic model (KNSC-Rcut) for validating the field categories |
| `figures.py` | figures of the corpus and the concept networks |
| `data/` | thesaurus of the concepts: version 1 for `sci_concepts.py`, version 2 for `concept_network.py` |

## Experiments

Code of the experiments

```bash
cd experiments
PAPERS=../sci_concepts/papers.parquet CONCEPTS=../sci_concepts bash reproduce.sh
```

`reproduce.sh` repeats all model calls, which need the Claude Code command line (`claude`), signed in.

| Script | Description |
|---|---|
| `data_load.py` | shared functions: corpus, prompts, input sets, TF-IDF cosine similarity |
| `run_experiments.py` | generation of the ideas with SV-CoT, CoT and no CoT |
| `run_judges.py` | evaluation of the ideas by the LLM judges |
| `evaluation_metrics.py` | tables of the ideas and their scores |
| `concept_level_metrics.py` | concept-level metrics (Appendix F) |
| `temporal_similarity.py` | temporal similarity to published papers (Tables IV and VI) |
| `statistical_analysis.py` | statistical tests (Tables III and V) |
| `paper_figures.py` | figures of the paper |
| `prompts/` | prompts of the models and the judges |

## License

MIT
