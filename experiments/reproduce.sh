#!/bin/bash
# Experiments, evaluation and results of the paper. Run from experiments/.
#   PAPERS    papers.parquet of sci_concepts.py (default ../sci_concepts/papers.parquet)
#   CONCEPTS  output folder of sci_concepts.py (default ../sci_concepts)
# Model calls need the Claude Code command line (claude), signed in.
set -euo pipefail
PAPERS=${PAPERS:-../sci_concepts/papers.parquet}
CONCEPTS=${CONCEPTS:-../sci_concepts}
mkdir -p empty runs results

# Input sets (the same 96 sets in every run folder) and generation of the ideas
for run in kuhn_adapted kuhn keas popper nocot; do
  python data_load.py --papers "$PAPERS" --run "runs/$run"
done
python run_experiments.py --papers "$PAPERS" --run runs/kuhn_adapted --empty empty --values kuhn_adapted
for values in kuhn keas popper; do
  python run_experiments.py --papers "$PAPERS" --run "runs/$values" --empty empty --values "$values" --scaffolds sv_cot
done
python run_experiments.py --papers "$PAPERS" --run runs/nocot --empty empty --scaffolds nocot \
  --setups opus55 sonnet55 fable52

# Evaluation criteria for all ideas; temporal similarity of the Opus 5.5 ideas of the main run (50 papers per period)
for run in kuhn_adapted kuhn keas popper nocot; do
  python run_judges.py --papers "$PAPERS" --run "runs/$run" --empty empty
done
python run_judges.py --papers "$PAPERS" --run runs/kuhn_adapted --empty empty --stages similarity --setups opus55 \
  --scaffolds sv_cot cot --similarity-out runs/temporal_similarity

# Evaluation metrics; the CoT ideas of all comparisons are taken from runs/kuhn_adapted
python evaluation_metrics.py --runs runs/kuhn_adapted --out results/kuhn_adapted
for values in kuhn keas popper; do
  python evaluation_metrics.py --runs "runs/$values" runs/kuhn_adapted --out "results/$values"
done
python evaluation_metrics.py --runs runs/nocot runs/kuhn_adapted --setups fable52 opus55 sonnet55 --out results/nocot

# Concept-level metrics and temporal similarity of the main condition
python concept_level_metrics.py --runs runs/kuhn_adapted --concepts "$CONCEPTS" --corpus "$PAPERS" \
  --sci-concepts ../sci_concepts.py --out results/kuhn_adapted/concept_level_metrics
python temporal_similarity.py --similarity runs/temporal_similarity --metrics results/kuhn_adapted \
  --out results/kuhn_adapted/temporal_similarity

# Statistical tests and tables
for values in kuhn_adapted kuhn keas popper; do
  python statistical_analysis.py compare --metrics "results/$values" --out "results/$values/statistics"
done
python statistical_analysis.py compare --metrics results/nocot --out results/nocot/statistics --compare nocot cot
python statistical_analysis.py length --metrics results/kuhn_adapted --out results/kuhn_adapted/length
python statistical_analysis.py gains --out results/table_gains.tex --conditions \
  "Kuhn, adapted=results/kuhn_adapted/statistics" "Kuhn, original=results/kuhn/statistics" \
  "Popper's values=results/popper/statistics" "Keas's values=results/keas/statistics" "No CoT=results/nocot/statistics"
python statistical_analysis.py rejections --out results/rejections --runs \
  "No CoT=runs/nocot=nocot" "CoT=runs/kuhn_adapted=cot" "Kuhn, adapted=runs/kuhn_adapted=sv_cot" \
  "Kuhn, original=runs/kuhn=sv_cot" "Popper=runs/popper=sv_cot" "Keas=runs/keas=sv_cot"

# Figures of the paper
python paper_figures.py --out results/figures \
  --conditions "Kuhn, adapted=#f47230=results/kuhn_adapted=results/kuhn_adapted/statistics" \
  "Kuhn, original=#9a3412=results/kuhn=results/kuhn/statistics" \
  "Popper's values=#00b894=results/popper=results/popper/statistics" \
  "Keas's values=#6a4ce2=results/keas=results/keas/statistics" \
  --nocot results/nocot=results/nocot/statistics --concepts results/kuhn_adapted/concept_level_metrics \
  --length results/kuhn_adapted/length --rejections results/rejections --papers "$PAPERS" \
  --judges opus56="Opus 5.6" sonnet56="Sonnet 5.6"
