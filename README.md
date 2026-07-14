# Protective Language in Mental Health Discourse

Code and reproducibility materials for the study of **Hope Speech (HS) as a protective linguistic signal in depression-related social media discourse**.

The repository contains the preprocessing, annotation, evaluation, statistical analysis, robustness analysis, figure-generation, and quantitative-audit code used in the study.

The experiments analyze Spanish social media messages from the **MentalRiskES** corpus and compare multiple Hope Speech annotation approaches, including:

- a lexicon-based baseline;
- a multilingual sentiment baseline;
- three Large Language Models (LLMs);
- majority-vote consensus across the three LLMs;
- human annotation on an evaluation sample;
- prompt-sensitivity analysis;
- unanimous-prediction sensitivity analysis;
- adjusted statistical analysis;
- multiple-comparison correction;
- effect-size estimation with confidence intervals.

## Repository Scope

This repository is intended to support transparent inspection and reproduction of the computational methodology and analyses reported in the manuscript.

The experiments use the publicly available **MentalRiskES** corpus, which can be downloaded from the official SINAI-UJA repository:

https://github.com/sinai-uja/corpusMentalRiskES

The MentalRiskES corpus is not duplicated in this repository. Researchers who want to reproduce the complete pipeline should download the corpus from its official repository and place it under:

```text
data/raw/corpusMentalRiskES/
```

Several derived message-level artifacts are also intentionally excluded from Git because they duplicate corpus text, contain subject identifiers, contain human-annotation samples, or contain message-level model predictions.

In particular, the public repository does not include:

- a local copy of the MentalRiskES corpus;
- processed message-level datasets containing original text;
- raw LLM annotation outputs containing message text;
- raw baseline annotation outputs containing message text;
- human-annotation files containing evaluation texts;
- system-evaluation files containing evaluation texts;
- prompt-sensitivity prediction files containing evaluation texts;
- subject-level intermediate datasets containing MentalRiskES subject identifiers.

These artifacts can be downloaded from the original source when applicable or regenerated locally by executing the provided pipeline.

Aggregate statistical outputs that do not contain message text or subject identifiers are retained in the repository where appropriate.

## Repository Structure

```text
.
├── data/
│   ├── annotations/
│   │   └── .gitkeep
│   ├── processed/
│   │   └── .gitkeep
│   └── raw/
│       └── .gitkeep
│
├── results/
│   ├── baseline_annotations/
│   │   └── .gitkeep
│   ├── confusion_matrices/
│   ├── figures/
│   ├── llm_annotations/
│   │   └── .gitkeep
│   ├── predictions/
│   ├── prompt_sensitivity/
│   ├── statistics/
│   ├── tables/
│   └── aggregate analysis outputs
│
├── scripts/
│   ├── 01_prepare_data.py
│   ├── 02_annotate_llm.py
│   ├── 03_merge_annotations.py
│   ├── 04_run_baselines.py
│   ├── 05_merge_baselines.py
│   ├── 06_aggregate_subjects.py
│   ├── 07_descriptive_statistics.py
│   ├── 08_area_analysis.py
│   ├── 09_baseline_analysis.py
│   ├── 10_human_agreement.py
│   ├── 11_system_evaluation.py
│   ├── 12_generate_figures.py
│   ├── 13_restricted_analysis.py
│   ├── 14_effect_sizes.py
│   ├── 15_adjusted_analysis.py
│   ├── 16_unanimous_analysis.py
│   ├── 17_multiple_testing_correction.py
│   ├── 18_manuscript_quantitative_audit.py
│   ├── 19_prompt_sensitivity_analysis.py
│   └── 20_confusion_matrices.py
│
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Experimental Pipeline

The repository implements the following analysis workflow:

```text
MentalRiskES corpus
        │
        ▼
Data preprocessing
        │
        ▼
LLM annotation
        │
        ├── DeepSeek Chat
        ├── GPT-5 mini
        └── Mistral Small 2506
        │
        ▼
Annotation merging
        │
        ├── LLM predictions
        ├── LLM majority-vote consensus
        ├── sentiment baseline
        └── lexicon baseline
        │
        ▼
Message-level and subject-level datasets
        │
        ├── descriptive analyses
        ├── agreement analyses
        ├── statistical comparisons
        ├── effect sizes and confidence intervals
        ├── adjusted analyses
        ├── multiple-comparison correction
        ├── unanimous-prediction sensitivity analysis
        ├── prompt-sensitivity analysis
        ├── confusion matrices
        ├── figure generation
        └── manuscript-wide quantitative audit
```

## Requirements

The experiments were implemented in Python.

Using a virtual environment is recommended:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If the virtual environment already exists:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## API Configuration

The LLM annotation experiments require API credentials.

Copy the example environment file:

```bash
cp .env.example .env
```

Then add the required API keys:

```text
DEEPSEEK_API_KEY=...
OPENAI_API_KEY=...
MISTRAL_API_KEY=...
```

The `.env` file is ignored by Git and must not be committed.

API credentials are required only for analyses that make new requests to externally hosted LLMs. Downstream analyses can be rerun without API calls when the required local prediction artifacts are already available.

## MentalRiskES Corpus

The experiments use the depression subset of the publicly available **MentalRiskES** corpus.

The corpus can be downloaded from the official SINAI-UJA repository:

https://github.com/sinai-uja/corpusMentalRiskES

From the root directory of this repository, clone MentalRiskES with:

```bash
git clone https://github.com/sinai-uja/corpusMentalRiskES.git \
  data/raw/corpusMentalRiskES
```

Alternatively, download the corpus manually and place it locally at:

```text
data/raw/corpusMentalRiskES/
```

The preprocessing pipeline expects the following paths:

```text
data/raw/corpusMentalRiskES/processed/Depress/data/
```

and:

```text
data/raw/corpusMentalRiskES/processed/Depress/gold/gold_label.csv
```

The MentalRiskES corpus is intentionally not duplicated in this repository because it is already publicly available from its official source.

## Data Preprocessing

Run:

```bash
python scripts/01_prepare_data.py
```

The script:

1. loads the MentalRiskES depression gold labels;
2. loads the messages associated with each subject;
3. retains messages containing **more than five word tokens**;
4. associates each subject with the depression and coping-strategy labels used in the experiments;
5. writes the processed local dataset to:

```text
data/processed/subjects_data.json
```

The processed dataset contains data derived from MentalRiskES and is intentionally not tracked by Git.

For the experiments reported in the manuscript, preprocessing produced:

```text
499 subjects
12,862 retained messages
```

from:

```text
17,370 original messages
```

## LLM Annotation

Three LLMs are used:

```text
deepseek-chat
gpt-5-mini
mistral-small-2506
```

Run each model separately.

### DeepSeek Chat

```bash
python scripts/02_annotate_llm.py --model deepseek-chat
```

### GPT-5 mini

```bash
python scripts/02_annotate_llm.py --model gpt-5-mini
```

### Mistral Small 2506

```bash
python scripts/02_annotate_llm.py --model mistral-small-2506
```

Before API calls begin, the annotation script reports:

- the selected model;
- the input file;
- the output directory;
- whether the required API key is available;
- the number of already completed subjects;
- the number of remaining subjects;
- the number of remaining messages.

The user must explicitly confirm execution before API calls are made.

The annotation process is resumable. Results are saved incrementally, and subjects already marked as completed are skipped when the script is restarted.

Raw LLM annotation outputs are written locally to:

```text
results/llm_annotations/
```

These files contain message text and are intentionally not tracked by Git.

## Annotation Merging

After all three LLM annotation runs are complete, merge their outputs with:

```bash
python scripts/03_merge_annotations.py
```

The script combines the predictions generated by:

```text
deepseek-chat
gpt-5-mini
mistral-small-2506
```

and computes the majority-vote consensus of the three LLMs.

The output is written locally to:

```text
results/message_level_annotations.csv
```

This message-level artifact contains original text and subject identifiers and is intentionally not tracked by Git.

## Baseline Annotation

Run the multilingual sentiment baseline with:

```bash
python scripts/04_run_baselines.py
```

The baseline predictions are written locally under:

```text
results/baseline_annotations/
```

The raw baseline output contains message text and is intentionally not tracked by Git.

## Merge LLM and Baseline Predictions

Run:

```bash
python scripts/05_merge_baselines.py
```

The script combines:

- the three LLM predictions;
- the LLM majority-vote consensus;
- the sentiment baseline;
- the lexicon-based baseline;
- MentalRiskES subject labels.

The resulting message-level analysis dataset is written locally to:

```text
results/message_level_analysis.csv
```

This file contains original text and subject identifiers and is intentionally not tracked by Git.

## Subject-Level Aggregation

Run:

```bash
python scripts/06_aggregate_subjects.py
```

The script aggregates message-level predictions at the subject level.

The resulting local artifact is:

```text
results/subject_level_analysis.csv
```

The file contains MentalRiskES subject identifiers and is intentionally not tracked by Git.

## Descriptive Statistics

Run:

```bash
python scripts/07_descriptive_statistics.py
```

The script computes descriptive statistics for the Hope Speech annotation approaches.

The aggregate output is written to:

```text
results/descriptive_statistics.csv
```

## Area Analysis

Run:

```bash
python scripts/08_area_analysis.py
```

The aggregate output is written to:

```text
results/area_analysis.csv
```

## Baseline Analysis

Run:

```bash
python scripts/09_baseline_analysis.py
```

The script produces several aggregate outputs, including:

```text
results/baseline_agreement.csv
results/spearman_correlations.csv
results/coarse_group_comparisons.csv
results/fine_group_comparisons.csv
results/hs_sentiment_divergence.csv
```

## Human Annotation Agreement

Human annotation agreement is computed with:

```bash
python scripts/10_human_agreement.py
```

The script requires the local file:

```text
data/human_agreement.csv
```

The file contains the evaluation texts and annotations produced by the three human annotators and is intentionally not tracked by Git.

The script computes:

- pairwise Cohen's kappa;
- the range of pairwise kappa values;
- Krippendorff's alpha.

Aggregate results are written to:

```text
results/human_agreement.csv
```

## System Evaluation

System agreement analysis is computed with:

```bash
python scripts/11_system_evaluation.py
```

The script requires:

```text
data/system_evaluation.csv
```

This local evaluation file contains:

- evaluation text;
- human majority-vote label;
- predictions from the three LLMs;
- predictions from the sentiment baseline;
- predictions from the lexicon baseline.

Because it contains original evaluation text, the file is intentionally not tracked by Git.

The script validates the input schema and binary labels before computing:

- pairwise Cohen's kappa between LLMs;
- Cohen's kappa between each LLM and the human majority vote;
- Cohen's kappa between each baseline and the human majority vote.

Aggregate results are written to:

```text
results/system_evaluation.csv
```

## Figure Generation

Run:

```bash
python scripts/12_generate_figures.py
```

The script generates manuscript figures from the message-level and subject-level analysis datasets.

Figures are written to:

```text
results/figures/
```

## Restricted-Group Analysis

Run:

```bash
python scripts/13_restricted_analysis.py
```

The aggregate output is written to:

```text
results/restricted_group_comparisons.csv
```

## Effect Sizes and Confidence Intervals

Run:

```bash
python scripts/14_effect_sizes.py
```

The script computes rank-biserial effect sizes and confidence intervals for the principal group comparisons.

These analyses complement statistical significance tests by quantifying the magnitude and uncertainty of the observed differences.

The aggregate output is written to:

```text
results/effect_sizes.csv
```

## Adjusted Analysis

Run:

```bash
python scripts/15_adjusted_analysis.py
```

The adjusted analysis evaluates whether the primary depression-group association remains after accounting for the available subject-level covariates included in the analysis.

Outputs include:

```text
results/adjusted_analysis.csv
results/adjusted_analysis_full_coefficients.csv
```

## Unanimous-Prediction Sensitivity Analysis

Run:

```bash
python scripts/16_unanimous_analysis.py
```

The unanimous-prediction analysis restricts the analysis to messages for which all three LLMs produced the same Hope Speech classification.

The analysis reports:

- message coverage;
- retained subjects;
- group-specific coverage;
- group comparisons;
- effect sizes and confidence intervals.

Outputs include:

```text
results/unanimous_coverage.csv
results/unanimous_group_comparisons.csv
```

## Multiple-Testing Correction

Run:

```bash
python scripts/17_multiple_testing_correction.py
```

Pairwise statistical comparisons are corrected for multiple testing using the Holm procedure.

Corrected outputs include:

```text
results/holm_corrected_pairwise_comparisons.csv
results/holm_corrected_unanimous_comparisons.csv
```

## Manuscript-Wide Quantitative Audit

The repository includes a manuscript-wide quantitative audit:

```bash
python scripts/18_manuscript_quantitative_audit.py
```

The audit independently verifies quantitative claims reported in the manuscript against the analysis outputs.

The audit checks claims concerning:

- dataset composition;
- preprocessing counts;
- inter-LLM agreement;
- human annotation reliability;
- LLM-to-human evaluation;
- user-level Hope Speech means;
- baseline agreement;
- Hope Speech–sentiment divergence;
- Kruskal-Wallis tests;
- effect sizes;
- confidence intervals;
- Holm-corrected comparisons;
- adjusted analyses;
- unanimous-prediction sensitivity analyses;
- manual error analysis.

The audit output is written to:

```text
results/manuscript_quantitative_audit.csv
```

When the raw MentalRiskES corpus is locally available, corpus-dependent claims are verified directly from the raw corpus.

When the raw corpus is unavailable, the audit continues running but marks corpus-dependent claims as:

```text
NEEDS_VERIFICATION
```

rather than treating unavailable source data as a failed quantitative claim.

For the manuscript results, running the audit with the required local data and analysis artifacts produced:

```text
131 VERIFIED
0 INCORRECT
```

quantitative checks.

## Prompt-Sensitivity Analysis

Prompt sensitivity is evaluated on the 370-message human-annotated evaluation sample.

Run:

```bash
python scripts/19_prompt_sensitivity_analysis.py
```

The script evaluates the same three LLMs under an alternative, domain-neutral Hope Speech prompt.

Specific models can be selected with:

```bash
python scripts/19_prompt_sensitivity_analysis.py \
  --models deepseek-chat gpt-5-mini
```

Additional options include:

```text
--max-retries
--retry-delay
--sleep
--overwrite
--metrics-only
```

The script is resumable and saves predictions incrementally.

Prediction outputs are written locally to:

```text
results/prompt_sensitivity/alternative_prompt_predictions.csv
```

Because this file contains evaluation text and message-level model predictions, it is intentionally not tracked by Git.

Aggregate prompt-sensitivity outputs are written to:

```text
results/prompt_sensitivity/prompt_sensitivity_metrics.csv
results/prompt_sensitivity/prompt_sensitivity_stability.csv
```

If the local prediction file is available, the aggregate metrics can be recomputed without querying any APIs:

```bash
python scripts/19_prompt_sensitivity_analysis.py --metrics-only
```

The `--metrics-only` mode requires:

```text
results/prompt_sensitivity/alternative_prompt_predictions.csv
```

to exist locally.

## Confusion Matrices

Run:

```bash
python scripts/20_confusion_matrices.py
```

The script computes confusion matrices for the three LLMs on the human-annotated evaluation sample.

The aggregate output is written to:

```text
results/confusion_matrices/confusion_matrices.csv
```

## Recommended Execution Order

For a complete execution from the downloaded MentalRiskES corpus, run:

```text
01_prepare_data.py
        ↓
02_annotate_llm.py
        ↓
03_merge_annotations.py
        ↓
04_run_baselines.py
        ↓
05_merge_baselines.py
        ↓
06_aggregate_subjects.py
        ↓
07_descriptive_statistics.py
        ↓
08_area_analysis.py
        ↓
09_baseline_analysis.py
        ↓
10_human_agreement.py
        ↓
11_system_evaluation.py
        ↓
12_generate_figures.py
        ↓
13_restricted_analysis.py
        ↓
14_effect_sizes.py
        ↓
15_adjusted_analysis.py
        ↓
16_unanimous_analysis.py
        ↓
17_multiple_testing_correction.py
        ↓
18_manuscript_quantitative_audit.py
        ↓
19_prompt_sensitivity_analysis.py
        ↓
20_confusion_matrices.py
```

Not every script can be executed solely from the MentalRiskES corpus and API credentials.

In particular:

- `10_human_agreement.py` requires the locally prepared human-annotation evaluation file;
- `11_system_evaluation.py` requires the locally prepared system-evaluation file;
- `18_manuscript_quantitative_audit.py` requires the relevant local analysis and evaluation artifacts, although it can continue without the raw corpus;
- `19_prompt_sensitivity_analysis.py` requires the evaluation sample and makes API requests unless `--metrics-only` is used with previously generated local predictions;
- `20_confusion_matrices.py` requires the locally prepared system-evaluation file.

## Reproducibility Levels

Because some intermediate artifacts are intentionally not tracked by Git, reproducibility depends on the locally available data and predictions.

### Level 1: Full Computational Pipeline Reproduction

Requires:

- downloading the publicly available MentalRiskES corpus from its official repository;
- API credentials for the three LLM providers;
- execution of preprocessing;
- execution of all LLM annotation experiments;
- execution of the baseline annotation pipeline;
- availability or reconstruction of the human-annotation evaluation files required by the evaluation scripts;
- execution of all downstream analysis scripts.

This level reproduces the computational workflow from the publicly available source corpus and the study-specific human evaluation data.

### Level 2: Analysis Reproduction from Local Intermediate Artifacts

Requires locally retained intermediate artifacts, including the relevant message-level datasets, evaluation files, and model predictions.

This level allows the statistical analyses, robustness analyses, figures, prompt-sensitivity metrics, confusion matrices, and manuscript audit to be rerun without repeating all external API calls.

### Level 3: Inspection of Public Aggregate Outputs

The repository retains aggregate outputs used to inspect the reported statistical results.

These outputs include, where applicable:

- descriptive statistics;
- agreement coefficients;
- group-comparison results;
- effect sizes;
- confidence intervals;
- adjusted-analysis coefficients;
- Holm-corrected results;
- unanimous-prediction coverage and comparisons;
- prompt-sensitivity metrics;
- confusion matrices;
- quantitative-audit results.

This level supports inspection of the reported numerical results but does not constitute independent reproduction from the underlying MentalRiskES messages and study-specific evaluation annotations.

## Reproducibility Notes

LLM outputs may vary across time because externally hosted models and inference infrastructure can change.

The repository therefore distinguishes between:

1. rerunning the complete annotation workflow with currently available APIs;
2. recomputing analyses from locally retained predictions;
3. inspecting the aggregate outputs generated for the manuscript.

The repository records the model identifiers, prompts, preprocessing rules, evaluation procedures, statistical analyses, robustness analyses, and aggregate outputs used in the study.

The raw model predictions generated for the manuscript are intentionally not tracked by Git because they contain copied message text and message-level predictions. Researchers rerunning the annotation pipeline may therefore obtain results that differ from the archived aggregate outputs if externally hosted models have changed.

## Data Availability

The **MentalRiskES** corpus used in this study is publicly available from the official SINAI-UJA repository:

https://github.com/sinai-uja/corpusMentalRiskES

The corpus is not duplicated in this repository. Researchers can download it from the official source and place it under:

```text
data/raw/corpusMentalRiskES/
```

to reproduce the preprocessing pipeline.

Some derived artifacts are intentionally excluded from Git, including files containing copied MentalRiskES text, subject identifiers, human-annotation samples, system-evaluation samples, and message-level model predictions.

These exclusions avoid unnecessary duplication of the source corpus and keep the repository focused on source code, aggregate results, and reproducibility materials.

The source corpus can be downloaded from its official repository, and the excluded computational artifacts can be regenerated by executing the corresponding scripts, subject to the availability of the required API services and study-specific human evaluation annotations.

## Citation

If you use this repository, please cite the associated paper.

```bibtex
@article{garciabaena_protective_language,
  title   = {TODO: Add final article title},
  author  = {TODO: Add final author list},
  journal = {TODO: Add journal},
  year    = {TODO: Add publication year},
  doi     = {TODO: Add DOI}
}
```

The citation information will be updated after publication.

## License

The source code in this repository is subject to the license specified by the repository authors.

The MentalRiskES corpus is distributed separately through its official repository and remains subject to the terms and licensing information specified by the MentalRiskES authors.

Any third-party software, models, APIs, and datasets used by the pipeline remain subject to their respective licenses and terms of use.

## Contact

For questions about the code or reproducibility materials, please open an issue in the repository.