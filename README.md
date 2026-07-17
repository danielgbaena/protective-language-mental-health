# Hope Speech for Mental Health Analysis

Code and reproducibility materials accompanying the study of Hope Speech (HS) as a discourse-level proxy for supportive and future-oriented communication in depression-related social media discourse.

The repository contains the complete preprocessing, annotation, evaluation, statistical analyses, robustness analyses, figure generation, and manuscript-audit pipeline used in the study.

The repository supports the analysis of Spanish social media messages from the MentalRiskES corpus and compares multiple HS annotation approaches, including:

- a lexical-based baseline;
- a multilingual sentiment baseline;
- three Large Language Models (LLMs);
- majority-vote consensus across the three LLMs;
- human annotation on an evaluation sample;
- prompt-sensitivity analysis;
- unanimous-prediction sensitivity analysis;
- adjusted statistical analyses;
- multiple-comparison correction; and
- effect-size estimation with confidence intervals.

## Repository Scope

This repository accompanies the study *Hope Speech for Mental Health Analysis: A Discourse-Level Proxy for Protective Signals in Spanish Social Media*.

The objective of the study is to investigate whether HS, originally operationalized in Equality, Diversity, and Inclusion (EDI) research, can be meaningfully observed as a discourse-level phenomenon in mental health-related social media discourse.

Throughout the study, HS is treated as an observable discourse-level proxy for supportive and future-oriented communication rather than as a direct measurement of psychological hope or a validated protective factor. Consequently, the reported analyses are descriptive, correlational, and conducted exclusively at the aggregate user level. The repository is intended solely to support reproducibility of the computational experiments and should not be interpreted as providing methods for diagnosis, prediction, screening, or automated mental health assessment.

```text
data/raw/corpusMentalRiskES/
```

This repository assumes the original directory structure contained in that archive.

In particular, the public repository does not include:

- a local copy of the MentalRiskES corpus;
- processed message-level datasets containing original text;
- raw LLM annotation outputs containing message text;
- raw baseline annotation outputs containing message text;
- human-annotation files containing evaluation texts;
- system-evaluation files containing evaluation texts;
- prompt-sensitivity prediction files containing evaluation texts;
- subject-level intermediate datasets containing MentalRiskES subject identifiers.

These artifacts are either obtained through the official MentalRiskES access procedure (where applicable) or regenerated locally by executing the provided pipeline when the necessary data, evaluation files, and API credentials are available.

Aggregate statistical outputs that do not contain message text or subject identifiers are retained in the repository where appropriate.

## Repository Structure

```text
.
├── data/
│   ├── annotations/
│   │   └── .gitkeep
│   ├── public/
│   │   ├── human_annotations.csv
│   │   └── system_evaluation.csv
│   ├── processed/
│   │   └── .gitkeep
│   └── raw/
│       └── .gitkeep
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
│   └── tables/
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
│   ├── 20_confusion_matrices.py
│   ├── 21_export_public_human_annotations.py
│   ├── 22_export_public_system_evaluation.py
│   └── utils/
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

### Directory Overview

- `data/` stores local input data and intermediate datasets generated during preprocessing. Files derived from the MentalRiskES corpus are intentionally excluded from version control. The `data/public/` directory contains redistributable annotation artifacts that intentionally omit message text and user information.
- `results/` contains aggregate outputs, figures, tables, and locally generated intermediate artifacts. Files containing MentalRiskES text or subject identifiers are intentionally not tracked.
- `scripts/` contains the complete computational pipeline, from preprocessing through evaluation, statistical analyses, robustness analyses, figure generation, and manuscript auditing. It also includes export utilities for generating the public reproducibility artifacts.

## Experimental Pipeline

The repository implements the following analysis workflow:

```text
MentalRiskES corpus
        │
        ▼
Data preprocessing
        │
        ▼
LLM weak annotation
        │
        ▼
Annotation merging
        │
        ▼
Baseline annotation
        │
        ▼
Baseline merging
        │
        ▼
Subject-level aggregation
        │
        ▼
Statistical analyses
        ├── descriptive statistics
        ├── area analysis
        ├── baseline comparison
        ├── human agreement
        ├── system evaluation
        ├── restricted-group analysis
        ├── effect sizes
        ├── adjusted analysis
        ├── unanimous sensitivity analysis
        ├── multiple-testing correction
        ├── prompt sensitivity
        ├── confusion matrices
        ├── figure generation
        └── manuscript quantitative audit
```

## Requirements
The experiments were implemented in Python 3.11 and the required dependencies are listed in `requirements.txt`.

The analyses were developed and tested under a Unix-like environment (Linux/macOS). They should also run on Windows with minor adjustments to the shell commands where necessary.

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

## Quick Start

For a first-time setup, the recommended workflow is:

1. Clone this repository.
2. Create and activate a Python virtual environment.
3. Install the required dependencies with `pip install -r requirements.txt`.
4. Obtain the official **MentalRiskES** research collection from its authors by completing the required data-use access procedure.
5. Extract the provided `corpusMentalRiskES.zip` archive into:

```text
data/raw/corpusMentalRiskES/
```

6. Run the preprocessing pipeline:

```bash
python scripts/01_prepare_data.py
```

After preprocessing, continue with the remaining scripts following the Recommended Execution Order described later in this document.

Several later scripts additionally require locally prepared evaluation files and/or API credentials; see the relevant sections below for details.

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

The annotation scripts automatically load environment variables from `.env`; no API keys need to be hard-coded in the source code.

## MentalRiskES Corpus

The experiments use the depression subset of the **MentalRiskES** research collection. Dataset access and redistribution restrictions are summarized in the Repository Scope and Data Availability sections; this section documents only the expected local directory layout.

To reproduce the preprocessing pipeline:

1. Request access to the MentalRiskES research collection from the dataset authors.
2. Complete any required data-use agreement.
3. Obtain the official `corpusMentalRiskES.zip` archive.
4. Extract the archive so that the repository contains:

```text
data/raw/corpusMentalRiskES/
```

After extraction, the preprocessing script expects the following paths:

```text
data/raw/corpusMentalRiskES/processed/Depress/data/
```

and:

```text
data/raw/corpusMentalRiskES/processed/Depress/gold/gold_label.csv
```

The dataset is intentionally excluded from this repository because its distribution is managed separately by the MentalRiskES authors under their access conditions.

## Data Preprocessing

Run:

```bash
python scripts/01_prepare_data.py
```

The script:

1. loads the MentalRiskES depression gold-standard labels;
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

Three LLMs are employed as weak annotators:

```text
deepseek-chat
gpt-5-mini
mistral-small-2506
```

Run the annotation script separately for each model.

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

Execution must be explicitly confirmed before any API calls are made.

The annotation process is resumable. Results are saved incrementally, and subjects already marked as completed are skipped when the script is restarted.
Rerunning the script without the `--overwrite` option preserves existing completed annotations.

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

This script computes both the multilingual sentiment baseline and the lexical support baseline described in the manuscript.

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
- the multilingual sentiment baseline;
- the lexical support baseline;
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

The script aggregates message-level HS annotations at the subject level for the aggregate analyses reported in the manuscript.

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

The script computes descriptive statistics for the HS annotation approaches.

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

The script generates manuscript figures from the message-level and subject-level analysis datasets. Figure generation should normally be executed after all statistical analyses, prompt-sensitivity analyses, and confusion-matrix generation have completed, ensuring that every reported visualization reflects the final analysis outputs.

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

These analyses complement statistical significance tests by quantifying the magnitude and uncertainty of the observed aggregate group differences.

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

The unanimous-prediction analysis restricts the analysis to messages for which all three LLMs produced the same HS classification.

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
- user-level HS means;
- baseline agreement;
- HS–sentiment divergence;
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

The exact number of verified and incorrect quantitative checks depends on the current manuscript version and the availability of local data and intermediate artifacts. Users should inspect the generated audit report (`results/manuscript_quantitative_audit.csv`) for the current verification totals rather than expecting fixed summary counts.

## Prompt-Sensitivity Analysis

Prompt sensitivity is evaluated on the 370-message human-annotated evaluation sample.

Run:

```bash
python scripts/19_prompt_sensitivity_analysis.py
```

The script evaluates the same three LLMs under an alternative, domain-neutral HS prompt.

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

## Public Reproducibility Exports

Two helper scripts generate the redistributable annotation artifacts included under `data/public/`.

### Export Public Human Annotations

Run:

```bash
python scripts/21_export_public_human_annotations.py
```

This script exports only:

- `message_id`;
- the three independent human annotation labels;
- the majority-vote consensus label.

The exported file intentionally excludes all message text and user information.

Output:

```text
data/public/human_annotations.csv
```

### Export Public System Evaluation

Run:

```bash
python scripts/22_export_public_system_evaluation.py
```

This script exports only:

- `message_id`;
- the human majority-vote label;
- predictions from the three LLMs;
- the multilingual sentiment baseline prediction;
- the lexical support baseline prediction.

The exported file intentionally excludes all message text and user information.

Output:

```text
data/public/system_evaluation.csv
```

Both scripts are intended solely to generate the redistributable reproducibility artifacts accompanying the manuscript and do not modify the original evaluation files.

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
19_prompt_sensitivity_analysis.py
        ↓
20_confusion_matrices.py
        ↓
12_generate_figures.py
        ↓
18_manuscript_quantitative_audit.py
        ↓
21_export_public_human_annotations.py
        ↓
22_export_public_system_evaluation.py
```

This execution order reflects both the dependencies between scripts and the sequence used to generate the manuscript results. Running the scripts in a different order may cause later analyses or the manuscript audit to fail because required intermediate outputs have not yet been generated.

The two export scripts at the end (`21_export_public_human_annotations.py` and `22_export_public_system_evaluation.py`) are optional final steps used only to generate the public reproducibility artifacts included in the repository.

Not every script can be executed solely from the MentalRiskES corpus and API credentials.

In particular:

- `10_human_agreement.py` additionally requires the locally prepared human-annotation evaluation file.
- `11_system_evaluation.py` additionally requires the locally prepared system-evaluation file.
- `19_prompt_sensitivity_analysis.py` additionally requires the evaluation sample and API access (unless `--metrics-only` is used with previously generated predictions).
- `20_confusion_matrices.py` additionally requires the locally prepared system-evaluation file.
- `18_manuscript_quantitative_audit.py` should normally be executed last because it validates the outputs generated by the previous analysis scripts.

## Reproducibility Levels

Because some intermediate artifacts are intentionally not tracked by Git, reproducibility depends on the locally available data and predictions.

### Level 1: Full Computational Pipeline Reproduction

Requires:

- obtaining the official MentalRiskES research collection from its authors under the required data-use agreement and extracting the provided corpusMentalRiskES.zip archive into data/raw/corpusMentalRiskES/;
- API credentials for the three LLM providers;
- execution of preprocessing;
- execution of all LLM annotation experiments;
- execution of the baseline annotation pipeline;
- availability or reconstruction of the human-annotation evaluation files required by the evaluation scripts;
- execution of all downstream analysis scripts.

This level reproduces the complete computational workflow using the official MentalRiskES research collection together with the required study-specific evaluation resources.

### Level 2: Analysis Reproduction from Local Intermediate Artifacts

Requires locally available intermediate artifacts generated by a previous execution of the pipeline, including the relevant message-level datasets, evaluation files, and model predictions.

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

- rerunning the complete annotation workflow with currently available APIs;
- recomputing analyses from locally retained predictions;
- inspecting the aggregate outputs generated for the manuscript.

Because externally hosted LLMs may evolve over time, exact reproduction of the numerical results reported in the manuscript is best achieved by recomputing downstream analyses from the locally retained prediction artifacts generated during the original experiments rather than by rerunning the annotation stage with current model versions.

The repository records the model identifiers, prompts, preprocessing rules, evaluation procedures, statistical analyses, robustness analyses, and aggregate outputs used in the study.

The raw model predictions generated for the manuscript are intentionally not tracked by Git because they contain copied message text and message-level predictions. Researchers rerunning the annotation pipeline may therefore obtain results that differ from the archived aggregate outputs if externally hosted models have changed.

## Data Availability

The MentalRiskES dataset is not redistributed with this repository. Researchers wishing to reproduce the preprocessing pipeline should obtain the official `corpusMentalRiskES.zip` archive from the dataset authors, complete any required access procedure, and extract it under `data/raw/corpusMentalRiskES/` as described above.

These files intentionally omit all message text and user information. They contain only the original MentalRiskES message identifiers together with the corresponding annotation labels and model predictions. Researchers with authorized access to the MentalRiskES corpus can use these identifiers to align the public annotations with their local copy of the dataset.

Some derived artifacts are intentionally excluded from Git because they contain copied MentalRiskES text, subject identifiers, human-annotation samples, system-evaluation samples, or message-level model predictions.

## Citation

If you use this repository in academic work, please cite the associated publication.

A complete citation and persistent DOI will be added after publication.

## License

The source code in this repository is subject to the license specified by the repository authors.

The MentalRiskES corpus is distributed separately by its authors under its own data-use agreement and licensing conditions.

Any third-party software, models, APIs, and datasets used by the pipeline remain subject to their respective licenses and terms of use.

## Contact

For questions about the code, reproducibility pipeline, or experimental methodology, please open an issue in the repository.

## Intended Use

This repository accompanies an exploratory, hypothesis-driven study of HS in mental health-related social media discourse. The provided code and annotation pipeline are intended exclusively for aggregate-level research analyses and reproducibility of the reported experiments. They are not designed or validated for individual-level prediction, diagnosis, screening, intervention, or clinical decision-making.
