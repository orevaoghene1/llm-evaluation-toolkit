# llm-evaluation-toolkit
Python & SQL utilities for LLM evaluation, RLHF/SFT dataset prep, rubric scoring, and hallucination auditing.
### Inter-Annotator Agreement (IAA) Calculator (`iaa_calculator.py`)

A lightweight, zero-dependency Python module for measuring annotator consistency in LLM evaluation, RLHF preference labeling, and safety red-teaming workflows.

#### Features
- **Cohen's Kappa (`cohens_kappa`):** Measures pairwise agreement between two evaluators while accounting for chance agreement.
- **Fleiss' Kappa (`fleiss_kappa`):** Measures multi-rater agreement across 3+ evaluators on categorical grading rubrics.
- **Benchmark Interpretation (`interpret_kappa`):** Maps raw Kappa scores to the standard Landis & Koch agreement scale.

#### Quick Start
```bash
python iaa_calculator.py
'''

---

### RLHF & SFT Dataset Formatter (`rlhf_sft_formatter.py`)

A zero-dependency Python utility for validating, deduplicating, and exporting raw LLM evaluation data into training-ready JSONL formats for **Supervised Fine-Tuning (SFT)** and **Direct Preference Optimization (DPO) / RLHF**.

#### Features
- **SFT Chat Conversion (`format_sft_dataset`):** Converts raw prompt/response pairs into standard `messages` arrays with optional system prompt injection.
- **DPO Preference Validation (`format_dpo_dataset`):** Enforces non-empty fields and automatically filters out degenerate pairs where `chosen` and `rejected` responses are identical.
- **Normalized Deduplication:** Uses whitespace- and case-normalized SHA-256 hashing to catch near-identical duplicate prompts.
- **Audit Reporting (`ValidationReport`):** Tracks valid, duplicate, and malformed row counts alongside row-level error messages for QA pipelines.

#### Quick Start
```bash
python rlhf_sft_formatter.py
```
