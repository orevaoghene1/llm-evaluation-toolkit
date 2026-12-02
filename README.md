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
