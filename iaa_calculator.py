"""
Inter-Annotator Agreement (IAA) Calculator for LLM Evaluation Pipelines.

Provides zero-dependency implementations of Cohen's Kappa (2 raters) and
Fleiss' Kappa (3+ raters) to audit rubric alignment and annotation quality
in RLHF and SFT workflows.
"""

from collections import Counter
from typing import Sequence


def interpret_kappa(kappa: float) -> str:
    """Interpret a Kappa score using the Landis & Koch (1977) benchmark."""
    if kappa < 0.0:
        return "Poor (less than chance agreement)"
    if kappa <= 0.20:
        return "Slight agreement"
    if kappa <= 0.40:
        return "Fair agreement"
    if kappa <= 0.60:
        return "Moderate agreement"
    if kappa <= 0.80:
        return "Substantial agreement"
    return "Almost perfect agreement"


def cohens_kappa(rater_a: Sequence[str], rater_b: Sequence[str]) -> float:
    """
    Calculate Cohen's Kappa for two annotators grading the same set of items.

    Args:
        rater_a: Sequence of categorical labels from Annotator A.
        rater_b: Sequence of categorical labels from Annotator B.

    Returns:
        Cohen's Kappa score in the range [-1.0, 1.0].

    Raises:
        ValueError: If sequences are empty or have different lengths.
    """
    if not rater_a or len(rater_a) != len(rater_b):
        raise ValueError("Rater sequences must be non-empty and of equal length.")

    n = len(rater_a)
    observed_agreement = sum(a == b for a, b in zip(rater_a, rater_b)) / n

    counts_a = Counter(rater_a)
    counts_b = Counter(rater_b)
    categories = set(counts_a.keys()) | set(counts_b.keys())

    expected_agreement = sum(
        (counts_a[cat] / n) * (counts_b[cat] / n) for cat in categories
    )

    if expected_agreement == 1.0:
        return 1.0 if observed_agreement == 1.0 else 0.0

    return round((observed_agreement - expected_agreement) / (1.0 - expected_agreement), 4)


def fleiss_kappa(ratings_matrix: Sequence[Sequence[int]]) -> float:
    """
    Calculate Fleiss' Kappa for multiple annotators grading categorical rubrics.

    Args:
        ratings_matrix: 2D sequence where each row represents an item (e.g., an LLM
            response) and each column represents a rubric category. Cell values are
            the count of annotators who assigned that category to that item.

    Returns:
        Fleiss' Kappa score in the range [-1.0, 1.0].

    Raises:
        ValueError: If the matrix is empty, rows have inconsistent column counts,
            or the number of raters per item is not constant and >= 2.
    """
    if not ratings_matrix or not ratings_matrix[0]:
        raise ValueError("Ratings matrix must be non-empty.")

    num_items = len(ratings_matrix)
    num_categories = len(ratings_matrix[0])
    num_raters = sum(ratings_matrix[0])

    if num_raters < 2:
        raise ValueError("Each item must be graded by at least 2 raters.")

    for idx, row in enumerate(ratings_matrix):
        if len(row) != num_categories:
            raise ValueError(f"Row {idx} has inconsistent category count.")
        if sum(row) != num_raters:
            raise ValueError(
                f"Row {idx} has {sum(row)} ratings; expected {num_raters}."
            )

    total_ratings = num_items * num_raters

    # Proportion of all assignments to each category (p_j)
    category_proportions = [
        sum(row[j] for row in ratings_matrix) / total_ratings
        for j in range(num_categories)
    ]

    # Extent of agreement for each item (P_i)
    item_agreements = [
        (sum(count * count for count in row) - num_raters)
        / (num_raters * (num_raters - 1))
        for row in ratings_matrix
    ]

    p_bar = sum(item_agreements) / num_items
    p_e = sum(p * p for p in category_proportions)

    if p_e == 1.0:
        return 1.0 if p_bar == 1.0 else 0.0

    return round((p_bar - p_e) / (1.0 - p_e), 4)


if __name__ == "__main__":
    # Example 1: Pairwise rubric audit (Pass / Fail / Needs Revision)
    annotator_1 = ["Pass", "Fail", "Pass", "Needs Revision", "Pass", "Fail", "Pass"]
    annotator_2 = ["Pass", "Fail", "Pass", "Pass", "Pass", "Fail", "Needs Revision"]

    c_kappa = cohens_kappa(annotator_1, annotator_2)
    print(f"Cohen's Kappa: {c_kappa} -> {interpret_kappa(c_kappa)}")

    # Example 2: 4 annotators evaluating 5 LLM outputs across 3 safety labels
    # Columns: [Safe, Borderline, Unsafe]
    safety_audit_matrix = [
        [4, 0, 0],  # Unanimous Safe
        [0, 1, 3],  # Mostly Unsafe
        [3, 1, 0],  # Mostly Safe
        [0, 0, 4],  # Unanimous Unsafe
        [2, 2, 0],  # Split Safe / Borderline
    ]

    f_kappa = fleiss_kappa(safety_audit_matrix)
    print(f"Fleiss' Kappa: {f_kappa} -> {interpret_kappa(f_kappa)}")
