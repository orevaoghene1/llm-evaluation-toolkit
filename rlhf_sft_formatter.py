"""
RLHF & SFT Dataset Formatter and Validator.

Validates raw LLM evaluation records, filters malformed or duplicate entries,
and exports clean JSONL datasets formatted for Supervised Fine-Tuning (SFT)
and Direct Preference Optimization (DPO) / RLHF pipelines.
"""

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Literal


Role = Literal["system", "user", "assistant"]


@dataclass
class ValidationReport:
    """Tracks dataset cleaning metrics during formatting."""

    total_records: int = 0
    valid_records: int = 0
    duplicates_removed: int = 0
    malformed_records: int = 0
    errors: list[str] = field(default_factory=list)


def _prompt_fingerprint(text: str) -> str:
    """Return a normalized SHA-256 hash for exact-match deduplication."""
    normalized = " ".join(text.strip().lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def format_sft_dataset(
    records: Iterable[dict[str, Any]],
    system_prompt: str | None = None,
    deduplicate: bool = True,
) -> tuple[list[dict[str, Any]], ValidationReport]:
    """
    Validate and convert prompt/response pairs into chat-style SFT format.

    Expected input schema per record:
        {"prompt": str, "response": str}

    Returns:
        A tuple of (formatted_records, ValidationReport).
    """
    report = ValidationReport()
    formatted: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()

    for idx, rec in enumerate(records):
        report.total_records += 1
        prompt = rec.get("prompt")
        response = rec.get("response")

        if not isinstance(prompt, str) or not prompt.strip():
            report.malformed_records += 1
            report.errors.append(f"Row {idx}: missing or empty 'prompt'.")
            continue

        if not isinstance(response, str) or not response.strip():
            report.malformed_records += 1
            report.errors.append(f"Row {idx}: missing or empty 'response'.")
            continue

        if deduplicate:
            fp = _prompt_fingerprint(prompt)
            if fp in seen_hashes:
                report.duplicates_removed += 1
                continue
            seen_hashes.add(fp)

        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt.strip()})
        messages.append({"role": "user", "content": prompt.strip()})
        messages.append({"role": "assistant", "content": response.strip()})

        formatted.append({"messages": messages})
        report.valid_records += 1

    return formatted, report


def format_dpo_dataset(
    records: Iterable[dict[str, Any]],
    deduplicate: bool = True,
) -> tuple[list[dict[str, str]], ValidationReport]:
    """
    Validate and convert preference pairs into DPO/RLHF format.

    Expected input schema per record:
        {"prompt": str, "chosen": str, "rejected": str}

    Rejects records where 'chosen' and 'rejected' are identical after stripping.
    """
    report = ValidationReport()
    formatted: list[dict[str, str]] = []
    seen_hashes: set[str] = set()

    for idx, rec in enumerate(records):
        report.total_records += 1
        prompt = rec.get("prompt")
        chosen = rec.get("chosen")
        rejected = rec.get("rejected")

        if not all(isinstance(v, str) and v.strip() for v in (prompt, chosen, rejected)):
            report.malformed_records += 1
            report.errors.append(f"Row {idx}: missing or empty prompt/chosen/rejected field.")
            continue

        assert isinstance(prompt, str) and isinstance(chosen, str) and isinstance(rejected, str)

        if chosen.strip() == rejected.strip():
            report.malformed_records += 1
            report.errors.append(f"Row {idx}: 'chosen' and 'rejected' responses are identical.")
            continue

        if deduplicate:
            fp = _prompt_fingerprint(prompt)
            if fp in seen_hashes:
                report.duplicates_removed += 1
                continue
            seen_hashes.add(fp)

        formatted.append(
            {
                "prompt": prompt.strip(),
                "chosen": chosen.strip(),
                "rejected": rejected.strip(),
            }
        )
        report.valid_records += 1

    return formatted, report


def export_jsonl(records: Iterable[dict[str, Any]], output_path: str | Path) -> Path:
    """Write formatted records to a UTF-8 JSONL file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return path


if __name__ == "__main__":
    raw_dpo_samples = [
        {
            "prompt": "Explain SQL indexing in one sentence.",
            "chosen": "A SQL index is a data structure that speeds up table lookups at the cost of extra storage and slower writes.",
            "rejected": "SQL indexing makes databases faster.",
        },
        {
            "prompt": "  explain sql indexing in one sentence. ",  # Duplicate
            "chosen": "Duplicate entry.",
            "rejected": "Another duplicate.",
        },
        {
            "prompt": "What is 2 + 2?",
            "chosen": "4",
            "rejected": "4",  # Invalid: identical chosen & rejected
        },
    ]

    dpo_data, dpo_report = format_dpo_dataset(raw_dpo_samples)
    print(f"DPO Valid: {dpo_report.valid_records}/{dpo_report.total_records}")
    print(f"Duplicates removed: {dpo_report.duplicates_removed}")
    print(f"Malformed: {dpo_report.malformed_records} -> {dpo_report.errors}")
    print("Sample output:", json.dumps(dpo_data[0], indent=2))
