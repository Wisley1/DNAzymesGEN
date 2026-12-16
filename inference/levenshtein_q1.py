"""First-quartile screen against SequenceCraft.

Distance is the Levenshtein edit distance divided by the greater of the two
lengths, as in ``screening_pipeline/scripts/get_25_quantile.py``. The quartile
is computed inside the pool that already passed the classifier.
"""

import numpy as np

from inference.checkpoints import QUANTILE, SEQUENCECRAFT_CSV

try:
    import Levenshtein as _levenshtein
except ImportError:
    _levenshtein = None


def levenshtein(a: str, b: str) -> int:
    """Edit distance. Uses the C extension when python-Levenshtein is installed."""
    if _levenshtein is None:
        return _levenshtein_py(a, b)
    return int(_levenshtein.distance(a, b))


def _levenshtein_py(a: str, b: str) -> int:
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    previous = list(range(len(b) + 1))
    for i, left in enumerate(a, start=1):
        current = [i]
        for j, right in enumerate(b, start=1):
            insert = current[j - 1] + 1
            delete = previous[j] + 1
            replace = previous[j - 1] + (left != right)
            current.append(min(insert, delete, replace))
        previous = current
    return previous[-1]


def normalized_distance(query: str, reference: str) -> float:
    """Edit distance divided by the greater length. Empty input scores as 1."""
    longer = max(len(query), len(reference))
    if longer == 0:
        return 1.0
    return levenshtein(query, reference) / longer


def load_sequencecraft(path=SEQUENCECRAFT_CSV) -> list[str]:
    """Unique catalytic cores from column ``e``. Duplicates do not change the minimum."""
    import csv

    cores: list[str] = []
    seen: set[str] = set()
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "e" not in reader.fieldnames:
            raise ValueError(f"Column 'e' is missing in {path}")
        for record in reader:
            core = (record.get("e") or "").strip().upper()
            if not core or core in seen:
                continue
            if any(base not in "ACGT" for base in core):
                continue
            seen.add(core)
            cores.append(core)
    if not cores:
        raise ValueError(f"No SequenceCraft cores in {path}")
    return cores


def first_quartile(
    rows: list[dict],
    references: list[str],
    quantile: float = QUANTILE,
) -> tuple[list[dict], float | None]:
    """Keep rows whose nearest-core distance is at or below the pool quantile.

    Each row must contain ``sequence``. Nearest-core fields are written in place.
    """
    if not rows:
        return [], None
    if not references:
        raise ValueError("SequenceCraft reference set is empty")

    for row in rows:
        nearest = references[0]
        best = normalized_distance(row["sequence"], nearest)
        for reference in references[1:]:
            distance = normalized_distance(row["sequence"], reference)
            if distance < best:
                best = distance
                nearest = reference
        row["levenshtein_min"] = best
        row["nearest_sequencecraft"] = nearest

    cutoff = float(np.quantile([row["levenshtein_min"] for row in rows], quantile))
    kept = [row for row in rows if row["levenshtein_min"] <= cutoff]
    kept.sort(key=lambda row: (row["levenshtein_min"], -row["probability"], row["sequence"]))
    return kept, cutoff
