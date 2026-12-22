from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from schema import LabelCode


def fleiss_kappa(rows: Sequence[Sequence[LabelCode]]) -> float:
    if not rows or any(len(row) != 3 for row in rows):
        raise ValueError("Fleiss kappa requires non-empty rows with three labels each")
    category_counts = [0, 0, 0, 0]
    row_agreement: list[float] = []
    for row in rows:
        counts = Counter(int(label) for label in row)
        for category in range(4):
            category_counts[category] += counts[category]
        row_agreement.append(sum(count * (count - 1) for count in counts.values()) / (3 * 2))
    observed = sum(row_agreement) / len(row_agreement)
    total_ratings = len(rows) * 3
    expected = sum((count / total_ratings) ** 2 for count in category_counts)
    if expected == 1:
        raise ValueError("Fleiss kappa is undefined when all ratings use one category")
    return (observed - expected) / (1 - expected)
