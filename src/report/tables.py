from __future__ import annotations

from dataclasses import asdict
from typing import Iterable

import pandas as pd

from src.experiments.common import ExperimentResult


def build_summary_table(results: Iterable[ExperimentResult]) -> pd.DataFrame:
    rows = []
    for r in results:
        d = asdict(r)
        d.pop("details", None)
        rows.append(d)
    return pd.DataFrame(rows)

