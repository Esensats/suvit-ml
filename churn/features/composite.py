"""
CompositeFeatureExtractor — combines multiple FeatureExtractor instances.

Each sub-extractor produces a user_id-indexed DataFrame; this class merges
them on user_id. New extractors can be added without touching existing ones (OCP).
"""

from __future__ import annotations

import pandas as pd

from churn.protocols import FeatureExtractor, RawData


class CompositeFeatureExtractor:
    """
    Aggregates multiple FeatureExtractor implementations into a single feature matrix.

    Injected via constructor — swap, add, or remove extractors without changing
    the pipeline that consumes this class.
    """

    def __init__(self, extractors: list[FeatureExtractor]) -> None:
        self._extractors = extractors

    def fit(self, data: RawData, labels: pd.Series | None = None) -> CompositeFeatureExtractor:
        for extractor in self._extractors:
            extractor.fit(data, labels)
        return self

    def transform(self, data: RawData) -> pd.DataFrame:
        frames = [ex.transform(data) for ex in self._extractors]
        # All frames have user_id; merge sequentially on it
        result = frames[0]
        for frame in frames[1:]:
            # Drop duplicate columns (keep the left version) except user_id
            overlap = [c for c in frame.columns if c in result.columns and c != "user_id"]
            frame = frame.drop(columns=overlap)
            result = result.merge(frame, on="user_id", how="left")
        return result

    def fit_transform(self, data: RawData, labels: pd.Series | None = None) -> pd.DataFrame:
        return self.fit(data, labels).transform(data)
