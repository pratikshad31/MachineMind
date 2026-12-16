
"""Heavy resources loaded once: models, reference data, explainer, retriever, neighbour index."""
from __future__ import annotations

import json
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.neighbors import NearestNeighbors

from machinemind.config import MIN_SIMILARITY, MODELS_DIR, RANDOM_SEED
from machinemind.ml.anomaly import ANOMALY_FEATURES
from machinemind.ml.explain import build_explainer
from machinemind.ml.features import TYPE_CATEGORIES, add_engineered_features, get_xy
from machinemind.ml.predict import load_failure_model
from machinemind.ml.split import load_split


class Resources:
    def __init__(self, models_dir=MODELS_DIR):
        self.model, self.meta = load_failure_model()
        self.explain_pipe = joblib.load(models_dir / "failure_explain_pipeline.joblib")
        self.anomaly = joblib.load(models_dir / "anomaly_iforest.joblib")
        self.ref_stats = json.loads((models_dir / "reference_stats.json").read_text())

        # Reference observations = TRAIN split (the model never saw val/test rows here)
        self.reference = load_split("train")
        self.warnings: list[str] = []

        trained_with = self.meta.get("versions", {}).get("sklearn")
        if trained_with and trained_with != sklearn.__version__:
            msg = f"sklearn {sklearn.__version__} differs from training version {trained_with}"
            self.warnings.append(msg)
            warnings.warn(msg)

        self._explainer = None
        self.explain_names: list[str] = []
        self._retriever = None
        self._neighbours = None

    @property
    def explainer(self):
        if self._explainer is None:
            bg = get_xy(self.reference)[0].sample(500, random_state=RANDOM_SEED)
            self._explainer, self.explain_names = build_explainer(self.explain_pipe, bg)
        return self._explainer

    
    @property
    def retriever(self):
        if self._retriever is None:
            from machinemind.rag.retriever import retrieve

            class RetrieverAdapter:
                def __init__(self, min_similarity):
                    self.min_similarity = min_similarity

                def retrieve(
                    self,
                    query,
                    k=5,
                    top_k=None,
                    machine_type=None,
                    **kwargs,
                ):
                    if top_k is None:
                        top_k = k

                    return retrieve(
                        query=query,
                        top_k=top_k,
                        machine_type=machine_type,
                        min_similarity=self.min_similarity,
                    )

            self._retriever = RetrieverAdapter(
                min_similarity=MIN_SIMILARITY
            )

        return self._retriever


    def nn_matrix(self, df: pd.DataFrame) -> np.ndarray:
        X = add_engineered_features(df)[ANOMALY_FEATURES]
        med = np.array([self.ref_stats[f]["median"] for f in ANOMALY_FEATURES])
        scale = np.array([self.ref_stats[f]["scale"] for f in ANOMALY_FEATURES])
        return (X.to_numpy(dtype=float) - med) / scale

    @property
    def neighbours(self):
        """(nn_by_type, reference_by_type, distance_cutoff). Neighbours are searched within the
        same Type. Cutoff = 95th percentile of leave-one-out nearest-neighbour distances inside
        the reference set: beyond it, a row is 'not similar to anything we have'."""
        if self._neighbours is None:
            nn_by, ref_by, loo = {}, {}, []

            for t in TYPE_CATEGORIES:
                sub = self.reference[self.reference["type"] == t].reset_index(drop=True)
                Z = self.nn_matrix(sub)
                nn_by[t], ref_by[t] = NearestNeighbors().fit(Z), sub
                loo.append(
                    NearestNeighbors().fit(Z).kneighbors(Z, n_neighbors=2)[0][:, 1]
                )

            self._neighbours = (
                nn_by,
                ref_by,
                float(np.quantile(np.concatenate(loo), 0.95)),
            )

        return self._neighbours
