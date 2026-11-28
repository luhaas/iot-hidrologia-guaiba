"""Detectores nao supervisionados com interface unica: fit(X_normal) / score(X) (maior = mais anomalo)."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import RobustScaler

SEED = 42


class Detector:
    name = "base"

    def __init__(self, seed: int = SEED):
        self.seed = seed
        self.scaler = RobustScaler()

    def fit(self, X: np.ndarray) -> "Detector":
        Z = self.scaler.fit_transform(X)
        self._fit(np.clip(Z, -50, 50))
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        return self._score(np.clip(self.scaler.transform(X), -50, 50))


class IForest(Detector):
    name = "Isolation Forest"

    def _fit(self, Z):
        self.m = IsolationForest(n_estimators=200, random_state=self.seed, n_jobs=-1).fit(Z)

    def _score(self, Z):
        return -self.m.score_samples(Z)


class LOF(Detector):
    name = "LOF"

    def _fit(self, Z, max_train: int = 8000):
        if len(Z) > max_train:  # subamostra regular p/ limitar custo O(n^2)
            Z = Z[np.linspace(0, len(Z) - 1, max_train).astype(int)]
        self.m = LocalOutlierFactor(n_neighbors=35, novelty=True, n_jobs=-1).fit(Z)

    def _score(self, Z):
        return -self.m.score_samples(Z)


class Autoencoder(Detector):
    """Autoencoder denso (MLP encoder-decoder, gargalo de 3 unidades); score = erro de reconstrucao."""
    name = "Autoencoder"

    def _fit(self, Z):
        d = Z.shape[1]
        self.m = MLPRegressor(hidden_layer_sizes=(max(8, d), 3, max(8, d)), activation="tanh",
                              max_iter=200, early_stopping=True, random_state=self.seed).fit(Z, Z)

    def _score(self, Z):
        return ((self.m.predict(Z) - Z) ** 2).mean(axis=1)


MODELS = {"iforest": IForest, "lof": LOF, "autoencoder": Autoencoder}
