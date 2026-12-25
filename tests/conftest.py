from pathlib import Path

import numpy as np
import pytest

from fraudflux.evaluation.prequential import prepare, warm_batch
from fraudflux.feedback.scheduler import LabelDelay
from fraudflux.models.batch.xgb import BatchModel, train_batch_model
from fraudflux.registry.registry import JsonStore, ModelRegistry, load_artifact
from fraudflux.simulation.generator import StreamConfig

ARTIFACTS = Path(__file__).parents[1] / "artifacts" / "champion"


@pytest.fixture(scope="session")
def sudden():
    return prepare(StreamConfig(14_000, seed=3, scenario="sudden", intensity=0.9), LabelDelay(3))


@pytest.fixture(scope="session")
def small_model(sudden) -> BatchModel:
    w = warm_batch(sudden)
    return train_batch_model(w.X, w.y, w.amount, version="test-champion")


@pytest.fixture(scope="session")
def champion() -> BatchModel:
    record = ModelRegistry(JsonStore(ARTIFACTS / "registry.json")).champion()
    return BatchModel.from_bytes(load_artifact(ARTIFACTS / record.artifact_uri, record.checksum))


@pytest.fixture
def rng():
    return np.random.default_rng(0)
