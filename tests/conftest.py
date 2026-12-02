import os

os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
os.environ["MPLBACKEND"] = "Agg"
import pytest
from tabulairity import core


@pytest.fixture(autouse=True)
def local_only(monkeypatch):
    monkeypatch.setattr(core, "useCache", False)
    monkeypatch.setattr(core, "_viz_enabled", False)
