import os
os.environ['LITELLM_LOCAL_MODEL_COST_MAP'] = 'True'

import pytest
from tabulairity import core as tb

@pytest.fixture(autouse=True)
def isolated_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(tb, 'cacheConfig', dict(tb.cacheConfig, backend='sqlite'))
    monkeypatch.setattr(tb, 'cacheDatabase', str(tmp_path / 'cache.sqlite'))
    monkeypatch.setattr(tb, 'useCache', True)
    monkeypatch.setattr(tb, 'writeCache', True)
    monkeypatch.setattr(tb, 'promptDelay', 0)
    monkeypatch.setattr(tb, '_viz_enabled', False)
    monkeypatch.setattr(tb, 'sleep', lambda _: None)
