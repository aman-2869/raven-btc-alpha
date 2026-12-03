import json
from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def payloads():
    return json.loads((FIXTURES / "payloads.json").read_text())
