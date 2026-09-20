import sys
from pathlib import Path

import pytest

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))

from orch import schema  # noqa: E402

CONTRABASS = LAB.parent / "instruments" / "contrabass.orch.toml"
FS = 48000.0


@pytest.fixture(scope="session")
def contrabass():
    return schema.load(CONTRABASS)


@pytest.fixture(scope="session")
def strings(contrabass):
    return contrabass.strings
