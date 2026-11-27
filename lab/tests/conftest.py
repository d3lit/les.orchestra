import re
import shutil
import sys
from pathlib import Path

import pytest

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))

from orch import schema  # noqa: E402

CONTRABASS = LAB.parent / "instruments" / "contrabass.orch.toml"
FS = 48000.0

#: Каталог временных файлов: обычный ``tmp_path`` pytest на Windows-sandbox
#: создаёт DACL, недоступный процессу, поэтому фикстура ниже перекрыта.
TMP_ROOT = LAB.parent / "renders" / "harness" / "_pytest_tmp"


@pytest.fixture
def sandbox_tmp_path(request):
    """Временный каталог под ``renders/`` — читаемый и удаляемый в sandbox."""
    name = re.sub(r"[^0-9A-Za-z_.-]+", "_", request.node.name)[:120]
    directory = TMP_ROOT / name
    shutil.rmtree(directory, ignore_errors=True)
    directory.mkdir(parents=True, exist_ok=True)
    try:
        yield directory
    finally:
        shutil.rmtree(directory, ignore_errors=True)


@pytest.fixture(scope="session")
def contrabass():
    return schema.load(CONTRABASS)


@pytest.fixture(scope="session")
def strings(contrabass):
    return contrabass.strings
