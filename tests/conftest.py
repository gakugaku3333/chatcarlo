"""Session-wide guards for the main test suite."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True, scope='session')
def no_detector_output_in_repository():
    """A GPU `run` without --detector-out writes chatcarlo_out/<hash>/ into the working
    directory (gpu/cli_run.py). A C3 test did that in the repository on 2026-12-06;
    tests must pass --detector-out into tmp_path instead."""
    target = ROOT/'chatcarlo_out'
    existed = target.exists()
    yield
    if not existed and target.exists():
        pytest.fail(f'a test wrote {target}; pass --detector-out into tmp_path')
