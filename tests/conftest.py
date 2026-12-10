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


# A full run keeps ~4 GB of tmp_path data and pytest keeps the last 3 runs' basetemp
# (12 GB on 2026-12-10, which filled the disk mid-run). Stop up front instead.
MIN_FREE_GIB = 8


def pytest_sessionstart(session):
    import shutil, tempfile
    free = shutil.disk_usage(tempfile.gettempdir()).free/1024**3
    selected = session.config.args
    if free < MIN_FREE_GIB and any(Path(a).resolve() == ROOT/'tests' for a in selected):
        pytest.exit(f'full suite needs about {MIN_FREE_GIB} GiB free on the temp volume, '
                    f'found {free:.1f} GiB. Check the scratchpad and pytest-of-* first '
                    f'(docs/lessons_learned.md 「使い捨ての出力は積み上がる」).', returncode=3)
