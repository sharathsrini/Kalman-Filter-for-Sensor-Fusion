"""Every chapter must run from top to bottom, including its own checks.

Chapter 9 uses a real recording. It is skipped until somebody has downloaded that.
"""

import os
from pathlib import Path

import pytest

nbformat = pytest.importorskip("nbformat")
nbclient = pytest.importorskip("nbclient")

COURSE = Path(__file__).parent.parent / "course"
RECORDING = (
    Path(os.environ.get("NCLT", Path.home() / ".cache" / "nclt")) / "2013-01-10" / "ms25.csv"
)


@pytest.mark.parametrize("chapter", sorted(COURSE.glob("*.ipynb")), ids=lambda p: p.stem)
def test_chapter_runs(chapter):
    if chapter.stem.startswith("09") and not RECORDING.exists():
        pytest.skip("needs the NCLT recording of 2013-01-10")
    notebook = nbformat.read(chapter, as_version=4)
    nbclient.NotebookClient(
        notebook, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(COURSE)}}
    ).execute()
