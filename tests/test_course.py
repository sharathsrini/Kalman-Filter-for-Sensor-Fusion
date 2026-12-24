"""Every chapter must run from top to bottom, including its own checks."""

from pathlib import Path

import pytest

nbformat = pytest.importorskip("nbformat")
nbclient = pytest.importorskip("nbclient")

COURSE = Path(__file__).parent.parent / "course"


@pytest.mark.parametrize("chapter", sorted(COURSE.glob("*.ipynb")), ids=lambda p: p.stem)
def test_chapter_runs(chapter):
    notebook = nbformat.read(chapter, as_version=4)
    nbclient.NotebookClient(
        notebook, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(COURSE)}}
    ).execute()
