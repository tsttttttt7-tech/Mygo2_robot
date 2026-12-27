"""Lets the tests import the app's files (they live one folder up)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest  # noqa: E402

import known_tissues  # noqa: E402


@pytest.fixture(autouse=True)
def nothing_taught(monkeypatch, tmp_path_factory):
    """The tests must not depend on the tissues that this app was taught, and must not
    overwrite them."""
    monkeypatch.setattr(known_tissues, "FILE",
                        str(tmp_path_factory.getbasetemp() / "vact_known.npz"))
