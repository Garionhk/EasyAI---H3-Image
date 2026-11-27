"""Every program, and every .exe, says the same version."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from app import APP_NAME, VERSION_LABEL, __version__


def test_the_label_is_the_version():
    assert VERSION_LABEL == f"v{__version__}"
    assert all(part.isdigit() for part in __version__.split("."))


@pytest.fixture(scope="module")
def qt_app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_the_program_shows_it(qt_app, tmp_path):
    from app.config import Config
    from app.ui.main_window import MainWindow

    cfg = Config(tmp_path / "settings.json")
    cfg.set("auto_launch", False)
    title = MainWindow(cfg).windowTitle()
    assert VERSION_LABEL in title and APP_NAME in title


def test_setup_shows_it(qt_app):
    from setup.ui import SetupWindow

    assert VERSION_LABEL in SetupWindow().windowTitle()


@pytest.mark.parametrize("spec", ["EasyAIH3.spec", "EasyAIH3 Setup.spec"])
def test_every_build_asks_for_it(spec):
    text = (ROOT / spec).read_text(encoding="utf-8")
    assert "version=version_file(" in text
    assert "EasyAIH3.ico" in text
