from __future__ import annotations

import logging
from pathlib import Path
from unittest import mock

import pytest

from shared.state_root import ensure_state_dirs


def test_state_root_is_created_before_log_file_handler(tmp_path):
    state_root = tmp_path / "fresh-state-root"
    log_path = state_root / "analysis.log"

    ensure_state_dirs(state_root)
    handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    handler.emit(logging.makeLogRecord({"name": "bootstrap-test", "levelno": logging.INFO, "msg": "ok ✅"}))
    handler.close()

    assert log_path.exists()
    assert "ok ✅" in log_path.read_text(encoding="utf-8")


def test_main_bootstrap_invokes_state_dir_creation_and_utf8_log():
    source = Path("src/main_modern.py").read_text(encoding="utf-8")
    assert "ensure_state_dirs(_state_root)" in source
    assert "logging.FileHandler(log_file, mode='w', encoding='utf-8')" in source


def test_main_propagates_nonzero_exit_code(tmp_path):
    import sys

    src_dir = str(Path("src").resolve())
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)

    import main_modern

    fake_app = mock.MagicMock()
    fake_app.exec.return_value = 7
    fake_window = mock.MagicMock()

    with mock.patch.object(main_modern, "resolve_state_root", return_value=tmp_path), \
         mock.patch.object(main_modern, "load_install_profile", return_value={}), \
         mock.patch.object(main_modern, "QApplication", return_value=fake_app), \
         mock.patch.object(main_modern, "create_service_container", return_value=mock.MagicMock()), \
         mock.patch.object(main_modern, "ApplicationContext", return_value=mock.MagicMock()), \
         mock.patch.object(main_modern, "ModernChartAnalysisApp", return_value=fake_window):
        with pytest.raises(SystemExit) as exc_info:
            main_modern.main()

    assert exc_info.value.code == 7
    fake_window.cleanup_resources.assert_called_once()
