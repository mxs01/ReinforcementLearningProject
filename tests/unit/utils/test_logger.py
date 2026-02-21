"""
Tests for utils.logger.setup_logger
"""

import logging
from unittest.mock import patch

import pytest

from utils.logger import setup_logger


class TestSetupLogger:
    """Tests for the setup_logger function."""

    @pytest.fixture(autouse=True)
    def _cleanup_logger(self) -> None:
        """Remove all handlers from the root logger after each test."""
        yield
        logger = logging.getLogger()
        logger.handlers.clear()
        logger.setLevel(logging.WARNING)

    def test_sets_correct_log_level_debug(self) -> None:
        setup_logger("DEBUG", enable_file_logging=False)
        logger = logging.getLogger()
        assert logger.level == logging.DEBUG

    def test_sets_correct_log_level_warning(self) -> None:
        setup_logger("WARNING", enable_file_logging=False)
        logger = logging.getLogger()
        assert logger.level == logging.WARNING

    def test_invalid_log_level_falls_back_to_info(self) -> None:
        setup_logger("NONEXISTENT", enable_file_logging=False)
        logger = logging.getLogger()
        assert logger.level == logging.INFO

    def test_console_handler_added_when_none_exists(self) -> None:
        logger = logging.getLogger()
        logger.handlers.clear()
        setup_logger("INFO", enable_file_logging=False)
        stream_handlers = [h for h in logger.handlers if isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)]
        assert len(stream_handlers) == 1

    def test_console_handler_not_duplicated_if_already_present(self) -> None:
        logger = logging.getLogger()
        logger.handlers.clear()
        existing = logging.StreamHandler()
        logger.addHandler(existing)

        setup_logger("INFO", enable_file_logging=False)
        stream_handlers = [h for h in logger.handlers if isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)]
        assert len(stream_handlers) == 1

    def test_file_logging_creates_file_handler_with_training_filename(self) -> None:
        """Mock FileHandler.__init__ to prevent actual file creation while
        keeping the real class intact for isinstance checks."""
        with patch.object(logging.FileHandler, "__init__", return_value=None) as mock_init:
            setup_logger("INFO", enable_file_logging=True, train=True)

        mock_init.assert_called_once()
        filepath = mock_init.call_args[0][0]
        assert "training_" in filepath
        assert filepath.endswith(".log")

    def test_file_logging_train_false_creates_evaluation_filename(self) -> None:
        with patch.object(logging.FileHandler, "__init__", return_value=None) as mock_init:
            setup_logger("INFO", enable_file_logging=True, train=False)

        mock_init.assert_called_once()
        filepath = mock_init.call_args[0][0]
        assert "evaluation_" in filepath
        assert filepath.endswith(".log")

    def test_enable_file_logging_false_does_not_add_file_handler(self) -> None:
        setup_logger("INFO", enable_file_logging=False)
        logger = logging.getLogger()
        file_handlers = [h for h in logger.handlers if isinstance(h, logging.FileHandler)]
        assert len(file_handlers) == 0
