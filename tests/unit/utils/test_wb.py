"""
Tests for utils.wb — W&B utility functions.
"""

from unittest.mock import MagicMock, patch

import pytest

from utils.wb import (
    DeletionResult,
    _delete_with_retry,
    _extract_version_number,
    _get_run_username,
    download_model_artifact,
)


class TestDownloadModelArtifact:
    """Tests for download_model_artifact."""

    @patch("utils.wb.wandb")
    def test_correct_artifact_path_construction(self, mock_wandb: MagicMock) -> None:
        mock_api = MagicMock()
        mock_wandb.Api.return_value = mock_api
        mock_artifact = MagicMock()
        mock_api.artifact.return_value = mock_artifact
        mock_artifact.download.return_value = "/downloaded/path"
        mock_artifact.manifest.entries = {"model.pth": MagicMock()}

        artifact_dir, downloaded_filename = download_model_artifact(
            artifact_name="my_model",
            run_path="entity/project/run_id",
            tag="best",
        )

        mock_api.artifact.assert_called_once_with("entity/project/my_model:best")
        assert artifact_dir == "/downloaded/path"
        assert downloaded_filename == "model.pth"

    @patch("utils.wb.wandb")
    def test_run_path_with_only_two_parts(self, mock_wandb: MagicMock) -> None:
        mock_api = MagicMock()
        mock_wandb.Api.return_value = mock_api
        mock_artifact = MagicMock()
        mock_api.artifact.return_value = mock_artifact
        mock_artifact.download.return_value = "/some/dir"
        mock_artifact.manifest.entries = {"agent.pth": MagicMock()}

        artifact_dir, downloaded_filename = download_model_artifact(
            artifact_name="agent",
            run_path="myentity/myproject",
            tag="latest",
        )

        mock_api.artifact.assert_called_once_with("myentity/myproject/agent:latest")
        assert artifact_dir == "/some/dir"
        assert downloaded_filename == "agent.pth"

    @patch("utils.wb.wandb")
    def test_run_path_with_less_than_two_parts_raises(self, mock_wandb: MagicMock) -> None:
        mock_wandb.Api.return_value = MagicMock()

        with pytest.raises(ValueError, match="at least"):
            download_model_artifact(
                artifact_name="agent",
                run_path="only_one_part",
                tag="best",
            )


class TestDeletionResult:
    """Tests for the DeletionResult dataclass."""

    def test_default_empty_lists(self) -> None:
        result = DeletionResult()
        assert result.deleted == []
        assert result.skipped == []
        assert result.failed == []


class TestDeleteWithRetry:
    """Tests for _delete_with_retry."""

    def test_successful_deletion_on_first_try(self) -> None:
        delete_fn = MagicMock()
        label, success, msg = _delete_with_retry(delete_fn, "test-item")

        assert success is True
        assert msg == "deleted"
        delete_fn.assert_called_once()

    @patch("utils.wb.time.sleep")
    def test_retry_on_500_then_success(self, mock_sleep: MagicMock) -> None:
        delete_fn = MagicMock()
        delete_fn.side_effect = [Exception("server 500 error"), None]

        label, success, msg = _delete_with_retry(delete_fn, "test-item")

        assert success is True
        assert msg == "deleted"
        assert delete_fn.call_count == 2
        mock_sleep.assert_called_once()

    @patch("utils.wb.time.sleep")
    def test_max_retries_exceeded_returns_failure(self, mock_sleep: MagicMock) -> None:
        delete_fn = MagicMock(side_effect=Exception("server 500 error"))

        label, success, msg = _delete_with_retry(delete_fn, "test-item")

        assert success is False
        assert "500" in msg
        # _MAX_RETRIES is 3, so 3 attempts total
        assert delete_fn.call_count == 3


class TestExtractVersionNumber:
    """Tests for _extract_version_number."""

    def test_v42_returns_42(self) -> None:
        version = MagicMock()
        version.version = "v42"
        assert _extract_version_number(version) == 42

    def test_v0_returns_0(self) -> None:
        version = MagicMock()
        version.version = "v0"
        assert _extract_version_number(version) == 0

    def test_invalid_version_returns_none(self) -> None:
        version = MagicMock()
        version.version = "abc"
        assert _extract_version_number(version) is None


class TestGetRunUsername:
    """Tests for _get_run_username."""

    def test_extracts_username_from_attrs(self) -> None:
        run = MagicMock()
        run._attrs = {"user": {"username": "johndoe"}}
        assert _get_run_username(run) == "johndoe"

    def test_returns_none_on_missing_attrs(self) -> None:
        run = MagicMock()
        run._attrs = {}
        assert _get_run_username(run) is None
