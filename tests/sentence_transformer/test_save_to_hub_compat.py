"""Regression tests for the deprecated ``save_to_hub`` positional compatibility shim."""

from __future__ import annotations

import logging
from unittest.mock import Mock, patch

from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.modules import BoW


def test_save_to_hub_positional_organization_with_token_kwarg(caplog) -> None:
    """A positional organization plus a keyword token must reach push_to_hub, not raise TypeError."""
    model = SentenceTransformer(modules=[BoW(vocab=["hello", "world"])], device="cpu")

    with patch.object(model, "push_to_hub", new=Mock(return_value="local-upload-stub")) as upload:
        with caplog.at_level(logging.WARNING):
            result = model.save_to_hub("example-model", "example-org", token="not-a-real-token", private=True)

    assert result == "local-upload-stub"
    upload.assert_called_once()
    assert upload.call_args.kwargs["repo_id"] == "example-org/example-model"
    assert upload.call_args.kwargs["token"] == "not-a-real-token"
    assert upload.call_args.kwargs["private"] is True
    assert "save_to_hub" in caplog.text
    assert "deprecated" in caplog.text
    assert "organization" in caplog.text
