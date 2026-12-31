from __future__ import annotations

import builtins
import json
import os
from pathlib import Path

from sentence_transformers.sentence_transformer.modules.tokenizer import (
    PhraseTokenizer,
    WhitespaceTokenizer,
)


def _patch_ascii_default_open(monkeypatch, target_path: Path):
    real_open = builtins.open
    target_str = os.fspath(target_path)

    def open_with_ascii_default(file, mode="r", *args, **kwargs):
        is_target = isinstance(file, (str, os.PathLike)) and os.fspath(file) == target_str
        if is_target and "b" not in mode and kwargs.get("encoding") is None:
            kwargs["encoding"] = "ascii"
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", open_with_ascii_default)


def test_phrase_tokenizer_save_uses_utf8(tmp_path: Path, monkeypatch) -> None:
    tokenizer = PhraseTokenizer(vocab=["café", "résumé"])
    config_path = tmp_path / "phrasetokenizer_config.json"
    real_open = builtins.open
    seen_encodings: list[str | None] = []

    def tracking_open(file, mode="r", *args, **kwargs):
        if isinstance(file, (str, os.PathLike)) and os.fspath(file) == os.fspath(config_path) and "w" in mode:
            seen_encodings.append(kwargs.get("encoding"))
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", tracking_open)
    tokenizer.save(str(tmp_path))

    assert seen_encodings == ["utf-8"]
    loaded = PhraseTokenizer.load(str(tmp_path))
    assert loaded.vocab == ["café", "résumé"]


def test_whitespace_tokenizer_save_uses_utf8(tmp_path: Path, monkeypatch) -> None:
    tokenizer = WhitespaceTokenizer(vocab=["café", "日本語"])
    config_path = tmp_path / "whitespacetokenizer_config.json"
    real_open = builtins.open
    seen_encodings: list[str | None] = []

    def tracking_open(file, mode="r", *args, **kwargs):
        if isinstance(file, (str, os.PathLike)) and os.fspath(file) == os.fspath(config_path) and "w" in mode:
            seen_encodings.append(kwargs.get("encoding"))
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", tracking_open)
    tokenizer.save(str(tmp_path))

    assert seen_encodings == ["utf-8"]
    loaded = WhitespaceTokenizer.load(str(tmp_path))
    assert loaded.vocab == ["café", "日本語"]


def test_trainer_reads_utf8_shard_index(tmp_path: Path, monkeypatch) -> None:
    from transformers.utils import SAFE_WEIGHTS_INDEX_NAME

    from sentence_transformers.base.trainer import BaseTrainer

    index_path = tmp_path / SAFE_WEIGHTS_INDEX_NAME
    payload = {"weight_map": {"café.weight": "café.safetensors"}}
    index_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    _patch_ascii_default_open(monkeypatch, index_path)

    skip = BaseTrainer._checkpoint_push_skip_names(object(), str(tmp_path))
    assert "café.safetensors" in skip
