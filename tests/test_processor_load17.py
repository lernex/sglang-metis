# SPDX-License-Identifier: Apache-2.0
"""SGLang loads a Metis checkpoint's processor as its tokenizer, never through AutoProcessor.

A Metis-1.7 repository that ships the Transformers processor files carries an ``auto_map`` in
``processor_config.json``. Transformers reads that as custom code unless ``trust_remote_code`` is
set, so the default-trust path must not reach it. METIS17_MODEL_DIR points at a Metis-1.7 folder
whose tokenizer files the test copies.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest
import transformers

import sglang_metis


@pytest.fixture(scope="module", autouse=True)
def _registered():
    sglang_metis.register()


def _source() -> Path:
    value = os.environ.get("METIS17_MODEL_DIR")
    if not value or not (Path(value) / "tokenizer.json").exists():
        pytest.skip("no Metis-1.7 tokenizer: set METIS17_MODEL_DIR")
    return Path(value)


def _folder(tmp_path: Path, *, processor: bool) -> Path:
    src = _source()
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja", "config.json"):
        if (src / name).exists():
            shutil.copy(src / name, tmp_path / name)
    if processor:
        (tmp_path / "processor_config.json").write_text(
            json.dumps({"auto_map": {"AutoProcessor": "processing_metis17.Metis17Processor"},
                        "processor_class": "Metis17Processor"})
        )
    return tmp_path


def test_metis_folders_are_recognised_and_others_are_not(tmp_path):
    from sglang_metis import _is_metis_repo

    metis = tmp_path / "metis"
    metis.mkdir()
    (metis / "config.json").write_text(json.dumps({"architectures": ["Metis17ForCausalLM"], "model_type": "metis17"}))
    other = tmp_path / "other"
    other.mkdir()
    (other / "config.json").write_text(json.dumps({"architectures": ["LlamaForCausalLM"], "model_type": "llama"}))
    assert _is_metis_repo(str(metis))
    assert not _is_metis_repo(str(other))
    assert not _is_metis_repo(str(tmp_path / "missing"))


def test_metis_folder_with_processor_files_loads_its_tokenizer_without_autoprocessor(tmp_path, monkeypatch):
    from sglang.srt.utils.hf_transformers import processor as hf_processor
    from transformers import PreTrainedTokenizerBase

    folder = _folder(tmp_path, processor=True)

    def refuse(*args, **kwargs):
        raise AssertionError("AutoProcessor must not run for a Metis repository")

    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", refuse)
    loaded = hf_processor.get_processor(str(folder), trust_remote_code=False)
    assert isinstance(loaded, PreTrainedTokenizerBase)


def test_processor_files_do_not_change_what_sglang_loads(tmp_path):
    from sglang.srt.utils.hf_transformers import processor as hf_processor

    bare = tmp_path / "bare"
    with_files = tmp_path / "with_files"
    bare.mkdir()
    with_files.mkdir()
    _folder(bare, processor=False)
    _folder(with_files, processor=True)
    loaded_bare = hf_processor.get_processor(str(bare), trust_remote_code=False)
    loaded_with = hf_processor.get_processor(str(with_files), trust_remote_code=False)
    assert type(loaded_bare) is type(loaded_with)
    assert loaded_bare.get_vocab() == loaded_with.get_vocab()
