from __future__ import annotations

from typing import TYPE_CHECKING

from tokenizers import Tokenizer
from tokenizers.processors import TemplateProcessing

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


def bert_post_processor(cls_id: int | None, sep_id: int | None) -> TemplateProcessing:
    if hasattr(Tokenizer, "compile"):
        single: list[dict] = [{"seq": "A"}]
        if cls_id is not None:
            single.insert(0, {"ids": [cls_id]})
        if sep_id is not None:
            single.append({"ids": [sep_id]})
        return TemplateProcessing(single=single)

    template = ("[CLS] " if cls_id is not None else "") + "$A" + (" [SEP]" if sep_id is not None else "")
    special_tokens = [(token, idx) for token, idx in [("[CLS]", cls_id), ("[SEP]", sep_id)] if idx is not None]
    return TemplateProcessing(single=template, special_tokens=special_tokens)


def configure_prompt_tokens(model: SentenceTransformer, has_bos_token: bool, has_eos_token: bool) -> None:
    tokenizer = model.tokenizer
    tokenizer.cls_token_id = 400 if has_bos_token else None
    tokenizer.sep_token_id = 500 if has_eos_token else None
    tokenizer.backend_tokenizer.post_processor = bert_post_processor(tokenizer.cls_token_id, tokenizer.sep_token_id)

    ids = model.preprocess(["dummy text"])["input_ids"].flatten()
    assert (ids[0].item() == 400) == has_bos_token
    assert (ids[-1].item() == 500) == has_eos_token
