from __future__ import annotations

from dataclasses import dataclass, field

from sentence_transformers.base.data_collator import BaseDataCollator


@dataclass
class MultiVectorEncoderDataCollator(BaseDataCollator):
    """Data collator for :class:`~sentence_transformers.multi_vector_encoder.model.MultiVectorEncoder` training.

    Differs from :class:`~sentence_transformers.base.data_collator.BaseDataCollator` in the
    default task assignment: when ``router_mapping`` does not specify a task for a column, the first
    column defaults to ``"query"`` and the rest to ``"document"``. This matches the losses, which
    assign positionally (column 0 = query). Column names are not consulted. Use ``router_mapping``
    to override per-column.

    It also falls back to the model's own ``prompts`` for a column whose prompt is not set via
    ``prompts``, using the prompt that ``encode_query`` / ``encode_document`` would apply for that
    column's task. This keeps training inputs aligned with inference for models that carry
    ``[Q]``/``[D]`` markers in ``prompts``.
    """

    model_prompts: dict[str, str] | None = field(default=None, repr=False)

    def _get_task_for_column(self, column_name: str, column_position: int, router_mapping: dict[str, str]) -> str:
        task = router_mapping.get(column_name)
        if task is None:
            task = "query" if column_position == 0 else "document"
        return task

    def _get_prompt_for_column(
        self, prompts: str | dict[str, str] | None, column_name: str, task: str | None = None
    ) -> str | None:
        prompt = super()._get_prompt_for_column(prompts, column_name)
        # An explicit prompt (including an empty string) always wins over the model prompts.
        if prompt is not None or not self.model_prompts:
            return prompt
        if task == "query":
            candidates: tuple[str, ...] = ("query",)
        elif task == "document":
            candidates = ("document", "passage", "corpus")
        elif task is not None:
            candidates = (task,)
        else:
            return prompt
        for candidate in candidates:
            if candidate in self.model_prompts:
                return self.model_prompts[candidate]
        return prompt
