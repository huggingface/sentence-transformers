from __future__ import annotations

import json
import logging
import string
from collections import OrderedDict
from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal, overload

import numpy as np
import torch
from torch import Tensor, nn
from tqdm.autonotebook import tqdm
from transformers import AddedToken
from transformers.utils import logging as transformers_logging
from typing_extensions import TypeIs

from sentence_transformers.base import BaseModel
from sentence_transformers.base.modality_types import SingleInput
from sentence_transformers.base.modules import Normalize, Transformer
from sentence_transformers.base.modules.dense import Dense
from sentence_transformers.multi_vector_encoder.model_card import MultiVectorEncoderModelCardData
from sentence_transformers.multi_vector_encoder.modules import (
    BaseTokenPooling,
    HierarchicalTokenPooling,
    MultiVectorMask,
)
from sentence_transformers.multi_vector_encoder.modules.token_pooling import _normalize_token_embeddings
from sentence_transformers.multi_vector_encoder.scoring.colbert import _MaxSimScorer
from sentence_transformers.util import batch_to_device, load_file_path
from sentence_transformers.util.kernels import _split_kernel_config
from sentence_transformers.util.misc import _to_list, import_from_string
from sentence_transformers.util.similarity import SimilarityFunction
from sentence_transformers.util.tensor import _tensor_to_numpy, _unpad_token_embeddings, _validate_truncate_dim
from sentence_transformers.util.tensor import normalize_embeddings as _normalize_embeddings

if TYPE_CHECKING:
    from transformers import KernelConfig

logger = transformers_logging.get_logger(__name__)


# Rewrite PyLate's `pylate.*` refs to ST equivalents so we never import `pylate` at load (a no-op for native
# ST saves). The backbone Transformer holds the multi-vector knobs (query_length, query_expansion, ...)
# directly, so no class remapping is needed.
_CLASS_REF_ALIASES: dict[str, str] = {
    "pylate.models.Dense.Dense": "sentence_transformers.base.modules.dense.Dense",
}


@dataclass
class _LegacyStash:
    """Per-checkpoint values recovered from legacy save formats (PyLate v3 top-level config,
    Stanford-NLP ColBERT ``artifact.metadata``) that downstream load steps consume: prefix tokens
    to register on the tokenizer, multi-vector knobs to forward into ``Transformer.__init__`` via
    :meth:`MultiVectorEncoder._get_module_init_defaults`, and a skiplist word list to seed the
    default :class:`MultiVectorMask`. Empty for native MVE saves.
    """

    transformer_config: dict[str, Any] = field(default_factory=dict)
    prefixes: dict[str, str] = field(default_factory=dict)
    skiplist_words: list[str] | None = None
    is_pylate_v3: bool = False

    # Top-level PyLate keys that flow into ``Transformer.__init__`` via ``_get_module_init_defaults``.
    _PYLATE_TRANSFORMER_KEYS: ClassVar[tuple[str, ...]] = (
        "query_length",
        "document_length",
        "query_expansion",
    )


class MultiVectorEncoder(BaseModel):
    """
    Loads or creates a multi-vector / late-interaction (ColBERT-style) embedding model.

    Unlike :class:`~sentence_transformers.sentence_transformer.model.SentenceTransformer` which produces a single vector per input,
    :class:`MultiVectorEncoder` produces a *sequence* of vectors per input, one per token. Scoring between
    queries and documents is done with the MaxSim late-interaction operator: for each query token, take the
    max similarity to any document token, then sum across query tokens.

    Args:
        model_name_or_path (str or Path, optional): If a filepath on disk, loads the model from that path. Otherwise,
            tries to download a pre-trained MultiVectorEncoder model. If that fails, tries to construct a model
            from the Hugging Face Hub with that name. Defaults to None.
        modules (list[nn.Module], optional): A list of torch modules that are called sequentially. Can be used
            to create custom MultiVectorEncoder models from scratch. Defaults to None.
        device (str, optional): Device (like ``"cuda"``, ``"cpu"``, ``"mps"``, ``"npu"``, ``"neuron"``) that should be used
            for computation. If None, checks if a GPU can be used. Defaults to None.
        prompts (dict[str, str], optional): Standard ST prompts dict, prepended to inputs by the encode methods.
            For ColBERT-style models supply ``{"query": "[Q] ", "document": "[D] "}`` (or whatever the model's
            prefix tokens are). Legacy PyLate / Stanford-NLP checkpoints stored these as separate
            ``query_prefix`` / ``document_prefix`` fields and are auto-promoted on load.
        default_prompt_name (str, optional): The name of the prompt that should be used by default. If not set,
            no prompt will be applied. Defaults to None.
        cache_folder (str, optional): Path to store models. Can also be set by the
            ``SENTENCE_TRANSFORMERS_HOME`` environment variable. Defaults to None.
        trust_remote_code (bool, optional): Whether to allow for custom models defined on the Hub in their own
            modeling files. Defaults to False.
        revision (str, optional): The specific model version to use. Defaults to None.
        local_files_only (bool, optional): Whether to only look at local files. Defaults to False.
        token (bool or str, optional): Hugging Face authentication token for higher Hub rate limits and access to
            private or gated models your account can read. Defaults to None, which uses ``HF_TOKEN`` or
            credentials saved with ``hf auth login``, if available.
        model_kwargs (dict[str, Any], optional): Keyword arguments passed to the underlying Hugging Face
            Transformers model. Defaults to None.
        processor_kwargs (dict[str, Any], optional): Keyword arguments passed to the Hugging Face Transformers
            processor / tokenizer. Defaults to None.
        config_kwargs (dict[str, Any], optional): Keyword arguments passed to the Hugging Face Transformers
            config. Defaults to None.
        model_card_data (MultiVectorEncoderModelCardData, optional): A model card data object. Defaults to None.
        backend (str, optional): The backend to use for inference. Can be ``"torch"`` (default), ``"onnx"``,
            or ``"openvino"``. Defaults to ``"torch"``.
        similarity_fn_name (str or SimilarityFunction, optional): The name of the similarity function, either
            ``"maxsim"`` or ``"meanmaxsim"`` (MaxSim divided by the query's token count). Defaults to
            ``"maxsim"``.
        use_kernels (bool, optional): Enable default backbone, MaxSim, and Ward pooling kernels supported by the device.
            Requires the torch backend and compatible kernel dependencies. Defaults to False.
        kernel_config (KernelConfig, optional): Override backbone, MaxSim, or Ward kernel mappings. Providing a
            configuration also enables kernels. ``STMaxSim`` and ``STMaxSimPairwise`` configure model
            similarity and default loss scoring. ``STWardClustering`` configures hierarchical token
            pooling unless the pooler has explicit kernel settings. Other targets are passed to
            Transformers. Kernel configuration is runtime-only. Defaults to None.
        token_pooling (BaseTokenPooling, optional): Default pooling for encoding, applied before truncation.
            A per-call pooler overrides this default, which is not saved with the model. Defaults to None.
        truncate_dim (int, optional): Maximum number of dimensions to keep per token vector. Must be positive.
            Truncated vectors are L2-normalized. A per-call value overrides this default. If None, uses
            the saved setting or the model's full embedding dimension.
        query_length (int, optional): Per-task text max length applied when encoding queries. If provided,
            overrides the backbone :class:`~sentence_transformers.base.modules.Transformer`'s
            ``query_length`` after loading. Must be at least ``query_expansion["length"]`` when query
            expansion is enabled. Defaults to None (keeps the loaded setting).
        document_length (int, optional): Per-task text max length applied when encoding documents. If
            provided, overrides the backbone :class:`~sentence_transformers.base.modules.Transformer`'s
            ``document_length`` after loading. Defaults to None (keeps the loaded setting).

    Note:
        ``query_length`` and ``document_length`` live on the backbone
        :class:`~sentence_transformers.base.modules.Transformer` and are also proxied as properties on
        :class:`MultiVectorEncoder`. Expansion and masking knobs (``query_expansion``,
        ``skiplist_words``, …) live on the underlying modules
        (:class:`~sentence_transformers.base.modules.Transformer` and
        :class:`~sentence_transformers.multi_vector_encoder.modules.MultiVectorMask`). Saved checkpoints
        carry them in their config.

    Example:
        ::

            from sentence_transformers import MultiVectorEncoder

            # 1. Load a pretrained MultiVectorEncoder model
            model = MultiVectorEncoder("lightonai/LateOn")

            queries = ["What is the capital of France?"]
            documents = [
                "Paris is the capital of France.",
                "Berlin is the capital of Germany.",
            ]

            # 2. Encode queries and documents (note the asymmetric encode_query / encode_document split)
            query_embeddings = model.encode_query(queries)
            document_embeddings = model.encode_document(documents)

            # Each entry is a 2D tensor of shape (num_tokens_i, embedding_dim), variable-length per input.
            print(query_embeddings[0].shape)
            # torch.Size([10, 128])

            # 3. Score with MaxSim
            scores = model.similarity(query_embeddings, document_embeddings)
            print(scores)
            # tensor([[9.1129, 8.8769]], device='cuda:0')
    """

    model_card_data_class = MultiVectorEncoderModelCardData
    default_huggingface_organization: str | None = None
    _default_prompts: dict[str, str | None] = {"query": None, "document": None}
    _model_card_model_id_placeholder = "multi_vector_encoder_model_id"
    model_type: str = "MultiVectorEncoder"
    SUPPORTED_SIMILARITY_FN_NAMES: ClassVar[tuple[str, ...]] = (
        SimilarityFunction.MAXSIM.value,
        SimilarityFunction.MEAN_MAXSIM.value,
    )
    # Wider than the resolver's return type: the resolved MaxSim family takes extra scoring
    # kwargs, which similarity() and similarity_pairwise() forward.
    _similarity: Callable[..., Tensor]
    _similarity_pairwise: Callable[..., Tensor]

    def __init__(
        self,
        model_name_or_path: str | Path | None = None,
        *,
        modules: list[nn.Module] | None = None,
        device: str | None = None,
        prompts: dict[str, str] | None = None,
        default_prompt_name: str | None = None,
        cache_folder: str | None = None,
        trust_remote_code: bool = False,
        revision: str | None = None,
        local_files_only: bool = False,
        token: bool | str | None = None,
        model_kwargs: dict[str, Any] | None = None,
        processor_kwargs: dict[str, Any] | None = None,
        config_kwargs: dict[str, Any] | None = None,
        use_kernels: bool = False,
        kernel_config: KernelConfig | None = None,
        model_card_data: MultiVectorEncoderModelCardData | None = None,
        backend: Literal["torch", "onnx", "openvino"] = "torch",
        # MultiVectorEncoder-specific args
        similarity_fn_name: str | SimilarityFunction | None = None,
        token_pooling: BaseTokenPooling | None = None,
        truncate_dim: int | None = None,
        query_length: int | None = None,
        document_length: int | None = None,
    ) -> None:
        if isinstance(model_name_or_path, Path):
            model_name_or_path = str(model_name_or_path)

        # Stash before super().__init__ so _parse_model_config only falls back to saved config when unset.
        self.similarity_fn_name = similarity_fn_name
        self.token_pooling = token_pooling
        self.truncate_dim = truncate_dim
        # Legacy-checkpoint state populated by ``_parse_model_config`` (PyLate v3) and
        # ``_maybe_load_stanford_metadata`` (Stanford-NLP). Empty for native MVE saves.
        self._legacy = _LegacyStash()

        similarity_kernel_config = None
        self._token_pooling_kernel_config = None
        backbone_kernel_config = kernel_config
        if kernel_config is not None:
            self._token_pooling_kernel_config, backbone_kernel_config = _split_kernel_config(
                kernel_config, {"STWardClustering"}
            )
            similarity_kernel_config, backbone_kernel_config = _split_kernel_config(
                backbone_kernel_config, {"STMaxSim", "STMaxSimPairwise"}
            )

        super().__init__(
            model_name_or_path=model_name_or_path,
            modules=modules,
            device=device,
            cache_folder=cache_folder,
            trust_remote_code=trust_remote_code,
            revision=revision,
            local_files_only=local_files_only,
            token=token,
            model_kwargs=model_kwargs,
            use_kernels=use_kernels,
            kernel_config=backbone_kernel_config,
            processor_kwargs=processor_kwargs,
            config_kwargs=config_kwargs,
            model_card_data=model_card_data,
            backend=backend,
            prompts=prompts,
            default_prompt_name=default_prompt_name,
        )
        self.model_card_data: MultiVectorEncoderModelCardData
        self.kernel_config = deepcopy(kernel_config)
        if query_length is not None:
            self.query_length = query_length
        if document_length is not None:
            self.document_length = document_length

        for module in [*self.modules(), self.token_pooling]:
            if isinstance(module, HierarchicalTokenPooling):
                module._set_kernel_settings(self.use_kernels, self._token_pooling_kernel_config)

        if self.use_kernels:
            from transformers import KernelConfig

            scorer = _MaxSimScorer(
                similarity_kernel_config if similarity_kernel_config is not None else KernelConfig(),
                length_normalize=self.similarity_fn_name == SimilarityFunction.MEAN_MAXSIM.value,
            )
            self._similarity = scorer
            self._similarity_pairwise = scorer.pairwise

        module_list = list(self._modules.values())
        for index, module in enumerate(module_list):
            if (
                isinstance(module, Transformer)
                and module.query_expansion is not None
                and not any(isinstance(follower, MultiVectorMask) for follower in module_list[index + 1 :])
            ):
                logger.warning(
                    "query_expansion is set on the Transformer module, but no MultiVectorMask module "
                    "follows it. MultiVectorMask is what includes the expansion tokens in the scoring "
                    "mask, so without one they will not be scored. Add a MultiVectorMask module after "
                    "the Transformer."
                )

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "token_pooling":
            if value is not None and not isinstance(value, BaseTokenPooling):
                raise ValueError("token_pooling must be a BaseTokenPooling module or None.")
            return super(nn.Module, self).__setattr__(name, value)
        return super().__setattr__(name, value)

    def is_singular_input(self, inputs: Any) -> TypeIs[SingleInput]:
        """Check if the input is a single example rather than a batch. Redeclared with
        :class:`~typing_extensions.TypeIs` so type checkers narrow the branches in :meth:`encode`."""
        return super().is_singular_input(inputs)

    # Ordered overloads: the first match wins, so the all-defaults signatures come first and each
    # deviation pins its deviating flag as a required keyword. Singular inputs precede Sequence ones
    # so plain strings and bare conversations resolve as one input (both also match Sequence).
    @overload
    def encode_query(
        self,
        inputs: SingleInput,
        prompt_name: str | None = ...,
        prompt: str | None = ...,
        batch_size: int = ...,
        show_progress_bar: bool | None = ...,
        output_value: Literal["token_embeddings"] = ...,
        convert_to_numpy: Literal[False] = ...,
        device: str | torch.device | list[str | torch.device] | None = ...,
        normalize_embeddings: bool = ...,
        token_pooling: BaseTokenPooling | None = ...,
        truncate_dim: int | None = ...,
        pool: dict[Literal["input", "output", "processes"], Any] | None = ...,
        chunk_size: int | None = ...,
        **kwargs: Any,
    ) -> Tensor: ...

    @overload
    def encode_query(
        self,
        inputs: SingleInput,
        prompt_name: str | None = ...,
        prompt: str | None = ...,
        batch_size: int = ...,
        show_progress_bar: bool | None = ...,
        *,
        output_value: Literal["token_embeddings"] = ...,
        convert_to_numpy: Literal[True],
        device: str | torch.device | list[str | torch.device] | None = ...,
        normalize_embeddings: bool = ...,
        token_pooling: BaseTokenPooling | None = ...,
        truncate_dim: int | None = ...,
        pool: dict[Literal["input", "output", "processes"], Any] | None = ...,
        chunk_size: int | None = ...,
        **kwargs: Any,
    ) -> np.ndarray: ...

    @overload
    def encode_query(
        self,
        inputs: SingleInput,
        prompt_name: str | None = ...,
        prompt: str | None = ...,
        batch_size: int = ...,
        show_progress_bar: bool | None = ...,
        *,
        output_value: None,
        convert_to_numpy: bool = ...,
        device: str | torch.device | list[str | torch.device] | None = ...,
        normalize_embeddings: bool = ...,
        token_pooling: BaseTokenPooling | None = ...,
        truncate_dim: int | None = ...,
        pool: dict[Literal["input", "output", "processes"], Any] | None = ...,
        chunk_size: int | None = ...,
        **kwargs: Any,
    ) -> dict[str, Tensor]: ...

    @overload
    def encode_query(
        self,
        inputs: Sequence[SingleInput],
        prompt_name: str | None = ...,
        prompt: str | None = ...,
        batch_size: int = ...,
        show_progress_bar: bool | None = ...,
        output_value: Literal["token_embeddings"] = ...,
        convert_to_numpy: Literal[False] = ...,
        device: str | torch.device | list[str | torch.device] | None = ...,
        normalize_embeddings: bool = ...,
        token_pooling: BaseTokenPooling | None = ...,
        truncate_dim: int | None = ...,
        pool: dict[Literal["input", "output", "processes"], Any] | None = ...,
        chunk_size: int | None = ...,
        **kwargs: Any,
    ) -> list[Tensor]: ...

    @overload
    def encode_query(
        self,
        inputs: Sequence[SingleInput],
        prompt_name: str | None = ...,
        prompt: str | None = ...,
        batch_size: int = ...,
        show_progress_bar: bool | None = ...,
        *,
        output_value: Literal["token_embeddings"] = ...,
        convert_to_numpy: Literal[True],
        device: str | torch.device | list[str | torch.device] | None = ...,
        normalize_embeddings: bool = ...,
        token_pooling: BaseTokenPooling | None = ...,
        truncate_dim: int | None = ...,
        pool: dict[Literal["input", "output", "processes"], Any] | None = ...,
        chunk_size: int | None = ...,
        **kwargs: Any,
    ) -> list[np.ndarray]: ...

    @overload
    def encode_query(
        self,
        inputs: Sequence[SingleInput],
        prompt_name: str | None = ...,
        prompt: str | None = ...,
        batch_size: int = ...,
        show_progress_bar: bool | None = ...,
        *,
        output_value: None,
        convert_to_numpy: bool = ...,
        device: str | torch.device | list[str | torch.device] | None = ...,
        normalize_embeddings: bool = ...,
        token_pooling: BaseTokenPooling | None = ...,
        truncate_dim: int | None = ...,
        pool: dict[Literal["input", "output", "processes"], Any] | None = ...,
        chunk_size: int | None = ...,
        **kwargs: Any,
    ) -> list[dict[str, Tensor]]: ...

    # Catch-all so forwarding calls with union-typed arguments (e.g. from evaluators) still resolve.
    @overload
    def encode_query(
        self,
        inputs: Sequence[SingleInput] | SingleInput,
        prompt_name: str | None = ...,
        prompt: str | None = ...,
        batch_size: int = ...,
        show_progress_bar: bool | None = ...,
        output_value: Literal["token_embeddings"] | None = ...,
        convert_to_numpy: bool = ...,
        device: str | torch.device | list[str | torch.device] | None = ...,
        normalize_embeddings: bool = ...,
        token_pooling: BaseTokenPooling | None = ...,
        truncate_dim: int | None = ...,
        pool: dict[Literal["input", "output", "processes"], Any] | None = ...,
        chunk_size: int | None = ...,
        **kwargs: Any,
    ) -> list[Tensor] | list[np.ndarray] | Tensor | np.ndarray | list[dict[str, Tensor]] | dict[str, Tensor]: ...

    def encode_query(
        self,
        inputs: Sequence[SingleInput] | SingleInput,
        prompt_name: str | None = None,
        prompt: str | None = None,
        batch_size: int = 32,
        show_progress_bar: bool | None = None,
        output_value: Literal["token_embeddings"] | None = "token_embeddings",
        convert_to_numpy: bool = False,
        device: str | torch.device | list[str | torch.device] | None = None,
        normalize_embeddings: bool = False,
        token_pooling: BaseTokenPooling | None = None,
        truncate_dim: int | None = None,
        pool: dict[Literal["input", "output", "processes"], Any] | None = None,
        chunk_size: int | None = None,
        **kwargs: Any,
    ) -> list[Tensor] | list[np.ndarray] | Tensor | np.ndarray | list[dict[str, Tensor]] | dict[str, Tensor]:
        """Compute query embeddings. Uses the "query" prompt and routes through the query side.

        See :meth:`encode` for the full parameter documentation. This method differs only by:

        1. If no ``prompt_name`` or ``prompt`` is provided, it uses the ``"query"`` prompt from the model's
           ``prompts`` dictionary. This defaults to an empty string, which prevents fallback to ``default_prompt_name``.
        2. It sets the ``task`` to ``"query"``: the query prefix token is inserted, the max sequence length is
           ``query_length``, and (when ``query_expansion`` is set) the input is extended with expansion tokens.
        """
        if prompt_name is None and prompt is None and "query" in self.prompts:
            prompt_name = "query"

        return self.encode(
            inputs=inputs,
            prompt_name=prompt_name,
            prompt=prompt,
            batch_size=batch_size,
            show_progress_bar=show_progress_bar,
            output_value=output_value,
            convert_to_numpy=convert_to_numpy,
            device=device,
            normalize_embeddings=normalize_embeddings,
            token_pooling=token_pooling,
            truncate_dim=truncate_dim,
            pool=pool,
            chunk_size=chunk_size,
            task="query",
            **kwargs,
        )

    @overload
    def encode_document(
        self,
        inputs: SingleInput,
        prompt_name: str | None = ...,
        prompt: str | None = ...,
        batch_size: int = ...,
        show_progress_bar: bool | None = ...,
        output_value: Literal["token_embeddings"] = ...,
        convert_to_numpy: Literal[False] = ...,
        device: str | torch.device | list[str | torch.device] | None = ...,
        normalize_embeddings: bool = ...,
        token_pooling: BaseTokenPooling | None = ...,
        truncate_dim: int | None = ...,
        pool: dict[Literal["input", "output", "processes"], Any] | None = ...,
        chunk_size: int | None = ...,
        **kwargs: Any,
    ) -> Tensor: ...

    @overload
    def encode_document(
        self,
        inputs: SingleInput,
        prompt_name: str | None = ...,
        prompt: str | None = ...,
        batch_size: int = ...,
        show_progress_bar: bool | None = ...,
        *,
        output_value: Literal["token_embeddings"] = ...,
        convert_to_numpy: Literal[True],
        device: str | torch.device | list[str | torch.device] | None = ...,
        normalize_embeddings: bool = ...,
        token_pooling: BaseTokenPooling | None = ...,
        truncate_dim: int | None = ...,
        pool: dict[Literal["input", "output", "processes"], Any] | None = ...,
        chunk_size: int | None = ...,
        **kwargs: Any,
    ) -> np.ndarray: ...

    @overload
    def encode_document(
        self,
        inputs: SingleInput,
        prompt_name: str | None = ...,
        prompt: str | None = ...,
        batch_size: int = ...,
        show_progress_bar: bool | None = ...,
        *,
        output_value: None,
        convert_to_numpy: bool = ...,
        device: str | torch.device | list[str | torch.device] | None = ...,
        normalize_embeddings: bool = ...,
        token_pooling: BaseTokenPooling | None = ...,
        truncate_dim: int | None = ...,
        pool: dict[Literal["input", "output", "processes"], Any] | None = ...,
        chunk_size: int | None = ...,
        **kwargs: Any,
    ) -> dict[str, Tensor]: ...

    @overload
    def encode_document(
        self,
        inputs: Sequence[SingleInput],
        prompt_name: str | None = ...,
        prompt: str | None = ...,
        batch_size: int = ...,
        show_progress_bar: bool | None = ...,
        output_value: Literal["token_embeddings"] = ...,
        convert_to_numpy: Literal[False] = ...,
        device: str | torch.device | list[str | torch.device] | None = ...,
        normalize_embeddings: bool = ...,
        token_pooling: BaseTokenPooling | None = ...,
        truncate_dim: int | None = ...,
        pool: dict[Literal["input", "output", "processes"], Any] | None = ...,
        chunk_size: int | None = ...,
        **kwargs: Any,
    ) -> list[Tensor]: ...

    @overload
    def encode_document(
        self,
        inputs: Sequence[SingleInput],
        prompt_name: str | None = ...,
        prompt: str | None = ...,
        batch_size: int = ...,
        show_progress_bar: bool | None = ...,
        *,
        output_value: Literal["token_embeddings"] = ...,
        convert_to_numpy: Literal[True],
        device: str | torch.device | list[str | torch.device] | None = ...,
        normalize_embeddings: bool = ...,
        token_pooling: BaseTokenPooling | None = ...,
        truncate_dim: int | None = ...,
        pool: dict[Literal["input", "output", "processes"], Any] | None = ...,
        chunk_size: int | None = ...,
        **kwargs: Any,
    ) -> list[np.ndarray]: ...

    @overload
    def encode_document(
        self,
        inputs: Sequence[SingleInput],
        prompt_name: str | None = ...,
        prompt: str | None = ...,
        batch_size: int = ...,
        show_progress_bar: bool | None = ...,
        *,
        output_value: None,
        convert_to_numpy: bool = ...,
        device: str | torch.device | list[str | torch.device] | None = ...,
        normalize_embeddings: bool = ...,
        token_pooling: BaseTokenPooling | None = ...,
        truncate_dim: int | None = ...,
        pool: dict[Literal["input", "output", "processes"], Any] | None = ...,
        chunk_size: int | None = ...,
        **kwargs: Any,
    ) -> list[dict[str, Tensor]]: ...

    # Catch-all so forwarding calls with union-typed arguments (e.g. from evaluators) still resolve.
    @overload
    def encode_document(
        self,
        inputs: Sequence[SingleInput] | SingleInput,
        prompt_name: str | None = ...,
        prompt: str | None = ...,
        batch_size: int = ...,
        show_progress_bar: bool | None = ...,
        output_value: Literal["token_embeddings"] | None = ...,
        convert_to_numpy: bool = ...,
        device: str | torch.device | list[str | torch.device] | None = ...,
        normalize_embeddings: bool = ...,
        token_pooling: BaseTokenPooling | None = ...,
        truncate_dim: int | None = ...,
        pool: dict[Literal["input", "output", "processes"], Any] | None = ...,
        chunk_size: int | None = ...,
        **kwargs: Any,
    ) -> list[Tensor] | list[np.ndarray] | Tensor | np.ndarray | list[dict[str, Tensor]] | dict[str, Tensor]: ...

    def encode_document(
        self,
        inputs: Sequence[SingleInput] | SingleInput,
        prompt_name: str | None = None,
        prompt: str | None = None,
        batch_size: int = 32,
        show_progress_bar: bool | None = None,
        output_value: Literal["token_embeddings"] | None = "token_embeddings",
        convert_to_numpy: bool = False,
        device: str | torch.device | list[str | torch.device] | None = None,
        normalize_embeddings: bool = False,
        token_pooling: BaseTokenPooling | None = None,
        truncate_dim: int | None = None,
        pool: dict[Literal["input", "output", "processes"], Any] | None = None,
        chunk_size: int | None = None,
        **kwargs: Any,
    ) -> list[Tensor] | list[np.ndarray] | Tensor | np.ndarray | list[dict[str, Tensor]] | dict[str, Tensor]:
        """Compute document embeddings. Uses the first available of ``"document"`` / ``"passage"`` / ``"corpus"``
        prompts and routes through the document side.

        See :meth:`encode` for the full parameter documentation. This method differs only by:

        1. If no ``prompt_name`` or ``prompt`` is provided, it uses the first available of ``"document"`` /
           ``"passage"`` / ``"corpus"`` from the model's ``prompts`` dictionary.
        2. It sets the ``task`` to ``"document"``: the document prefix token is inserted, the max sequence
           length is ``document_length``, and skiplist tokens (e.g. punctuation) are excluded from the output.
        """
        if prompt_name is None and prompt is None:
            for candidate in ("document", "passage", "corpus"):
                if candidate in self.prompts:
                    prompt_name = candidate
                    break

        return self.encode(
            inputs=inputs,
            prompt_name=prompt_name,
            prompt=prompt,
            batch_size=batch_size,
            show_progress_bar=show_progress_bar,
            output_value=output_value,
            convert_to_numpy=convert_to_numpy,
            device=device,
            normalize_embeddings=normalize_embeddings,
            token_pooling=token_pooling,
            truncate_dim=truncate_dim,
            pool=pool,
            chunk_size=chunk_size,
            task="document",
            **kwargs,
        )

    @overload
    def encode(
        self,
        inputs: SingleInput,
        prompt_name: str | None = ...,
        prompt: str | None = ...,
        batch_size: int = ...,
        show_progress_bar: bool | None = ...,
        output_value: Literal["token_embeddings"] = ...,
        convert_to_numpy: Literal[False] = ...,
        device: str | torch.device | list[str | torch.device] | None = ...,
        normalize_embeddings: bool = ...,
        token_pooling: BaseTokenPooling | None = ...,
        truncate_dim: int | None = ...,
        pool: dict[Literal["input", "output", "processes"], Any] | None = ...,
        chunk_size: int | None = ...,
        task: str | None = ...,
        **kwargs: Any,
    ) -> Tensor: ...

    @overload
    def encode(
        self,
        inputs: SingleInput,
        prompt_name: str | None = ...,
        prompt: str | None = ...,
        batch_size: int = ...,
        show_progress_bar: bool | None = ...,
        *,
        output_value: Literal["token_embeddings"] = ...,
        convert_to_numpy: Literal[True],
        device: str | torch.device | list[str | torch.device] | None = ...,
        normalize_embeddings: bool = ...,
        token_pooling: BaseTokenPooling | None = ...,
        truncate_dim: int | None = ...,
        pool: dict[Literal["input", "output", "processes"], Any] | None = ...,
        chunk_size: int | None = ...,
        task: str | None = ...,
        **kwargs: Any,
    ) -> np.ndarray: ...

    @overload
    def encode(
        self,
        inputs: SingleInput,
        prompt_name: str | None = ...,
        prompt: str | None = ...,
        batch_size: int = ...,
        show_progress_bar: bool | None = ...,
        *,
        output_value: None,
        convert_to_numpy: bool = ...,
        device: str | torch.device | list[str | torch.device] | None = ...,
        normalize_embeddings: bool = ...,
        token_pooling: BaseTokenPooling | None = ...,
        truncate_dim: int | None = ...,
        pool: dict[Literal["input", "output", "processes"], Any] | None = ...,
        chunk_size: int | None = ...,
        task: str | None = ...,
        **kwargs: Any,
    ) -> dict[str, Tensor]: ...

    @overload
    def encode(
        self,
        inputs: Sequence[SingleInput],
        prompt_name: str | None = ...,
        prompt: str | None = ...,
        batch_size: int = ...,
        show_progress_bar: bool | None = ...,
        output_value: Literal["token_embeddings"] = ...,
        convert_to_numpy: Literal[False] = ...,
        device: str | torch.device | list[str | torch.device] | None = ...,
        normalize_embeddings: bool = ...,
        token_pooling: BaseTokenPooling | None = ...,
        truncate_dim: int | None = ...,
        pool: dict[Literal["input", "output", "processes"], Any] | None = ...,
        chunk_size: int | None = ...,
        task: str | None = ...,
        **kwargs: Any,
    ) -> list[Tensor]: ...

    @overload
    def encode(
        self,
        inputs: Sequence[SingleInput],
        prompt_name: str | None = ...,
        prompt: str | None = ...,
        batch_size: int = ...,
        show_progress_bar: bool | None = ...,
        *,
        output_value: Literal["token_embeddings"] = ...,
        convert_to_numpy: Literal[True],
        device: str | torch.device | list[str | torch.device] | None = ...,
        normalize_embeddings: bool = ...,
        token_pooling: BaseTokenPooling | None = ...,
        truncate_dim: int | None = ...,
        pool: dict[Literal["input", "output", "processes"], Any] | None = ...,
        chunk_size: int | None = ...,
        task: str | None = ...,
        **kwargs: Any,
    ) -> list[np.ndarray]: ...

    @overload
    def encode(
        self,
        inputs: Sequence[SingleInput],
        prompt_name: str | None = ...,
        prompt: str | None = ...,
        batch_size: int = ...,
        show_progress_bar: bool | None = ...,
        *,
        output_value: None,
        convert_to_numpy: bool = ...,
        device: str | torch.device | list[str | torch.device] | None = ...,
        normalize_embeddings: bool = ...,
        token_pooling: BaseTokenPooling | None = ...,
        truncate_dim: int | None = ...,
        pool: dict[Literal["input", "output", "processes"], Any] | None = ...,
        chunk_size: int | None = ...,
        task: str | None = ...,
        **kwargs: Any,
    ) -> list[dict[str, Tensor]]: ...

    # Catch-all so forwarding calls with union-typed arguments (e.g. from encode_query) still resolve.
    @overload
    def encode(
        self,
        inputs: Sequence[SingleInput] | SingleInput,
        prompt_name: str | None = ...,
        prompt: str | None = ...,
        batch_size: int = ...,
        show_progress_bar: bool | None = ...,
        output_value: Literal["token_embeddings"] | None = ...,
        convert_to_numpy: bool = ...,
        device: str | torch.device | list[str | torch.device] | None = ...,
        normalize_embeddings: bool = ...,
        token_pooling: BaseTokenPooling | None = ...,
        truncate_dim: int | None = ...,
        pool: dict[Literal["input", "output", "processes"], Any] | None = ...,
        chunk_size: int | None = ...,
        task: str | None = ...,
        **kwargs: Any,
    ) -> list[Tensor] | list[np.ndarray] | Tensor | np.ndarray | list[dict[str, Tensor]] | dict[str, Tensor]: ...

    def encode(
        self,
        inputs: Sequence[SingleInput] | SingleInput,
        prompt_name: str | None = None,
        prompt: str | None = None,
        batch_size: int = 32,
        show_progress_bar: bool | None = None,
        output_value: Literal["token_embeddings"] | None = "token_embeddings",
        convert_to_numpy: bool = False,
        device: str | torch.device | list[str | torch.device] | None = None,
        normalize_embeddings: bool = False,
        token_pooling: BaseTokenPooling | None = None,
        truncate_dim: int | None = None,
        pool: dict[Literal["input", "output", "processes"], Any] | None = None,
        chunk_size: int | None = None,
        task: str | None = None,
        **kwargs: Any,
    ) -> list[Tensor] | list[np.ndarray] | Tensor | np.ndarray | list[dict[str, Tensor]] | dict[str, Tensor]:
        """Compute multi-vector token-level embeddings.

        .. tip::

            Prefer :meth:`encode_query` and :meth:`encode_document` for retrieval tasks. They set the
            ``task`` for you and route through the correct prefix / length / masking. Use :meth:`encode`
            directly only when you want to override the ``task`` explicitly.

        Args:
            inputs: The inputs to embed. Can be a string, a list of strings, or multimodal inputs
                (dicts, images, arrays).
            prompt_name (str, optional): The name of the prompt to use for encoding.
            prompt (str, optional): A prompt string to prepend to each input. Overrides ``prompt_name``.
            batch_size (int, optional): Batch size for the forward pass. Defaults to 32.
            show_progress_bar (bool, optional): Whether to show a progress bar. Defaults to None (auto).
            output_value (str, optional): ``"token_embeddings"`` (default) returns per-input token
                embeddings, sliced by the scoring mask when present. Without a mask, all token embeddings are
                returned, including any padding introduced by the processor. ``None`` returns the raw per-input module
                output dicts instead: every feature key (``token_embeddings``, ``attention_mask``,
                and any extra keys custom modules wrote), unsliced and padded to each batch's
                longest input. With ``None``, pooling and truncation still apply, but
                ``normalize_embeddings`` and conversion options do not.
            convert_to_numpy (bool, optional): If True, returns a list of :class:`numpy.ndarray` and moves
                each batch to the CPU as it is encoded. Defaults to False, so embeddings stay on
                ``device``: scoring them with :meth:`similarity` then needs no transfer, which is worth
                multiples on an accelerator. Set it for corpora too large to keep in device memory.
                Multi-process encoding (a ``pool``, or a list of ``device``s) always returns on the CPU,
                since embeddings are moved there to cross the process boundary.
            device (str, torch.device, list, or None): Device(s) for computation. A single device moves the
                model there unless a `device_map` or Accelerate hooks control placement, a list uses multi-process encoding, and
                None uses the model's current device. Defaults to None.
            normalize_embeddings (bool, optional): Whether to L2-normalize token embeddings before pooling.
                Defaults to False.
            token_pooling (BaseTokenPooling, optional): Pooling applied after the forward pipeline, to
                inputs selected by the pooler's ``tasks`` (documents by default). If None, uses the
                model's default pooler.
            truncate_dim (int, optional): Maximum number of dimensions to keep per token vector. Must be positive.
                Vectors are truncated and L2-normalized after pooling. If None, uses the model's default.
            pool (dict, optional): A multi-process pool created via :meth:`start_multi_process_pool`.
            chunk_size (int, optional): Chunk size for multi-process encoding.
            task (str, optional): One of ``"query"``, ``"document"``. Sets the prefix / length /
                masking strategy.

        Returns:
            list[Tensor] | list[ndarray] | Tensor | ndarray: By default, a list of per-input 2D tensors of
            shape ``(num_tokens_i, embedding_dim)`` (variable-length) on ``device``, or numpy arrays with
            ``convert_to_numpy=True``. With ``output_value=None``, a list of per-input feature dicts
            (including the ``attention_mask`` when provided). If a single string is passed, the outer list
            is unwrapped (e.g. a bare 2D tensor for the default).
        """
        if show_progress_bar is None:
            show_progress_bar = logger.getEffectiveLevel() in (logging.INFO, logging.DEBUG)

        if batch_size <= 0:
            raise ValueError(f"batch_size must be a positive integer, got {batch_size}.")

        truncate_dim = self.truncate_dim if truncate_dim is None else _validate_truncate_dim(truncate_dim)
        if token_pooling is None:
            token_pooling = self.token_pooling

        if output_value not in ("token_embeddings", None):
            raise ValueError(
                f'output_value must be "token_embeddings" or None (raw per-input feature dicts), got {output_value!r}.'
            )
        if output_value is None:
            convert_to_numpy = False

        is_singular_input = self.is_singular_input(inputs)
        if is_singular_input:
            inputs = [inputs]
        elif not isinstance(inputs, list):
            materialized: list[SingleInput] = _to_list(inputs)
            inputs = materialized

        # Validate kwargs (matching SparseEncoder.encode behaviour).
        model_kwargs = self.get_model_kwargs()
        if unused_kwargs := set(kwargs) - set(model_kwargs) - {"task", "processing_kwargs"}:
            if "convert_to_tensor" in unused_kwargs:
                # Named because every other model type takes it, so the generic message below would
                # read as a model quirk rather than as a shape that does not exist here.
                raise ValueError(
                    f"{self.__class__.__name__}.encode() has no `convert_to_tensor`: it stacks embeddings into "
                    "one tensor on the other model types, and multi-vector embeddings are variable-length, so "
                    "there is nothing to stack. Encoding already returns a list of tensors. Drop the argument, "
                    "or pass `convert_to_numpy=True` for a list of arrays."
                )
            raise ValueError(
                f"{self.__class__.__name__}.encode() has been called with additional keyword arguments that "
                f"this model does not use: {list(unused_kwargs)}."
            )

        prompt = self._resolve_prompt(prompt, prompt_name)

        inference_kwargs = dict(
            prompt=prompt,
            batch_size=batch_size,
            show_progress_bar=show_progress_bar,
            output_value=output_value,
            save_to_cpu=convert_to_numpy,
            normalize_embeddings=normalize_embeddings,
            token_pooling=token_pooling,
            truncate_dim=truncate_dim,
            task=task,
            **kwargs,
        )
        use_multi_process = pool is not None or (isinstance(device, list) and len(device) > 0)
        if use_multi_process:
            result = self._multi_process(inputs, pool=pool, device=device, chunk_size=chunk_size, **inference_kwargs)
        elif self._distributed_inference is not None and device is None:
            result = self._distributed_inference(inputs, **inference_kwargs)
        else:
            result = self._inference(inputs, device=device, **inference_kwargs)

        if convert_to_numpy:
            result = [_tensor_to_numpy(emb) for emb in result]

        if is_singular_input:
            result = result[0]

        return result

    def _inference(
        self,
        inputs: list,
        *,
        prompt: str | None,
        batch_size: int,
        show_progress_bar: bool,
        output_value: str | None,
        save_to_cpu: bool,
        normalize_embeddings: bool,
        token_pooling: BaseTokenPooling | None,
        truncate_dim: int | None,
        task: str | None,
        device: str | torch.device | None = None,
        **kwargs,
    ) -> list[Tensor] | list[dict[str, Any]]:
        """Run local inference on normalized inputs with resolved arguments."""
        is_query = task == "query"

        if isinstance(token_pooling, HierarchicalTokenPooling):
            token_pooling._set_kernel_settings(self.use_kernels, self._token_pooling_kernel_config)

        device = self._resolve_inference_device(device)
        self.eval()

        all_embeddings: list[Any] = []
        length_sorted_idx = np.argsort([-self._input_length(sen) for sen in inputs])
        inputs_sorted = [inputs[idx] for idx in length_sorted_idx]

        batch_starts = range(0, len(inputs_sorted), batch_size)
        if show_progress_bar:
            desc = f"Encoding {'queries' if is_query else 'documents'}"
            batch_starts = tqdm(batch_starts, desc=desc)
        for start_index in batch_starts:
            inputs_batch = inputs_sorted[start_index : start_index + batch_size]
            features = self.preprocess(inputs_batch, prompt=prompt, task=task, **kwargs)
            features = batch_to_device(features, device)

            with torch.inference_mode():
                # Route through __call__ so that model.compile() applies to the forward pass.
                features = self(features, task=task, **kwargs)
                if output_value is None:
                    # Unlike normalization, pooling applies here, as ST's truncate_dim does.
                    # The pooling's own ``tasks`` gate decides whether this task is pooled.
                    if token_pooling is not None:
                        if token_pooling.applies_to(task) and any(
                            isinstance(module, BaseTokenPooling) for module in self
                        ):
                            logger.warning_once(
                                "This model already includes token pooling in its pipeline. The additional "
                                "`token_pooling` pools further on top of it (compounding)."
                            )
                        features = token_pooling(features, task=task)
                    if truncate_dim is not None:
                        features["token_embeddings"] = _normalize_token_embeddings(
                            features["token_embeddings"][..., :truncate_dim]
                        )
                    # Raw per-input module outputs, unsliced. Batch-first tensors are split per
                    # input, other values (ints, strings, flattened tensors) are carried as-is.
                    for idx in range(len(inputs_batch)):
                        item = {}
                        for name, value in features.items():
                            is_batch_first = (
                                isinstance(value, Tensor) and value.ndim > 0 and value.shape[0] == len(inputs_batch)
                            )
                            item[name] = value[idx] if is_batch_first else value
                        all_embeddings.append(item)
                    continue
                batch_embeddings = _unpad_token_embeddings(features)
                if normalize_embeddings:
                    batch_embeddings = [_normalize_embeddings(emb) for emb in batch_embeddings]

            # The pooling's own ``tasks`` gate decides whether this task is
            # pooled. Compounds on top of any pooling baked into the pipeline (supported, but
            # noted once in case it's unexpected).
            if token_pooling is not None:
                if token_pooling.applies_to(task) and any(isinstance(module, BaseTokenPooling) for module in self):
                    logger.warning_once(
                        "This model already includes token pooling in its pipeline. The additional "
                        "`token_pooling` pools further on top of it (compounding)."
                    )
                batch_embeddings = token_pooling.pool(batch_embeddings, task=task)

            if truncate_dim is not None:
                batch_embeddings = [_normalize_token_embeddings(emb[..., :truncate_dim]) for emb in batch_embeddings]

            if save_to_cpu:
                batch_embeddings = [emb.cpu() for emb in batch_embeddings]

            all_embeddings.extend(batch_embeddings)

        # Restore original order
        all_embeddings = [all_embeddings[idx] for idx in np.argsort(length_sorted_idx)]

        return all_embeddings

    @property
    def similarity_fn_name(self) -> Literal["maxsim", "meanmaxsim"]:
        """The similarity function used by :meth:`similarity` and :meth:`similarity_pairwise`. Set it to
        ``"meanmaxsim"`` for a model trained with length-normalized scoring, so evaluators and the model
        card score the way training did. Defaults to ``"maxsim"`` on first access if not explicitly set."""
        if self._similarity_fn_name is None:
            self.similarity_fn_name = SimilarityFunction.MAXSIM
        return self._similarity_fn_name

    @similarity_fn_name.setter
    def similarity_fn_name(
        self,
        value: Literal["maxsim", "meanmaxsim"] | SimilarityFunction | None,
    ) -> None:
        if isinstance(value, SimilarityFunction):
            value = value.value
        if value is not None and value not in self.SUPPORTED_SIMILARITY_FN_NAMES:
            if value == "xtr":
                raise ValueError(
                    f"MultiVectorEncoder only supports {self.SUPPORTED_SIMILARITY_FN_NAMES} as the model-level "
                    "similarity. XTR is a training-time scoring: pass xtr_scores (or a configured XTRScores) "
                    "as a loss's similarity_fct instead. XTR's global top-k runs over the in-batch token "
                    "pool, so a pair's score depends on batch composition and is not well defined here."
                )
            raise ValueError(
                f"MultiVectorEncoder only supports {self.SUPPORTED_SIMILARITY_FN_NAMES}, got {value!r}. "
                "Cosine / dot / euclidean / manhattan are defined on single vectors and don't compose "
                "with ragged per-token embeddings."
            )
        self._similarity_fn_name = value
        if value is not None:
            if isinstance(getattr(self, "_similarity", None), _MaxSimScorer):
                self._similarity.length_normalize = value == SimilarityFunction.MEAN_MAXSIM.value
            else:
                self._similarity = SimilarityFunction.to_similarity_fn(value)
                self._similarity_pairwise = SimilarityFunction.to_similarity_pairwise_fn(value)

    def similarity(
        self,
        embeddings1: Tensor | np.ndarray | list[Tensor] | list[np.ndarray],
        embeddings2: Tensor | np.ndarray | list[Tensor] | list[np.ndarray],
        **kwargs: Any,
    ) -> Tensor:
        """Compute the all-pairs score matrix between two collections of multi-vector embeddings, using
        this model's :attr:`similarity_fn_name`.

        Args:
            embeddings1 (Union[Tensor, ndarray, list]): Query embeddings, as a list of
                [num_tokens_i, embedding_dim]-shaped tensors or arrays, a padded
                [num_embeddings_1, num_tokens, embedding_dim]-shaped tensor, or a single
                [num_tokens, embedding_dim]-shaped tensor scored as a batch of one.
            embeddings2 (Union[Tensor, ndarray, list]): Document embeddings, in the same forms.
            **kwargs: Forwarded to the scoring function, :func:`~sentence_transformers.util.similarity.maxsim`
                or :func:`~sentence_transformers.util.similarity.mean_maxsim`. Particularly useful options include:

                - ``device``: Run the scoring on this device. The returned scores stay on the
                  documents' device either way.
                - ``chunk_elements``: Cap how much of the corpus is scored at once. The budget is an
                  element count over this function's own intermediates, so a value tuned here does
                  not carry over to :meth:`similarity_pairwise`, which packs pairs instead.
                - ``length_normalize``: Divide each score by the number of real query tokens
                  (True scores MeanMaxSim, False plain MaxSim).

        Returns:
            Tensor: A [num_embeddings_1, num_embeddings_2]-shaped torch tensor with scores, on the
            documents' device.

        Example::

            >>> model = MultiVectorEncoder("lightonai/GTE-ModernColBERT-v1")
            >>> query_embeddings = model.encode_query(["What is the capital of France?"])
            >>> document_embeddings = model.encode_document(["Paris is the capital of France.", "Berlin is the capital of Germany."])
            >>> model.similarity(query_embeddings, document_embeddings)
            tensor([[..., ...]])
        """
        self.similarity_fn_name  # noqa: B018 (trigger lazy init)
        return self._similarity(embeddings1, embeddings2, **kwargs)

    def similarity_pairwise(
        self,
        embeddings1: Tensor | np.ndarray | list[Tensor] | list[np.ndarray],
        embeddings2: Tensor | np.ndarray | list[Tensor] | list[np.ndarray],
        **kwargs: Any,
    ) -> Tensor:
        """Compute the pairwise score vector between matched query / document pairs, using this
        model's :attr:`similarity_fn_name`.

        Args:
            embeddings1 (Union[Tensor, ndarray, list]): Query embeddings, as a list of
                [num_tokens_i, embedding_dim]-shaped tensors or arrays, a padded
                [num_embeddings, num_tokens, embedding_dim]-shaped tensor, or a single
                [num_tokens, embedding_dim]-shaped tensor scored as a batch of one.
            embeddings2 (Union[Tensor, ndarray, list]): Document embeddings, in the same forms.
            **kwargs: Forwarded to the scoring function,
                :func:`~sentence_transformers.util.similarity.maxsim_pairwise` or
                :func:`~sentence_transformers.util.similarity.mean_maxsim_pairwise`. Particularly useful options include:

                - ``device``: Run the scoring on this device. The returned scores stay on the
                  documents' device either way.
                - ``chunk_elements``: Cap how many pairs are scored at once. The budget is an element
                  count over this function's own intermediates (each pair also carries a padded
                  query), so a value tuned on :meth:`similarity` does not carry over.
                - ``length_normalize``: Divide each score by the number of real query tokens
                  (True scores MeanMaxSim, False plain MaxSim).

        Returns:
            Tensor: A [num_embeddings]-shaped torch tensor with pairwise scores, on the documents'
            device.
        """
        self.similarity_fn_name  # noqa: B018 (trigger lazy init)
        return self._similarity_pairwise(embeddings1, embeddings2, **kwargs)

    def _get_model_config(self) -> dict[str, Any]:
        config = super()._get_model_config()
        config["similarity_fn_name"] = self._similarity_fn_name
        if self.truncate_dim is not None:
            config["truncate_dim"] = self.truncate_dim
        return config

    def _post_init(self) -> None:
        # Legacy checkpoint fixups can add or replace modules, so they run before the base fires
        # the module-ready hooks (e.g. MultiVectorMask's skiplist resolution).
        self._apply_legacy_fixups()
        super()._post_init()

    def _apply_legacy_fixups(self) -> None:
        """Patch up modules loaded from save formats that predate :class:`MultiVectorEncoder`
        (PyLate v3, Stanford-NLP ColBERT). Each step is a no-op for modern saves and for
        user-supplied ``modules=...``. Dense configs that predate module IO names are handled at
        load time instead (see :meth:`_get_module_init_defaults`).
        """
        # Backwards-compat only: register a legacy in-vocab marker (e.g. [unused0]) as a special token so
        # text-prepending reproduces the trained tokenization. ``_legacy.prefixes`` is set only for those.
        if self._legacy.prefixes:
            self._register_prefix_tokens(self._legacy.prefixes)

        # PyLate v3 listed only [Transformer, Dense] (masking/normalize were inline). Append the missing
        # modules. Other load paths build the full sequence themselves.
        if self._legacy.is_pylate_v3:
            # PyLate <=3 applied a punctuation skiplist by default. Preserve that for v3 saves whose
            # config doesn't pin an explicit ``skiplist_words``.
            skiplist = (
                self._legacy.skiplist_words if self._legacy.skiplist_words is not None else list(string.punctuation)
            )
            self.append(MultiVectorMask(skiplist_words=skiplist))
            self.append(Normalize(module_input_name="token_embeddings"))

    def _register_prefix_tokens(self, prompts: dict[str, str]) -> None:
        """Mark a prompt-prefix token as special so the tokenizer emits it as a single piece.

        Call only with the prefixes of an existing token-prepended checkpoint (the caller guards on
        ``self._legacy.prefixes``). Needed for checkpoints (Stanford ColBERTv2, answerai-colbert,
        mxbai-edge-colbert, ...) whose prefix is a known token like ``[unused0]`` or "[Q] " applied
        via token insertion at training time. Prepending it as text would shatter it
        (``[unused0]`` -> ``['[','unused','##0',']']``, and an added "[Q] " stored with
        ``normalized=True`` never matches input text on a lowercasing tokenizer) and diverge from
        training. Registering it as a non-normalized special token restores single-piece
        tokenization, making text-prepending byte-identical to token insertion.

        Two gates keep this a no-op when no fix is required:

        1. Skip prefixes the tokenizer doesn't know: neither the full prompt value (PyLate saves
           "[Q] " with its trailing space as one token) nor its first whitespace-delimited token
           has an id. Such prefixes (``[Q]`` on a plain BERT, or a text prompt like ``query:``) are
           left as ordinary text rather than growing the embedding table.
        2. Skip prefixes the tokenizer already emits as a single piece, no fix needed.
        """
        tokenizer = self.tokenizer
        if tokenizer is None:
            return
        added = set(getattr(tokenizer, "added_tokens_encoder", None) or {})
        vocab = tokenizer.get_vocab()
        to_register: list[AddedToken] = []
        for value in prompts.values():
            if not value or not value.split():
                continue
            for prefix in (value, value.split(None, 1)[0]):
                if prefix not in added and prefix not in vocab:
                    continue
                if tokenizer.tokenize(prefix) != [prefix]:
                    to_register.append(AddedToken(prefix, normalized=False, special=True))
                break
        if to_register:
            tokenizer.add_special_tokens({"additional_special_tokens": to_register})

    def _parse_model_config(self, model_config: dict[str, Any]) -> None:
        # PyLate <=3 saved [Q]/[D] as top-level query_prefix/document_prefix (inserted as tokens). We route
        # them through `prompts` as text instead, recording them on the stash for special-token registration.
        # A save can carry both, and PyLate inserts the prefix ahead of the prompt text. Composing onto the
        # saved prompts (not self.prompts) leaves the base merge free to keep a caller-supplied prompt.
        saved_prompts = dict(model_config.get("prompts") or {})
        for prefix_key, prompt_key in (("query_prefix", "query"), ("document_prefix", "document")):
            if prefix_key in model_config:
                prefix = model_config[prefix_key] or ""
                self._legacy.prefixes[prompt_key] = prefix
                saved_prompts[prompt_key] = prefix + (saved_prompts.get(prompt_key) or "").removeprefix(prefix)
        super()._parse_model_config({**model_config, "prompts": saved_prompts})
        if self.truncate_dim is None:
            self.truncate_dim = model_config.get("truncate_dim")
        # Inherit a supported saved similarity_fn_name unless the user overrode it (legacy cosine/dot fall through).
        saved_similarity = model_config.get("similarity_fn_name")
        if self._similarity_fn_name is None and saved_similarity in self.SUPPORTED_SIMILARITY_FN_NAMES:
            self.similarity_fn_name = saved_similarity
        # PyLate v3 (model_type == "ColBERT") saved a plain Transformer and only [Transformer, Dense]. Flag it
        # so _apply_legacy_fixups appends the missing MultiVectorMask + token-level Normalize.
        self._legacy.is_pylate_v3 = model_config.get("model_type") == "ColBERT"
        # Filter ``None`` values so missing/null PyLate knobs fall through to the Transformer's own
        # defaults. ``query_expansion`` is the exception: ``None`` is its "explicitly off" value and
        # must survive the filter, while a missing key still triggers the PyLate fallback below.
        pylate_knobs = {
            key: model_config[key]
            for key in _LegacyStash._PYLATE_TRANSFORMER_KEYS
            if key in model_config and (model_config[key] is not None or key == "query_expansion")
        }
        # PyLate / Stanford-NLP saves predate the ``query_expansion`` dict. Translate their flat
        # ``do_query_expansion`` + attend-to-expansion fields into the new shape, defaulting
        # expansion on with the pad-to-length strategy (PyLate's default) when the save shows other
        # PyLate markers but didn't pin expansion explicitly.
        pylate_marker_keys = _LegacyStash._PYLATE_TRANSFORMER_KEYS + (
            "do_query_expansion",
            "attend_to_expansion_tokens",
            "attend_to_mask_tokens",
            "query_prefix",
            "document_prefix",
            "skiplist_words",
        )
        has_pylate_marker = any(key in model_config for key in pylate_marker_keys)
        if "query_expansion" not in pylate_knobs and has_pylate_marker:
            if model_config.get("do_query_expansion") is False:
                pylate_knobs["query_expansion"] = None
            else:
                # PyLate saves the flag as ``attend_to_expansion_tokens``. ``attend_to_mask_tokens`` is
                # the Stanford artifact.metadata spelling, kept as a fallback for hand-written configs.
                attend = model_config.get("attend_to_expansion_tokens", model_config.get("attend_to_mask_tokens"))
                # PyLate stored the pad target as ``query_length``. Move it into the expansion config
                # where it now belongs. Fall back to the canonical ColBERT default of 32.
                length = pylate_knobs.pop("query_length", None) or model_config.get("query_length") or 32
                pylate_knobs["query_expansion"] = {"strategy": "fixed", "attend": bool(attend), "length": length}
        self._legacy.transformer_config.update(pylate_knobs)
        self._legacy.skiplist_words = model_config.get("skiplist_words")

    def _load_module_class_from_ref(self, class_ref: str, *args: Any, **kwargs: Any) -> nn.Module:
        # Rewrite PyLate refs to ST equivalents (avoid importing pylate), then defer to the base resolver.
        # The backbone Transformer is promoted to MV by the loaders, not remapped here.
        class_ref = _CLASS_REF_ALIASES.get(class_ref, class_ref)
        return super()._load_module_class_from_ref(class_ref, *args, **kwargs)

    def _get_module_init_defaults(self, class_ref: str) -> dict[str, Any]:
        """Inject load-time defaults for module configs, applied with setdefault priority (saved
        config values always win): legacy top-level multi-vector knobs into the backbone
        Transformer's ``__init__``, and token-level input for Dense configs that predate module IO
        names (PyLate / pre-v5.4 ST saves), where the dense-ST ``sentence_embedding`` default would
        otherwise leave a broken projection."""
        class_ref = _CLASS_REF_ALIASES.get(class_ref, class_ref)
        try:
            cls = import_from_string(class_ref)
        except ImportError:
            return {}
        if not isinstance(cls, type):
            return {}
        if issubclass(cls, Transformer):
            return dict(self._legacy.transformer_config)
        if issubclass(cls, Dense):
            # Only module_input_name: an unpinned module_output_name follows the input name.
            return {"module_input_name": "token_embeddings"}
        return {}

    def _load_default_modules(
        self,
        model_name_or_path: str,
        token: bool | str | None,
        cache_folder: str | None,
        revision: str | None = None,
        trust_remote_code: bool = False,
        local_files_only: bool = False,
        model_kwargs: dict[str, Any] | None = None,
        processor_kwargs: dict[str, Any] | None = None,
        config_kwargs: dict[str, Any] | None = None,
    ) -> tuple[list[nn.Module], dict[str, Any]]:
        """Build the default module sequence for a fresh MultiVectorEncoder.

        Three paths:
        1. Stanford-NLP ColBERT (``architectures == ["HF_ColBERT"]``): load the backbone, read
           ``artifact.metadata`` to recover special tokens / lengths, and append a token-level
           :class:`~sentence_transformers.base.modules.dense.Dense` loaded from the inline
           ``linear.weight`` stored at the repo root.
        2. transformers-native late-interaction retrievers (``architectures`` ends in
           ``"ForRetrieval"``, e.g. ColPali / ColQwen2 / ColModernVBert): the head already projects,
           L2-normalises and zeroes padded positions, so only the scoring mask is appended.
        3. Bare transformer: load the backbone and append a freshly-initialised projection layer
           operating on ``token_embeddings`` (output dim 128). To customise, pass ``modules=...``.
        """
        shared_kwargs = {
            "token": token,
            "trust_remote_code": trust_remote_code,
            "revision": revision,
            "local_files_only": local_files_only,
        }
        model_kwargs = {**shared_kwargs, **(model_kwargs or {})}
        processor_kwargs = {**shared_kwargs, **(processor_kwargs or {})}
        config_kwargs = {**shared_kwargs, **(config_kwargs or {})}

        config_json_path = load_file_path(
            model_name_or_path,
            "config.json",
            token=token,
            cache_folder=cache_folder,
            revision=revision,
            local_files_only=local_files_only,
        )
        architectures: list[str] = []
        if config_json_path is not None:
            with open(config_json_path, encoding="utf-8") as fIn:
                architectures = json.load(fIn).get("architectures") or []
        is_stanford_colbert = "HF_ColBERT" in architectures
        if is_stanford_colbert:
            self._maybe_load_stanford_metadata(
                model_name_or_path,
                cache_folder=cache_folder,
                revision=revision,
                local_files_only=local_files_only,
                token=token,
            )

        if any(architecture.endswith("ForRetrieval") for architecture in architectures):
            # transformers-native ColPali / ColQwen2 / ColModernVBert: `forward` already projects,
            # L2-normalises and zeroes padding, and the processor bakes in the query prefix, the
            # augmentation buffer and the visual prompt, so no Dense, Normalize, or chat template is
            # needed. Text is always rendered as a query (preprocess warns if passed as documents).
            embeddings = {"method": "forward", "method_output_name": "embeddings"}
            transformer_model = Transformer(
                model_name_or_path,
                cache_dir=cache_folder,
                model_kwargs=model_kwargs,
                processor_kwargs=processor_kwargs,
                config_kwargs=config_kwargs,
                backend=self.backend,
                transformer_task="retrieval",
                modality_config={"text": dict(embeddings), "image": dict(embeddings)},
                module_output_name="token_embeddings",
            )
            logger.info(
                f"Using a MultiVectorMask as the only additional module because {architectures[0]} "
                "already handles projection and normalization."
            )
            if not local_files_only:
                self.model_card_data.set_base_model(model_name_or_path, revision=revision)
            return [transformer_model, MultiVectorMask(skiplist_words=self._legacy.skiplist_words)], {}

        transformer_model = Transformer(
            model_name_or_path,
            cache_dir=cache_folder,
            model_kwargs=model_kwargs,
            processor_kwargs=processor_kwargs,
            config_kwargs=config_kwargs,
            backend=self.backend,
            # _legacy.transformer_config carries already-translated Transformer kwargs, e.g.
            # Stanford artifact.metadata (document_length, query_expansion).
            **self._legacy.transformer_config,
        )
        modules: list[nn.Module] = [transformer_model]

        if is_stanford_colbert:
            modules.append(
                self._build_stanford_projection(
                    model_name_or_path,
                    cache_folder=cache_folder,
                    revision=revision,
                    local_files_only=local_files_only,
                    token=token,
                )
            )
            logger.info("Loaded the inline projection weights from the Stanford-NLP ColBERT checkpoint.")
        else:
            hidden_size = transformer_model.get_embedding_dimension()
            modules.append(
                Dense(
                    in_features=hidden_size,
                    out_features=128,
                    bias=False,
                    activation_function=nn.Identity(),
                    module_input_name="token_embeddings",
                )
            )
            logger.warning(
                f"Using a randomly initialized projection ({hidden_size}, 128) for {model_name_or_path}. "
                "Training is required before inference."
            )
        # Stanford-NLP loads pre-seed ``_legacy.skiplist_words`` via ``mask_punctuation``. Bare HF stays ``None`` (empty).
        modules.append(MultiVectorMask(skiplist_words=self._legacy.skiplist_words))
        modules.append(Normalize(module_input_name="token_embeddings"))

        if not local_files_only:
            self.model_card_data.set_base_model(model_name_or_path, revision=revision)
        return modules, {}

    @staticmethod
    def _build_stanford_projection(
        model_name_or_path: str,
        cache_folder: str | None,
        revision: str | None,
        local_files_only: bool,
        token: bool | str | None,
    ) -> Dense:
        """Build a token-level :class:`~sentence_transformers.base.modules.dense.Dense` from a
        Stanford-NLP ColBERT checkpoint.

        Stanford-NLP checkpoints (``colbert-ir/colbertv2.0`` and friends) store the projection weight
        at the repo root under the key ``linear.weight`` (alongside the encoder weights), rather than
        in a ``2_Dense/`` subfolder. We read that weight, infer the in/out dimensions, and return a
        freshly-initialised Dense module with the weight loaded.
        """
        weights = Dense.load_torch_weights(
            model_name_or_path,
            token=token,
            cache_folder=cache_folder,
            revision=revision,
            local_files_only=local_files_only,
        )
        linear_weight = weights["linear.weight"]
        out_features, in_features = linear_weight.shape
        return Dense(
            in_features=in_features,
            out_features=out_features,
            bias=False,
            activation_function=nn.Identity(),
            init_weight=linear_weight,
            module_input_name="token_embeddings",
        )

    def _maybe_load_stanford_metadata(
        self,
        model_name_or_path: str,
        cache_folder: str | None,
        revision: str | None,
        local_files_only: bool,
        token: bool | str | None,
    ) -> None:
        """Read Stanford-NLP ColBERT settings from ``artifact.metadata`` and stash them on ``self._legacy``
        for the Transformer constructor + prefix-token registration to consume. Falls back to the
        standard ``[unused0]`` / ``[unused1]`` markers when the file is absent.
        """
        metadata_path = Dense.load_file_path(
            model_name_or_path,
            filename="artifact.metadata",
            token=token,
            cache_folder=cache_folder,
            revision=revision,
            local_files_only=local_files_only,
        )
        if metadata_path is None:
            logger.warning(
                f"Using default ColBERT settings for {model_name_or_path} because artifact.metadata is missing."
            )
            metadata = {}
        else:
            with open(metadata_path, encoding="utf8") as f:
                metadata = json.load(f)
            logger.info("Loaded the Stanford-NLP ColBERT configuration from artifact.metadata.")

        # Stanford-NLP ColBERT inserts these markers as token ids. Record them for special-token registration.
        self._legacy.prefixes = {
            "query": (metadata.get("query_token_id") or "[unused0]") + " ",
            "document": (metadata.get("doc_token_id") or "[unused1]") + " ",
        }
        # ``artifact.metadata`` has no prompt field, so unlike the PyLate branch in ``_parse_model_config``
        # there is no saved prompt to compose the marker onto. A caller-supplied prompt still wins.
        for role, marker in self._legacy.prefixes.items():
            if self.prompts.get(role) is None:
                self.prompts[role] = marker
        if metadata.get("doc_maxlen") is not None:
            self._legacy.transformer_config.setdefault("document_length", metadata["doc_maxlen"])
        # Stanford-NLP ColBERT always [MASK]-expands queries (core scoring trick, not in ``artifact.metadata``).
        # ``query_maxlen`` is the pad target and now lives in the expansion config. 32 is the canonical default.
        attend = bool(metadata.get("attend_to_mask_tokens"))
        length = metadata.get("query_maxlen") or 32
        self._legacy.transformer_config.setdefault(
            "query_expansion", {"strategy": "fixed", "attend": attend, "length": length}
        )
        # StanfordNLP's defaults mask_punctuation to True in its ColBERTConfig
        self._legacy.skiplist_words = list(string.punctuation) if metadata.get("mask_punctuation", True) else []

    def _load_converted_modules(
        self,
        model_name_or_path: str,
        token: bool | str | None,
        cache_folder: str | None,
        revision: str | None = None,
        trust_remote_code: bool = False,
        local_files_only: bool = False,
        model_kwargs: dict[str, Any] | None = None,
        processor_kwargs: dict[str, Any] | None = None,
        config_kwargs: dict[str, Any] | None = None,
        model_type: str | None = None,
    ) -> tuple[list[nn.Module] | OrderedDict[str, nn.Module], dict[str, Any]]:
        """Convert a SentenceTransformer (and similar) checkpoint into a MultiVectorEncoder.

        If a final :class:`~sentence_transformers.base.modules.dense.Dense` head is present, it is
        redirected to operate on ``token_embeddings`` (preserving the learned projection weights).
        Otherwise a fresh randomly-initialised token-level projection is appended.
        """
        if model_type != "SentenceTransformer":
            return super()._load_converted_modules(
                model_name_or_path,
                token=token,
                cache_folder=cache_folder,
                revision=revision,
                trust_remote_code=trust_remote_code,
                local_files_only=local_files_only,
                model_kwargs=model_kwargs,
                processor_kwargs=processor_kwargs,
                config_kwargs=config_kwargs,
                model_type=model_type,
            )

        modules, module_kwargs = self._load_config_modules(
            model_name_or_path,
            token=token,
            cache_folder=cache_folder,
            revision=revision,
            trust_remote_code=trust_remote_code,
            local_files_only=local_files_only,
            model_kwargs=model_kwargs,
            processor_kwargs=processor_kwargs,
            config_kwargs=config_kwargs,
        )
        modules_list = list(modules.values())

        # Drop pooling / sentence-level Normalize (we want token-level). A token-level Normalize is re-appended below.
        from sentence_transformers.sentence_transformer.modules import Pooling

        filtered: list[nn.Module] = []
        for module in modules_list:
            if isinstance(module, Pooling):
                continue
            if isinstance(module, Normalize) and module.module_input_name == "sentence_embedding":
                continue
            filtered.append(module)

        # The pooling was just dropped, so nothing produces sentence embeddings anymore: redirect a
        # sentence-level Dense head to token level, preserving the learned projection weights.
        for module in filtered:
            if isinstance(module, Dense) and module.module_input_name == "sentence_embedding":
                logger.info("Using the existing Dense projection for token embeddings.")
                module.module_input_name = "token_embeddings"
                module.module_output_name = "token_embeddings"

        transformer = next((m for m in filtered if isinstance(m, Transformer)), None)
        if transformer is None:
            raise ValueError(
                "Cannot convert this SentenceTransformer checkpoint into a MultiVectorEncoder: "
                "no Transformer module was found among the loaded modules."
            )

        if not any(isinstance(m, Dense) for m in filtered):
            hidden_size = transformer.get_embedding_dimension()
            filtered.append(
                Dense(
                    in_features=hidden_size,
                    out_features=128,
                    bias=False,
                    activation_function=nn.Identity(),
                    module_input_name="token_embeddings",
                )
            )
            logger.warning(
                f"Using a randomly initialized projection ({hidden_size}, 128) for {model_name_or_path}. "
                "Training is required before inference."
            )
        # `prefixes` marks a PyLate save, which falls back to PyLate's punctuation default when no
        # explicit `skiplist_words` was stashed. Bare ST checkpoints stay empty.
        skiplist_words = self._legacy.skiplist_words
        if skiplist_words is None and self._legacy.prefixes:
            skiplist_words = list(string.punctuation)
        filtered.append(MultiVectorMask(skiplist_words=skiplist_words))
        filtered.append(Normalize(module_input_name="token_embeddings"))

        # Source is single-vector: its inherited "cosine"/"dot" can't score ragged per-token embeddings, so
        # this now-multi-vector model uses MaxSim, unless the user picked a supported name themselves.
        if self._similarity_fn_name is None:
            self.similarity_fn_name = SimilarityFunction.MAXSIM

        # The original README is for a different architecture. Clear it so we don't accidentally serve it.
        self._model_card_text = None
        return filtered, module_kwargs

    def _get_model_type(
        self,
        model_name_or_path: str,
        token: bool | str | None,
        cache_folder: str | None,
        revision: str | None = None,
        local_files_only: bool = False,
    ) -> str:
        """Detect the model type. Adds Stanford-NLP and PyLate-v3 detection on top of the base behaviour.

        - If ``config.json`` has ``architectures == ["HF_ColBERT"]`` (Stanford ColBERT), return
          ``"MultiVectorEncoder"`` so we route through ``_load_default_modules`` to read the inline weights.
        - If ``config_sentence_transformers.json`` has ``model_type == "ColBERT"`` (PyLate v3), normalise it
          to ``"MultiVectorEncoder"`` so the standard config-modules loader runs.
        """
        # Check the config_sentence_transformers.json first.
        config_st_json_path = load_file_path(
            model_name_or_path,
            "config_sentence_transformers.json",
            token=token,
            cache_folder=cache_folder,
            revision=revision,
            local_files_only=local_files_only,
        )
        if config_st_json_path is not None:
            with open(config_st_json_path, encoding="utf8") as fIn:
                cfg = json.load(fIn)
            model_type = cfg.get("model_type")
            if model_type == "ColBERT":
                return "MultiVectorEncoder"
            if model_type is not None:
                return model_type

        # Check the HF config.json for the HF_ColBERT architecture marker.
        config_json_path = load_file_path(
            model_name_or_path,
            "config.json",
            token=token,
            cache_folder=cache_folder,
            revision=revision,
            local_files_only=local_files_only,
        )
        if config_json_path is not None:
            with open(config_json_path, encoding="utf-8") as fIn:
                if "HF_ColBERT" in (json.load(fIn).get("architectures") or []):
                    return "MultiVectorEncoder"

        # Fall back to the base behaviour.
        return super()._get_model_type(
            model_name_or_path,
            token=token,
            cache_folder=cache_folder,
            revision=revision,
            local_files_only=local_files_only,
        )

    @property
    def truncate_dim(self) -> int | None:
        return self._truncate_dim

    @truncate_dim.setter
    def truncate_dim(self, value: int | None) -> None:
        self._truncate_dim = _validate_truncate_dim(value)

    def _get_transformer(self) -> Transformer | None:
        return next((module for module in self._modules.values() if isinstance(module, Transformer)), None)

    @property
    def query_length(self) -> int | None:
        """Per-task text max length for queries, proxied to the backbone :class:`Transformer`."""
        transformer = self._get_transformer()
        return getattr(transformer, "query_length", None)

    @query_length.setter
    def query_length(self, value: int | None) -> None:
        transformer = self._get_transformer()
        if transformer is None:
            raise AttributeError(f"Cannot set 'query_length' on {type(self).__name__}: no Transformer module found.")
        expansion = transformer.query_expansion
        if expansion is not None and value is not None and value < expansion["length"]:
            raise ValueError(
                f"query_length={value} is smaller than query_expansion['length']={expansion['length']}. "
                "The expansion length is the query width floor, so a smaller query_length cap is "
                "contradictory. Drop query_length, raise it to at least the expansion length, or lower "
                "the expansion length."
            )
        transformer.query_length = value

    @property
    def document_length(self) -> int | None:
        """Per-task text max length for documents, proxied to the backbone :class:`Transformer`."""
        transformer = self._get_transformer()
        return getattr(transformer, "document_length", None)

    @document_length.setter
    def document_length(self, value: int | None) -> None:
        transformer = self._get_transformer()
        if transformer is None:
            raise AttributeError(
                f"Cannot set 'document_length' on {type(self).__name__}: no Transformer module found."
            )
        transformer.document_length = value

    def get_embedding_dimension(self) -> int | None:
        """The dimensionality of each token vector returned by :meth:`encode`."""
        embedding_dim = self._get_untruncated_embedding_dimension()
        if self.truncate_dim is not None:
            return self.truncate_dim if embedding_dim is None else min(embedding_dim, self.truncate_dim)
        return embedding_dim

    def _get_untruncated_embedding_dimension(self) -> int | None:
        for module in reversed(self._modules.values()):
            method = getattr(module, "get_embedding_dimension", None)
            if callable(method):
                return method()
        return None

    def _push_to_hub_usage_tip(self, repo_id: str) -> str:
        class_name = self.__class__.__name__
        backend = self.get_backend()
        return f"""\
## Testing this pull request
You can test this pull request before merging by loading the model from this PR with the `revision` argument:
```python
from sentence_transformers import {class_name}

# NOTE: Update this to the number of your pull request
pr_number = 2
model = {class_name}(
    "{repo_id}",
    revision=f"refs/pr/{{pr_number}}",
    backend="{backend}",
)

# Verify that everything works as expected
queries = ["What is the capital of France?"]
documents = [
    "Paris is the capital of France.",
    "Berlin is the capital of Germany.",
]
query_embeddings = model.encode_query(queries)
document_embeddings = model.encode_document(documents)

scores = model.similarity(query_embeddings, document_embeddings)
print(scores)
```

---
*This PR was auto-generated with \
[`push_to_hub`](https://sbert.net/docs/package_reference/multi_vector_encoder/model.html#sentence_transformers.multi_vector_encoder.model.MultiVectorEncoder.push_to_hub).*
"""
