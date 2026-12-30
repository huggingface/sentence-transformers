from __future__ import annotations

import importlib
import inspect
import json
import math
import os
import pickle
import queue
import shutil
import sys
import tempfile
import traceback
from abc import ABC, abstractmethod
from collections import OrderedDict, UserDict
from collections.abc import Callable, Iterator, Mapping, Sequence
from copy import deepcopy
from functools import cached_property
from itertools import chain, islice
from multiprocessing import Queue
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Any, Literal
from weakref import WeakSet

try:
    from typing import Self
except ImportError:
    from typing_extensions import Self

import numpy as np
import torch
import torch.multiprocessing as mp
import transformers
from huggingface_hub import CardData, HfApi
from packaging import version
from torch import Tensor, nn
from tqdm.autonotebook import tqdm, trange
from transformers import PreTrainedModel, is_datasets_available
from transformers.dynamic_module_utils import get_relative_import_files
from transformers.utils import logging as transformers_logging

from sentence_transformers import __version__
from sentence_transformers.base.evaluation import BaseEvaluator
from sentence_transformers.base.modality import (
    infer_batch_modality,
    infer_uniform_modality,
    is_message_dict,
    raise_unsupported_modality_error,
)
from sentence_transformers.base.modality_types import Modality, PairInput, SingleInput
from sentence_transformers.base.model_card import BaseModelCardData, generate_model_card
from sentence_transformers.base.modules import Module, Router, Transformer
from sentence_transformers.base.peft_mixin import PeftAdapterMixin
from sentence_transformers.util import (
    _move_tensors_to_cpu,
    check_version_requirements,
    get_device_name,
    import_module_class,
    load_dir_path,
    load_file_path,
    save_to_hub_args_decorator,
)
from sentence_transformers.util.file_io import _resolve_model_revision, _validate_relative_path
from sentence_transformers.util.misc import ORIGINAL_TRANSFORMER_MODELS

if TYPE_CHECKING:
    from accelerate.hooks import ModelHook
    from mergekit.merge_methods import BatchOptions
    from transformers import KernelConfig, PretrainedConfig

logger = transformers_logging.get_logger(__name__)

_BUSY_POOL_INPUTS: WeakSet[Queue] = WeakSet()
_POOL_INPUTS_LOCK = Lock()


class BaseModel(nn.Sequential, PeftAdapterMixin, ABC):
    """
    Base class for SentenceTransformer, SparseEncoder, and CrossEncoder models.

    This class provides common functionality for:

    - Model loading (from Hub, local paths, or creating new models)
    - Model saving (to disk and Hub)
    - Device management
    - Module architecture (sequential composition)
    - Configuration management
    - Tokenizer/processor access

    All models inherit from nn.Sequential and are composed of a sequence of modules
    that are called sequentially in the forward pass.
    """

    # The dataclass used to generate the model card when saving the model.
    model_card_data_class = BaseModelCardData
    # The default Hugging Face organization to prepend to short model names.
    default_huggingface_organization: str | None = None
    # Default prompts to initialize for new model instances. Use None as the value for prompts
    # that should be filled by the saved model config. Empty string "" means intentionally blank.
    _default_prompts: dict[str, str | None] = {}
    # The placeholder model ID in model card templates that gets replaced with the actual model ID.
    _model_card_model_id_placeholder: str = "sentence_transformers_model_id"
    # The archetype identifier written to `config_sentence_transformers.json` and used to
    # discriminate which loader path runs (see `_load_modules`). Subclasses inherit the
    # archetype value by default. Override on a subclass to opt out of that identity.
    model_type: str
    # Set per instance by `_load_with_module_classes` before `__init__` runs the loading, never mutated.
    _module_classes: Mapping[str, type[nn.Module]] = {}
    _distributed_inference: Callable | None = None
    # The `device_map` this model was loaded with, if any. Set per instance by `__init__`.
    _device_map: str | dict[str, Any] | None = None

    def __init__(
        self,
        model_name_or_path: str | None = None,
        *,
        modules: list[nn.Module] | OrderedDict[str, nn.Module] | None = None,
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
        model_card_data: CardData | None = None,
        backend: Literal["torch", "onnx", "openvino"] = "torch",
    ) -> None:
        """
        Initialize a BaseModel instance.

        Args:
            model_name_or_path (str, optional): If a filepath on disk, loads the model from that path. Otherwise,
                tries to download a pre-trained model. If that fails, tries to construct a model from the Hugging
                Face Hub with that name. Defaults to None.
            modules (list[nn.Module], optional): A list of torch modules that are called sequentially. Can be used
                to create custom models from scratch. Defaults to None.
            device (str, optional): Device (like ``"cuda"``, ``"cpu"``, ``"mps"``, ``"npu"``, ``"neuron"``) that should be used
                for computation. If None, checks if a GPU can be used. If a ``device_map`` is provided via
                ``model_kwargs``, that controls device placement and this argument is ignored. Defaults to None.
            prompts (dict[str, str], optional): A dictionary with prompts for the model. The key is the prompt
                name, the value is the prompt text. The prompt text will be prepended before any text during inference.
                For example: ``{"query": "query: ", "passage": "passage: "}``. If a model has saved prompts, you
                can override them by passing your own, or pass ``{"query": "", "document": ""}`` to disable them.
                Defaults to None.
            default_prompt_name (str, optional): The name of the prompt that should be used by default. If not
                set, no prompt will be applied. Defaults to None.
            cache_folder (str, optional): Path to store models. Can also be set by the
                ``SENTENCE_TRANSFORMERS_HOME`` environment variable. Defaults to None.
            trust_remote_code (bool, optional): Whether to allow for custom models defined on the Hub in their
                own modeling files. Only set to ``True`` for repositories you trust and in which you have read the
                code, as it will execute code present on the Hub on your local machine. Defaults to False.
            revision (str, optional): The specific model version to use. It can be a branch name, a tag name, or
                a commit id, for a stored model on Hugging Face. Defaults to None.
            local_files_only (bool, optional): Whether to only look at local files (i.e., do not try to download
                the model). Defaults to False.
            token (bool or str, optional): Hugging Face authentication token for higher Hub rate limits and access to
                private or gated models your account can read. Defaults to None, which uses ``HF_TOKEN`` or
                credentials saved with ``hf auth login``, if available.
            use_kernels (bool, optional): Enable the default kernels supported by the model and device.
                Requires the torch backend and compatible kernel dependencies. Defaults to False.
            kernel_config (KernelConfig, optional): Override kernel mappings. Providing a configuration
                also enables kernels. These settings are runtime-only. Defaults to None.
            model_kwargs (dict[str, Any], optional): Keyword arguments passed to the underlying Hugging Face
                Transformers model via ``AutoModel.from_pretrained``. Particularly useful options include:

                - ``torch_dtype``: Override the default ``torch.dtype`` and load the model under a specific
                  dtype. Can be ``torch.float16``, ``torch.bfloat16``, ``torch.float32``, or ``"auto"`` to
                  use the dtype from the model's ``config.json``.
                - ``attn_implementation``: The attention implementation to use. For example ``"eager"``,
                  ``"sdpa"``, or ``"flash_attention_2"``. If you ``pip install kernels``, then
                  ``"flash_attention_2"`` should work without having to install ``flash_attn``. It is
                  frequently the fastest option. Defaults to ``"sdpa"`` when available (torch>=2.1.1).
                - ``device_map``: Controls how the model is placed across devices, e.g. ``"auto"`` for
                  model parallelism, or a single device like ``"cuda:1"`` to load the backbone directly
                  onto one GPU (useful when serving multiple models in one process). When set, it takes
                  precedence over the ``device`` argument.
                - ``provider``: For ``backend="onnx"``, the ONNX execution provider
                  (e.g. ``"CUDAExecutionProvider"``).
                - ``file_name``: For ``backend="onnx"`` or ``"openvino"``, the filename to load
                  (e.g. for optimized or quantized models).
                - ``export``: For ``backend="onnx"`` or ``"openvino"``, whether to export the model to the
                  backend format. Also set automatically if the exported file doesn't exist.

                See the `PreTrainedModel.from_pretrained
                <https://huggingface.co/docs/transformers/en/main_classes/model#transformers.PreTrainedModel.from_pretrained>`_
                documentation for more details. Defaults to None.
            processor_kwargs (dict[str, Any], optional): Keyword arguments passed to the Hugging Face Transformers
                processor/tokenizer via ``AutoProcessor.from_pretrained``. See the
                `AutoTokenizer.from_pretrained
                <https://huggingface.co/docs/transformers/en/model_doc/auto#transformers.AutoTokenizer.from_pretrained>`_
                documentation for more details. Defaults to None.
            config_kwargs (dict[str, Any], optional): Keyword arguments passed to the Hugging Face Transformers
                config via ``AutoConfig.from_pretrained``. See the `AutoConfig.from_pretrained
                <https://huggingface.co/docs/transformers/en/model_doc/auto#transformers.AutoConfig.from_pretrained>`_
                documentation for more details. Defaults to None.
            model_card_data (CardData, optional): A model card data object that contains information about the
                model. Used to generate a model card when saving the model. If not set, a default model card data
                object is created. Defaults to None.
            backend (str, optional): The backend to use for inference. Can be ``"torch"`` (default), ``"onnx"``,
                or ``"openvino"``. Defaults to ``"torch"``.
        """
        default_prompts = dict(self._default_prompts)
        if prompts:
            default_prompts.update(prompts)
        self.prompts = default_prompts
        self.default_prompt_name = default_prompt_name
        self.trust_remote_code = trust_remote_code
        self.model_card_data = model_card_data or self.model_card_data_class(local_files_only=local_files_only)
        self.module_kwargs = None
        self._model_card_vars = {}
        self._model_card_text = None
        self.backend = backend
        self.use_kernels = use_kernels or kernel_config is not None
        self.kernel_config = deepcopy(kernel_config)

        if cache_folder is None:
            cache_folder = os.getenv("SENTENCE_TRANSFORMERS_HOME")

        # A `device_map` in `model_kwargs` makes accelerate control placement (not `device`), so we detect it
        # here to skip the `self.to(device)` below that would otherwise pull a `device_map="cuda:1"` model to cuda:0.
        device_map = None
        if backend == "torch" and model_name_or_path and model_kwargs:
            device_map = model_kwargs.get("device_map")
        if device is None and device_map is None:
            device = self.get_device_name()
            logger.info(f"No device provided, using {device}")
        elif device is not None and device_map is not None:
            logger.warning(f"Ignoring `device={device}` because `model_kwargs['device_map']` takes priority.")

        if self.use_kernels:
            if backend != "torch":
                raise ValueError("use_kernels and kernel_config require the torch backend")
            if kernel_config is not None:
                from transformers import KernelConfig

                if not isinstance(kernel_config, KernelConfig):
                    raise TypeError("kernel_config must be a transformers.KernelConfig")

            model_kwargs = dict(model_kwargs or {})
            model_kwargs.setdefault("use_kernels", True)
            if self.kernel_config is not None and model_kwargs["use_kernels"]:
                model_kwargs.setdefault("kernel_config", self.kernel_config)

        pending_kernel_config = (model_kwargs or {}).get("kernel_config")
        backbone_use_kernels = (model_kwargs or {}).get("use_kernels", False) or pending_kernel_config is not None
        if model_name_or_path and pending_kernel_config is not None:
            model_kwargs = dict(model_kwargs)
            if device_map is None:
                # Defer custom kernel selection so Transformers uses the backbone's final device.
                model_kwargs.update(use_kernels=False, kernel_config=None)
            else:
                model_kwargs["kernel_config"] = deepcopy(pending_kernel_config)
                pending_kernel_config = None

        if device == "hpu" and importlib.util.find_spec("optimum") is not None:
            from optimum.habana.transformers.modeling_utils import adapt_transformers_to_gaudi

            adapt_transformers_to_gaudi()

        # Load model
        if model_name_or_path and not os.path.isdir(model_name_or_path):
            if os.path.isfile(model_name_or_path):
                raise NotADirectoryError(
                    f"Path {model_name_or_path} is a file, not a directory. `model_name_or_path` must be a "
                    f"local directory containing a model, or a Hugging Face Hub model ID."
                )

            # Not a local path, load from hub
            if (os.sep == "\\" and "\\" in model_name_or_path) or model_name_or_path.count("/") > 1:
                raise FileNotFoundError(f"Path {model_name_or_path} not found")

            if (
                self.default_huggingface_organization is not None
                and "/" not in model_name_or_path
                and model_name_or_path.lower() not in ORIGINAL_TRANSFORMER_MODELS
            ):
                model_name_or_path = f"{self.default_huggingface_organization}/{model_name_or_path}"

            revision = _resolve_model_revision(
                model_name_or_path,
                revision,
                token=token,
                cache_folder=cache_folder,
                local_files_only=local_files_only,
            )

        if model_name_or_path and modules is not None:
            logger.warning(
                "Both `model_name_or_path` and `modules` were provided. The modules are loaded from "
                "`model_name_or_path`, so the `modules` argument is ignored."
            )
        if model_name_or_path:
            modules, self.module_kwargs = self._load_modules(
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

        if modules is not None and not isinstance(modules, OrderedDict):
            modules = OrderedDict([(str(idx), module) for idx, module in enumerate(modules)])

        if modules is not None and len(modules) == 0:
            raise ValueError(
                f"An empty modules list was passed to {type(self).__name__}. "
                "Please provide at least one module, e.g. a Transformer module."
            )

        super().__init__(modules)

        self._device_map = device_map
        self._modules_placed = False
        if self._placement_is_delegated:
            self._place_modules()
        else:
            sequences = [nn.Sequential(*self.children())]
            for module in self.modules():
                if isinstance(module, Router):
                    sequences.extend(module.sub_modules.values())
            for sequence in sequences:
                if len(sequence) > 1 and (first_param := next(sequence[0].parameters(), None)) is not None:
                    sequence[1:].to(first_param.dtype)
            self.to(device)
        self.is_hpu_graph_enabled = False

        requested_dtype = (model_kwargs or {}).get("dtype") or (model_kwargs or {}).get("torch_dtype")
        config_dtype = (config_kwargs or {}).get("dtype") or (config_kwargs or {}).get("torch_dtype")
        if (
            model_name_or_path
            and backend == "torch"
            and requested_dtype in (None, "auto")
            and config_dtype in (None, "auto")
            and self.transformers_model is not None
            and self.dtype in (torch.float16, torch.bfloat16)
            and self.device.type == "cpu"
            and all(parameter.device.type == "cpu" for parameter in self.parameters())
        ):
            logger.warning_once(
                f"This model was loaded in {self.dtype} on CPU. Depending on your CPU, inference may be significantly "
                "slower than with torch.float32. Consider comparing inference speeds by loading with "
                '`model_kwargs={"dtype": torch.float32}`.'
            )

        # Validate prompts after model loading (which may have merged config prompts)
        self._validate_prompts()

        # Pass the model to the model card data for later use
        self.model_card_data.register_model(self)

        self._post_init()

        if backbone_use_kernels:
            for module in self.modules():
                if isinstance(module, PreTrainedModel):
                    module.set_use_kernels(True, deepcopy(pending_kernel_config))

    @classmethod
    def _load_with_module_classes(
        cls, model_name_or_path: str, module_classes: Mapping[str, type[nn.Module]], **kwargs: Any
    ) -> Self:
        """
        Load a saved model, resolving the ``modules.json`` types listed in ``module_classes`` to those
        classes rather than importing them. Types left out resolve as usual, ``trust_remote_code`` gate
        included.

        Private on purpose: for models the normal path cannot reload (one that is already in memory, or a
        repository whose stale custom code would break a ``trust_remote_code=True`` reload now that
        ``transformers`` integrates the architecture natively), not as a way around the flag.

        Args:
            model_name_or_path: Hub repo id or local directory to load the model from.
            module_classes: Maps a ``modules.json`` ``type`` to an already imported class.
            **kwargs: Passed on to the model's ``__init__``.

        Returns:
            The loaded model.
        """
        model = cls.__new__(cls)
        # Must precede __init__, which is what reads modules.json and resolves the class refs.
        model._module_classes = module_classes
        model.__init__(model_name_or_path, **kwargs)
        return model

    def _post_init(self) -> None:
        """Final construction step, called at the end of ``__init__``: fires every module's
        :meth:`~sentence_transformers.base.modules.Module.on_model_ready` hook. Families override
        it to run extra construction work first (e.g. legacy checkpoint fixups that add or replace
        modules) and then call ``super()._post_init()``."""
        for module in self._modules.values():
            if isinstance(module, Module):
                module.on_model_ready(self)

    def _validate_prompts(self) -> None:
        """Validate prompt configuration and log prompt information."""
        # Replace any remaining None prompts (not filled by saved config) with empty strings
        for key, value in self.prompts.items():
            if value is None:
                self.prompts[key] = ""
        if self.default_prompt_name is not None and self.default_prompt_name not in self.prompts:
            raise ValueError(
                f"Default prompt name '{self.default_prompt_name}' not found in the configured prompts "
                f"dictionary with keys {list(self.prompts.keys())!r}."
            )

        if non_empty_keys := [k for k, v in self.prompts.items() if v != ""]:
            n = len(non_empty_keys)
            logger.info(f"Loaded {n} prompt{'s' if n > 1 else ''} with these keys: {non_empty_keys}")
        if self.default_prompt_name:
            logger.warning_once(
                f"Default prompt name is set to '{self.default_prompt_name}'. "
                "This prompt applies unless overridden by `prompt`, `prompt_name`, or a method-specific prompt, "
                "including an empty prompt."
            )

    def _resolve_prompt(self, prompt: str | None, prompt_name: str | None) -> str | None:
        """Resolve a prompt from a prompt name or the default prompt name.

        Args:
            prompt: An explicit prompt string, or None.
            prompt_name: A key into ``self.prompts``, or None.

        Returns:
            The resolved prompt string, or None if no prompt applies.
        """
        if prompt is None:
            if prompt_name is not None:
                try:
                    prompt = self.prompts[prompt_name]
                except KeyError:
                    raise ValueError(
                        f"Prompt name '{prompt_name}' not found in the configured prompts dictionary with keys {list(self.prompts.keys())!r}."
                    )
            elif self.default_prompt_name is not None:
                prompt = self.prompts.get(self.default_prompt_name, None)
        elif prompt_name is not None:
            logger.warning(
                "Provide either a `prompt`, a `prompt_name`, or neither, but not both. "
                "Ignoring the `prompt_name` in favor of `prompt`."
            )
        return prompt

    def get_backend(self) -> Literal["torch", "onnx", "openvino"]:
        """Return the backend used for inference, which can be one of "torch", "onnx", or "openvino".

        Returns:
            str: The backend used for inference.
        """
        return self.backend

    @property
    def modalities(self) -> list[Modality]:
        """Return the list of modalities supported by this model, e.g. ``["text"]`` or ``["text", "image", "message"]``."""
        return getattr(self[0], "modalities", ["text"])

    def supports(self, modality: Modality) -> bool:
        """Check if the model supports the given modality.

        A modality is supported if:

        1. It is directly listed in :attr:`modalities` (including tuple modalities that
           are explicitly listed), or
        2. It is a tuple of modalities (e.g. ``("image", "text")``) where each part is
           individually supported and the model also supports ``"message"`` format, which
           is used to combine multiple modalities into a single input.

        Args:
            modality: A single modality string (e.g. ``"text"``, ``"image"``) or a tuple
                of modality strings (e.g. ``("image", "text")``).

        Returns:
            bool: Whether the model supports the given modality.

        Example::

            >>> from sentence_transformers import SentenceTransformer
            >>> model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
            >>> model.supports("text")
            True
            >>> model.supports("image")
            False
        """
        supported = self.modalities
        if modality in supported:
            return True
        if isinstance(modality, tuple) and "message" in supported:
            return all(part in supported for part in modality)
        return False

    def get_model_kwargs(self) -> list[str]:
        """
        Get the keyword arguments specific to this model for inference methods like `encode` or `predict`.

        Example:

            >>> from sentence_transformers import SentenceTransformer, SparseEncoder
            >>> SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2").get_model_kwargs()
            []
            >>> SentenceTransformer("jinaai/jina-embeddings-v4", trust_remote_code=True).get_model_kwargs()
            ['task', 'truncate_dim']
            >>> SparseEncoder("opensearch-project/opensearch-neural-sparse-encoding-doc-v3-distill").get_model_kwargs()
            ['task']

        Returns:
            list[str]: A list of keyword arguments for the forward pass.
        """
        modules = list(self.named_children())
        forward_kwargs = set()
        while modules:
            module_name, module = modules.pop()
            if isinstance(module, Router):
                for route_modules in module.sub_modules.values():
                    modules.extend(list(route_modules.named_children()))
            if self.module_kwargs and module_name in self.module_kwargs:
                forward_kwargs.update(self.module_kwargs[module_name])
            if hasattr(module, "forward_kwargs"):
                forward_kwargs.update(module.forward_kwargs)
        return list(forward_kwargs)

    def get_max_seq_length(self) -> int | None:
        """
        .. deprecated::
            Use the :attr:`max_seq_length` property instead.

        Returns the maximal sequence length that the first module of the model accepts.
        Longer inputs will be truncated.

        Returns:
            Optional[int]: The maximal sequence length that the model accepts, or None if it is not defined.
        """
        return self.max_seq_length

    def _first_module(self) -> torch.nn.Module:
        """Returns the first module of this sequential embedder"""
        return self._modules[next(iter(self._modules))]

    def _last_module(self) -> torch.nn.Module:
        """Returns the last module of this sequential embedder"""
        return self._modules[next(reversed(self._modules))]

    def _can_flatten_inputs(self) -> bool:
        """Check if the first module (Transformer or Router containing Transformers) supports flattened text-only inputs.

        For Router models, this returns True only if ALL routes support flattening, since we cannot
        know at this point which route will be used.
        """
        input_module = self[0]
        if isinstance(input_module, Transformer):
            return input_module.can_flatten_inputs
        if isinstance(input_module, Router):
            for route in input_module.sub_modules.values():
                # Each route is nn.Sequential. The first child is the Transformer
                first_in_route = next(iter(route.children()), None)
                if not isinstance(first_in_route, Transformer) or not first_in_route.can_flatten_inputs:
                    return False
            return bool(input_module.sub_modules)
        return False

    @staticmethod
    def _interleave_sorted_indices(sorted_idx: np.ndarray, batch_size: int) -> np.ndarray:
        """Balance unpadded batches by distributing inputs from longest to shortest, reversing direction each round."""
        num_batches, remainder = divmod(len(sorted_idx), batch_size)
        # Reserve middle lengths for the partial batch so full batches get both extremes.
        mid = num_batches * batch_size // 2
        tail = sorted_idx[mid : mid + remainder]
        # Each column is a batch. Reversing alternate rows pairs longer inputs with shorter ones.
        rows = np.concatenate((sorted_idx[:mid], sorted_idx[mid + remainder :])).reshape(batch_size, num_batches)
        rows[1::2] = rows[1::2, ::-1]
        return np.concatenate((rows.T, tail), axis=None)

    @staticmethod
    def _input_length(sample) -> int:
        """Estimate input size for sorting before preprocessing, using character count for text."""
        if isinstance(sample, str):
            return len(sample)

        if isinstance(sample, (tuple, list)) and sample:
            return sum(BaseModel._input_length(item) for item in sample)

        if isinstance(sample, dict):
            if "array" in sample:
                return BaseModel._input_length(sample["array"])
            if "content" in sample:
                content = sample["content"]
                if isinstance(content, str):
                    return len(content)
                if isinstance(content, list):
                    return sum(len(str(item.get("text", ""))) for item in content if isinstance(item, dict))
                return 1
            return sum(BaseModel._input_length(value) for value in sample.values())

        if isinstance(sample, np.ndarray):
            return sample.size
        if isinstance(sample, Tensor):
            return sample.numel()

        try:
            from PIL.Image import Image as PILImage

            if isinstance(sample, PILImage):
                return sample.size[0] * sample.size[1]
        except ImportError:
            pass

        return 1

    def _inference_batches(
        self,
        inputs: list,
        batch_size: int,
        show_progress_bar: bool,
        preprocess_kwargs: dict[str, Any],
        *,
        sort_by_tokens: bool = True,
        interleave: bool = True,
        desc: str = "Batches",
    ) -> Iterator[tuple[np.ndarray, dict[str, Any]]]:
        """Yield original input indices and preprocessed features for each inference batch.

        We first sort by estimated input size (character count for text), then optionally refine
        the order depending on how the model handles padding.

        - Without padding, interleave long and short inputs to balance token counts across
          batches and reduce peak memory.
        - With padding, re-sort by actual token count after preprocessing to minimize padding.

        Callers use the yielded indices to restore the original input order.
        """
        # 1. Sort by character count or estimated size.
        order = np.argsort([-self._input_length(sample) for sample in inputs])
        transformer = None
        if (interleave or sort_by_tokens) and 1 < batch_size < len(inputs):
            transformer = self._get_input_transformer(inputs, **preprocess_kwargs)
        should_flatten = transformer is not None and transformer._should_flatten_inputs(inputs, **preprocess_kwargs)

        # 2. Optionally interleave long and short inputs for unpadded inference.
        if interleave and should_flatten:
            order = self._interleave_sorted_indices(order, batch_size)

        # 3. Preprocess at the requested batch size.
        batches = self._preprocess_batches(inputs, order, batch_size, preprocess_kwargs)

        # 4. Optionally re-sort by token count to minimize padding.
        if (
            sort_by_tokens
            and transformer is not None
            and not should_flatten
            and transformer.tokenizer is not None
            and transformer._can_adjust_padding(preprocess_kwargs.get("processing_kwargs"))
        ):
            batches = self._resort_batches_by_token_count(batches, batch_size, transformer.tokenizer.padding_side)

        if show_progress_bar:
            batches = tqdm(batches, total=math.ceil(len(inputs) / batch_size), desc=desc)
        yield from batches

    def _get_input_transformer(
        self, inputs: list, task: str | None = None, modality: Modality | None = None, **kwargs
    ) -> Transformer | None:
        """Return the input Transformer for interleaving or token sorting, or None to keep the initial sort."""
        first = self[0]
        if isinstance(first, Router):
            # Mixed inputs can take different routes once split into batches.
            modality = modality or infer_uniform_modality(inputs, first.modalities)
            if modality is None:
                return None
            route = first._resolve_route(task=task, modality=modality)
            first = next(first.sub_modules[route].children(), None)
        # Query expansion needs the pad positions that flattening or trimming would remove.
        if not isinstance(first, Transformer) or (task == "query" and first.query_expansion is not None):
            return None
        return first

    def _preprocess_batches(
        self, inputs: list, order: np.ndarray, batch_size: int, kwargs: dict[str, Any]
    ) -> Iterator[tuple[np.ndarray, dict[str, Any]]]:
        """Preprocess at the requested batch size so we can reuse each batch as is if re-sorting fails."""
        for start in range(0, len(order), batch_size):
            indices = order[start : start + batch_size]
            yield indices, self.preprocess([inputs[i] for i in indices], **kwargs)

    def _resort_batches_by_token_count(
        self, batches: Iterator[tuple[np.ndarray, dict[str, Any]]], batch_size: int, padding_side: str
    ) -> Iterator[tuple[np.ndarray, dict[str, Any]]]:
        """Re-sort up to eight preprocessed batches at a time and trim each batch to its longest sequence."""
        pad_left = padding_side == "left"
        while True:
            # 1. Buffer a few batches to re-sort across batch boundaries while keeping memory use bounded.
            window = []
            counts = []
            # TODO: Revisit whether 8 is optimal for token-based re-sorting.
            for indices, features in islice(batches, 8):
                window.append((indices, features))
                lengths = self._token_lengths(features, len(indices), pad_left, window[0][1])
                if lengths is None:
                    # If we can't safely re-sort by token count, keep the original batch order from here on.
                    for ids, batch in window:
                        # Copy to avoid retaining GPU tensors added in place during inference.
                        yield ids, batch.copy()
                    yield from batches
                    return
                counts.append(lengths)

            if len(window) < 2:
                yield from window
                return

            # 2. Give all rows the same width so we can select rows from different batches together.
            merged = self._merge_token_batches(window, counts, batch_size, pad_left)
            if merged is None:
                # With no padding to remove, the batches are already optimal.
                for ids, batch in sorted(window, key=lambda pair: pair[1]["input_ids"].size(1), reverse=True):
                    # Copy to avoid retaining GPU tensors added in place during inference.
                    yield ids, batch.copy()
                continue

            # 3. Group rows by token count, keeping the original input indices aligned with the features.
            indices = np.concatenate([ids for ids, _ in window])
            lengths, order = torch.cat(counts).sort(descending=True, stable=True)
            # The first row of each batch determines its width.
            widths = lengths[::batch_size].tolist()
            for width, selected in zip(widths, order.split(batch_size), strict=True):
                columns = slice(-width, None) if pad_left else slice(None, width)
                batch = {
                    key: value[:, columns].index_select(0, selected) if isinstance(value, Tensor) else value
                    for key, value in merged.items()
                }
                yield indices[selected.numpy()], batch

    @staticmethod
    def _merge_token_batches(
        window: list[tuple[np.ndarray, dict[str, Any]]], counts: list[Tensor], batch_size: int, pad_left: bool
    ) -> dict[str, Any] | None:
        """Pad to a common width using the processor's own padding values."""
        # Find one padded position to read each feature's pad value, which need not be zero.
        for (_, batch), lengths in zip(window, counts):
            if lengths.min() < batch["input_ids"].size(1):
                row = int(lengths.argmin())
                break
        else:
            return None

        rows = sum(len(ids) for ids, _ in window)
        width = max(features["input_ids"].size(1) for _, features in window)
        merged = dict(batch)
        for key, value in batch.items():
            if not isinstance(value, Tensor):
                continue
            pad = value[row, 0 if pad_left else -1]
            merged[key] = pad.expand(rows, width, *pad.shape).clone()
            # Align tokens against the unpadded edge so any extra padding stays on the correct side.
            for target, (_, features) in zip(merged[key].split(batch_size), window):
                source = features[key]
                columns = slice(-source.size(1), None) if pad_left else slice(None, source.size(1))
                target[:, columns] = source
        return merged

    @staticmethod
    def _token_lengths(features: dict[str, Any], rows: int, pad_left: bool, first: dict[str, Any]) -> Tensor | None:
        """Return token counts, or None if reordering rows or trimming columns could change the inputs."""
        if features.get("modality") not in (None, "text", "message"):
            return None
        if "position_ids" in features:
            return None
        ids = features.get("input_ids")
        mask = features.get("attention_mask")
        if not isinstance(ids, Tensor) or ids.ndim != 2 or ids.size(0) != rows:
            return None
        if not isinstance(mask, Tensor) or mask.shape != ids.shape or features.keys() != first.keys():
            return None

        # We slice every tensor like input_ids. Scalar metadata is shared by all rows and must agree across batches.
        for key, value in features.items():
            other = first[key]
            if type(value) is not type(other):
                return None
            if isinstance(value, Tensor):
                if value.device.type != "cpu" or value.shape[:2] != ids.shape:
                    return None
                if value.dtype != other.dtype or value.shape[2:] != other.shape[2:]:
                    return None
            elif value is not None and (not isinstance(value, (str, int, float)) or value != other):
                return None

        # With dynamic padding, the longest sequence fills the batch width.
        lengths = mask.sum(dim=1, dtype=torch.long)
        width = ids.shape[1]
        if lengths.min() < 1 or lengths.max() != width:
            return None
        # Trimming by token count requires consecutive 1s with 0s only on the expected padding side.
        positions = torch.arange(width, device=mask.device)
        expected = positions >= width - lengths[:, None] if pad_left else positions < lengths[:, None]
        return lengths if torch.equal(mask, expected) else None

    def forward(self, input: dict[str, Tensor], **kwargs) -> dict[str, Tensor]:
        """Forward pass through all modules in the model."""
        for module_name, module in self.named_children():
            module_kwargs = {}
            if isinstance(module, Router):
                module_kwargs = kwargs
            else:
                module_kwarg_keys = []
                if self.module_kwargs is not None:
                    module_kwarg_keys = self.module_kwargs.get(module_name, [])
                module_kwargs = {
                    key: value
                    for key, value in kwargs.items()
                    if key in module_kwarg_keys or (hasattr(module, "forward_kwargs") and key in module.forward_kwargs)
                }
            input = module(input, **module_kwargs)
        # DDP skips UserDict wrappers such as BatchEncoding when looking for output tensors.
        return input.data if isinstance(input, UserDict) else input

    def compile(self, *args, **kwargs) -> None:
        """
        Compile the model's forward pass with :func:`torch.compile` to speed up inference.

        All arguments are forwarded to :func:`torch.compile`. Inference (e.g. ``encode()`` or ``predict()``) runs
        the forward pass by calling the model, so compiling the model speeds up these calls.

        .. tip::

            Pass ``dynamic=True`` for inputs with variable sequence lengths, so one compiled kernel handles any
            length. Explicit ``dynamic=False`` recompiles the model for every new sequence length, which adds
            significant overhead.
        """
        return super().compile(*args, **kwargs)

    def preprocess(
        self,
        inputs: Sequence[SingleInput | PairInput],
        prompt: str | None = None,
        **kwargs,
    ) -> dict[str, Tensor | Any]:
        """
        Preprocesses the inputs for the model.

        Args:
            inputs (Sequence[SingleInput | PairInput]): A list of inputs to be preprocessed. Each input can be a
                string, dict, tuple, PIL Image, numpy array, torch Tensor, or other supported modality.
                If a single input is provided, it must be wrapped in a list.
            prompt (str, optional): A prompt string to prepend to text inputs. Defaults to None.
                If the model supports the ``message`` modality, the prompt will be added as a system message to the
                input messages instead of being prepended to text.
            **kwargs: Forwarded to the input module's ``preprocess``. For :class:`~sentence_transformers.base.modules.Transformer`
                input modules this notably includes ``processing_kwargs``, which overrides the processor kwargs
                configured on the module for this call only (see
                :meth:`Transformer.preprocess <sentence_transformers.base.modules.Transformer.preprocess>`).

        Returns:
            dict[str, Tensor | Any]: A dictionary of tensors with the preprocessed inputs.
        """
        if not inputs:
            return {}

        # Validate that the inputs match a supported modality.
        # If "message" is supported, any modality is allowed since the input module
        # can convert it to message format (e.g. wrapping images in chat messages).
        modality = None
        try:
            modality = infer_batch_modality(inputs, supported_modalities=self.modalities)
        except (ValueError, TypeError):
            pass

        if modality is not None and not self.supports(modality):
            raise_unsupported_modality_error(inputs, modality, self.modalities, f"{type(self).__name__} model")

        # Backwards compatibility: fall back to preprocess/tokenize without prompt if the
        # input module doesn't accept it. Only the main path (preprocess with prompt) will
        # be supported in the future.
        try:
            preprocessed = self[0].preprocess(inputs, prompt=prompt, **kwargs)
        except TypeError:
            if prompt and modality == "text":
                inputs = [(prompt + inp[0],) + inp[1:] if isinstance(inp, tuple) else prompt + inp for inp in inputs]
            preprocessed = self[0].preprocess(inputs, **kwargs)
        except AttributeError:
            if prompt and modality == "text":
                inputs = [(prompt + inp[0],) + inp[1:] if isinstance(inp, tuple) else prompt + inp for inp in inputs]
            try:
                preprocessed = self[0].tokenize(inputs, **kwargs)
            except TypeError:
                preprocessed = self[0].tokenize(inputs)

        return preprocessed

    def tokenize(self, texts: list[str] | list[dict] | list[tuple[str, str]], **kwargs) -> dict[str, Tensor]:
        """
        .. deprecated::
            `tokenize` is deprecated. Use `preprocess` instead.
        """

        logger.warning_once("The `tokenize` method is deprecated, please use `preprocess` instead.")
        return self.preprocess(inputs=texts, **kwargs)

    def is_singular_input(self, inputs: Any) -> bool:
        """
        Check if the input represents a single example or a batch of examples.

        A list is the batch axis, with one exception: a conversation (a list of role/content
        message dicts) is a single example, matching how chat templates read a message list.
        A batch of single messages can be passed as one-turn conversations, e.g. ``[[msg]]``.

        Args:
            inputs: The input to check.
        Returns:
            bool: True if the input is a single example, False if it is a batch.
        """
        if isinstance(inputs, list) and inputs and all(is_message_dict(item) for item in inputs):
            return True
        list_types = (list, tuple)
        if is_datasets_available():
            try:
                from datasets import Column

                list_types += (Column,)
            except ImportError:
                pass
        if isinstance(inputs, list_types):
            return False
        # Numpy arrays of unicode strings or objects are batches
        if isinstance(inputs, np.ndarray) and inputs.ndim >= 1 and inputs.dtype.kind in ("U", "O"):
            return False
        return True

    def save(
        self,
        path: str,
        model_name: str | None = None,
        create_model_card: bool = True,
        train_datasets: list[str] | None = None,
        safe_serialization: bool = True,
    ) -> None:
        """
        Saves a model and its configuration files to a directory, so that it can be loaded again.

        Args:
            path (str): Path on disk where the model will be saved.
            model_name (str, optional): Optional model name.
            create_model_card (bool, optional): If True, create a README.md with basic information about this model.
            train_datasets (List[str], optional): Optional list with the names of the datasets used to train the model.
            safe_serialization (bool, optional): If True, save the model using safetensors. If False, save the model
                the traditional (but unsafe) PyTorch way.
        """
        if path is None:
            return

        os.makedirs(path, exist_ok=True)

        logger.info(f"Saving model to {path}")
        modules_config = []

        # Save model-level configuration options
        config = self._get_model_config()
        with open(os.path.join(path, "config_sentence_transformers.json"), "w", encoding="utf8") as fOut:
            json.dump(config, fOut, indent=2, sort_keys=True)

        # Save modules
        for idx, name in enumerate(self._modules):
            module: Module = self._modules[name]
            if (
                idx == 0 and hasattr(module, "save_in_root") and module.save_in_root
            ):  # Save first module in the main folder
                model_path = os.path.join(path, "")
            else:
                model_path = os.path.join(path, str(idx) + "_" + type(module).__name__)

            os.makedirs(model_path, exist_ok=True)
            # Try to save with safetensors, but fall back to the traditional PyTorch way if the module doesn't support it
            try:
                module.save(model_path, safe_serialization=safe_serialization)
            except TypeError:
                module.save(model_path)

            class_ref = type(module).__module__
            # For remote modules, we want to remove "transformers_modules.{repo_name}":
            if class_ref.startswith("transformers_modules."):
                class_file = sys.modules[class_ref].__file__

                # Save the custom module file
                dest_file = Path(model_path) / (Path(class_file).name)
                shutil.copy(class_file, dest_file)

                # Save all files imported in the custom module file
                for needed_file in get_relative_import_files(class_file):
                    dest_file = Path(model_path) / (Path(needed_file).name)
                    shutil.copy(needed_file, dest_file)

                # For remote modules, we want to ignore the "transformers_modules.{repo_id}" part,
                # i.e. we only want the filename
                class_ref = f"{class_ref.split('.')[-1]}.{type(module).__name__}"
            else:
                class_ref = f"{class_ref}.{type(module).__name__}"

            module_config = {"idx": idx, "name": name, "path": os.path.basename(model_path), "type": class_ref}
            if self.module_kwargs and name in self.module_kwargs and (module_kwargs := self.module_kwargs[name]):
                module_config["kwargs"] = module_kwargs
            modules_config.append(module_config)

        with open(os.path.join(path, "modules.json"), "w", encoding="utf8") as fOut:
            json.dump(modules_config, fOut, indent=2)

        if create_model_card:
            self._create_model_card(path, model_name, train_datasets)

    def _get_model_config(self) -> dict[str, Any]:
        return {
            "model_type": self.model_type,
            "__version__": {
                "sentence_transformers": __version__,
                "transformers": transformers.__version__,
                "pytorch": torch.__version__,
            },
            "prompts": self.prompts,
            "default_prompt_name": self.default_prompt_name,
        }

    def save_pretrained(
        self,
        path: str,
        model_name: str | None = None,
        create_model_card: bool = True,
        train_datasets: list[str] | None = None,
        safe_serialization: bool = True,
    ) -> None:
        """
        Saves a model and its configuration files to a directory, so that it can be loaded again.

        Args:
            path (str): Path on disk where the model will be saved.
            model_name (str, optional): Optional model name.
            create_model_card (bool, optional): If True, create a README.md with basic information about this model.
            train_datasets (List[str], optional): Optional list with the names of the datasets used to train the model.
            safe_serialization (bool, optional): If True, save the model using safetensors. If False, save the model
                the traditional (but unsafe) PyTorch way.
        """
        self.save(
            path,
            model_name=model_name,
            create_model_card=create_model_card,
            train_datasets=train_datasets,
            safe_serialization=safe_serialization,
        )

    @classmethod
    def merge(
        cls,
        models: Sequence[str | Path | Self],
        method: str = "linear",
        *,
        base_model: str | Path | Self | None = None,
        parameters: dict[str, Any] | None = None,
        dtype: str | torch.dtype | None = torch.float32,
        out_dtype: str | torch.dtype | None = None,
        device: str | torch.device = "cpu",
        batch_options: BatchOptions | None = None,
        **load_kwargs: Any,
    ) -> Self:
        """Merge compatible models using mergekit's in-memory API.

        Requires ``mergekit>=0.1.5``, available through the ``merge`` extra.
        All models, including an optional base, must have matching module configurations,
        tokenizer vocabularies, state keys, and tied weights. Models should be fine-tunes
        of a common ancestor. The chosen method applies to every floating-point tensor,
        including projection and classification heads.

        Compatibility is checked before merging. For example, different pooling modes,
        transformer configurations, or token-to-ID mappings are rejected even if weight
        shapes match. Saved transformer metadata and dtype declarations may differ, and
        model-level prompts may differ because the first model supplies the output's
        prompts, but successful validation does not guarantee improved task performance.

        All input weights and the merged result are held in memory. The inputs are left
        unchanged. Configuration, prompts, and processors are inherited from the first
        model, and a fresh model card is generated when saving.

        Args:
            models: Two or more model instances, local paths, or Hugging Face model IDs.
            method: A registered mergekit method. Supported built-in options are
                ``arcee_fusion``, ``breadcrumbs``, ``breadcrumbs_ties``, ``dare_linear``,
                ``dare_ties``, ``della``, ``della_linear``, ``karcher``, ``linear``,
                ``model_stock``, ``multislerp``, ``nearswap``, ``nuslerp``, ``ram``,
                ``ramplus_tl``, ``sce``, ``slerp``, ``task_arithmetic``, and ``ties``.
                See `mergekit's merge methods documentation
                <https://github.com/arcee-ai/mergekit/blob/main/docs/merge_methods.md>`_
                for descriptions and method-specific parameters. Defaults to ``linear``.
            base_model: Reference model for methods operating on task vectors. It can
                be one of the inputs or a separate model with the same architecture.
                SLERP defaults to the first input as its base.
            parameters: Mergekit parameters, such as ``{"weight": [0.6, 0.4]}`` for
                linear merging or ``{"t": 0.4}`` for SLERP. Weight defaults to 1 for
                methods accepting it, and SLERP defaults to ``t=0.5``. Other defaults
                come from mergekit. Per-input maps use the indices in ``models``.
                A separate base has index ``len(models)``. For task-vector methods,
                weight sequences cover only non-base inputs, in their original order.
            dtype: Dtype of floating-point inputs passed to the merge method, as a torch
                dtype or its name. Defaults to float32. With None, mergekit promotes
                the input dtypes separately for each tensor. Method-specific internal
                computations may use a different precision.
            out_dtype: Optional dtype to cast merged floating-point tensors to. With
                None, preserve the method's output dtypes. For example, keep dtype at
                float32 and set out_dtype to float16 to cast only after merging.
            device: Device on which to merge and return the result. Defaults to CPU.
            batch_options: Optional ``mergekit.merge_methods.BatchOptions`` controlling
                tensor packing through ``max_bytes`` and ``max_groups``. This does not
                limit total memory usage. With None, mergekit's defaults apply.
            **load_kwargs: Arguments passed to ``cls(...)`` when loading paths or IDs.

        Returns:
            A new model in evaluation mode. Call ``merged.save_pretrained(path)`` or
            ``merged.push_to_hub(repo_id)`` to save it.

        Example::

            from sentence_transformers import SentenceTransformer

            merged = SentenceTransformer.merge(
                models=[
                    "sentence-transformers/all-MiniLM-L6-v2",
                    "sentence-transformers/multi-qa-MiniLM-L6-cos-v1",
                ],
                parameters={"weight": [0.6, 0.4]},
            )
            merged.save_pretrained("merged-MiniLM-L6")
            embeddings = merged.encode(["Hello, world!"])
        """
        from sentence_transformers.base.merging import merge_models

        return merge_models(
            cls=cls,
            models=models,
            method=method,
            base_model=base_model,
            parameters=parameters,
            dtype=dtype,
            out_dtype=out_dtype,
            device=device,
            batch_options=batch_options,
            **load_kwargs,
        )

    def _update_default_model_id(self, model_card: str) -> str:
        """Update the default model ID in the model card."""
        if self.model_card_data.model_id:
            model_card = model_card.replace(
                f'model = {self.__class__.__name__}("{self._model_card_model_id_placeholder}"',
                f'model = {self.__class__.__name__}("{self.model_card_data.model_id}"',
            )
        return model_card

    def _create_model_card(
        self, path: str, model_name: str | None = None, train_datasets: list[str] | None = "deprecated"
    ) -> None:
        """
        Create an automatic model card and store it in the specified path.

        Args:
            path (str): The path where the model card will be stored.
            model_name (Optional[str], optional): The name of the model. Defaults to None.
            train_datasets (Optional[List[str]], optional): Deprecated argument, ignored.

        Returns:
            None
        """
        if model_name:
            model_path = Path(model_name)
            if not model_path.exists() and not self.model_card_data.model_id:
                self.model_card_data.model_id = model_name

        # Set the save directory so that assets (images, audio, etc.) can be saved alongside the model
        self.model_card_data.save_dir = path

        # If we loaded a model from the Hub, and no training was done, then
        # we don't generate a new model card, but reuse the old one instead.
        if self._model_card_text and "generated_from_trainer" not in self.model_card_data.tags:
            model_card = self._model_card_text
            model_card = self._update_default_model_id(model_card)
        else:
            try:
                model_card = generate_model_card(self)
            except Exception:
                logger.error(
                    f"Error while generating model card:\n{traceback.format_exc()}"
                    "Consider opening an issue on https://github.com/huggingface/sentence-transformers/issues with this traceback.\n"
                    "Skipping model card creation."
                )
                return

        with open(os.path.join(path, "README.md"), "w", encoding="utf8") as fOut:
            fOut.write(model_card)

    @save_to_hub_args_decorator
    def save_to_hub(
        self,
        repo_id: str,
        organization: str | None = None,
        token: str | None = None,
        private: bool | None = None,
        safe_serialization: bool = True,
        commit_message: str = "Add new model.",
        local_model_path: str | None = None,
        exist_ok: bool = False,
        replace_model_card: bool = False,
        train_datasets: list[str] | None = None,
    ) -> str:
        """
        DEPRECATED, use `push_to_hub` instead.

        Uploads all elements of this model to a new HuggingFace Hub repository.

        Args:
            repo_id (str): Repository name for your model in the Hub, including the user or organization.
            organization (str, optional): DEPRECATED, include the organization in ``repo_id`` instead
                (e.g. ``"organization/repo_id"``).
            token (str, optional): An authentication token (See https://huggingface.co/settings/token)
            private (bool, optional): Set to true, for hosting a private model
            safe_serialization (bool, optional): If true, save the model using safetensors. If false, save the model the traditional PyTorch way
            commit_message (str, optional): Message to commit while pushing.
            local_model_path (str, optional): Path of the model locally. If set, this file path will be uploaded. Otherwise, the current model will be uploaded
            exist_ok (bool, optional): If true, saving to an existing repository is OK. If false, saving only to a new repository is possible
            replace_model_card (bool, optional): If true, replace an existing model card in the hub with the automatically created model card
            train_datasets (List[str], optional): Datasets used to train the model. If set, the datasets will be added to the model card in the Hub.

        Returns:
            str: The url of the commit of your model in the repository on the Hugging Face Hub.
        """
        logger.warning(
            "The `save_to_hub` method is deprecated and will be removed in a future version of SentenceTransformers."
            " Please use `push_to_hub` instead for future model uploads."
        )

        if organization:
            if "/" not in repo_id:
                logger.warning(
                    f'Providing an `organization` to `save_to_hub` is deprecated. Please use `repo_id="{organization}/{repo_id}"` instead.'
                )
                repo_id = f"{organization}/{repo_id}"
            elif repo_id.split("/")[0] != organization:
                raise ValueError(
                    "Providing an `organization` to `save_to_hub` is deprecated. Please use `repo_id` instead."
                )
            else:
                logger.warning(
                    f'Providing an `organization` to `save_to_hub` is deprecated. Please use `repo_id="{repo_id}"` instead.'
                )

        return self.push_to_hub(
            repo_id=repo_id,
            token=token,
            private=private,
            safe_serialization=safe_serialization,
            commit_message=commit_message,
            local_model_path=local_model_path,
            exist_ok=exist_ok,
            replace_model_card=replace_model_card,
            train_datasets=train_datasets,
        )

    def push_to_hub(
        self,
        repo_id: str,
        token: str | None = None,
        private: bool | None = None,
        safe_serialization: bool = True,
        commit_message: str | None = None,
        local_model_path: str | None = None,
        exist_ok: bool = False,
        replace_model_card: bool = False,
        train_datasets: list[str] | None = None,
        revision: str | None = None,
        create_pr: bool = False,
    ) -> str:
        """
        Uploads all elements of this model to a HuggingFace Hub repository, creating it if it doesn't exist.

        Args:
            repo_id (str): Repository name for your model in the Hub, including the user or organization.
            token (str, optional): An authentication token (See https://huggingface.co/settings/token)
            private (bool, optional): Set to true, for hosting a private model
            safe_serialization (bool, optional): If true, save the model using safetensors. If false, save the model the traditional PyTorch way
            commit_message (str, optional): Message to commit while pushing.
            local_model_path (str, optional): Path of the model locally. If set, this file path will be uploaded. Otherwise, the current model will be uploaded
            exist_ok (bool, optional): If true, saving to an existing repository is OK. If false, saving only to a new repository is possible
            replace_model_card (bool, optional): If true, replace an existing model card in the hub with the
                automatically created model card. If false (default), keep the existing model card if one exists
                in the repository.
            train_datasets (List[str], optional): Datasets used to train the model. If set, the datasets will be added to the model card in the Hub.
            revision (str, optional): Branch to push the uploaded files to
            create_pr (bool, optional): If True, create a pull request instead of pushing directly to the main branch

        Returns:
            str: The url of the commit of your model in the repository on the Hugging Face Hub.
        """
        api = HfApi(token=token)
        repo_url = api.create_repo(
            repo_id=repo_id,
            private=private,
            repo_type=None,
            exist_ok=exist_ok or create_pr,
        )
        repo_id = repo_url.repo_id  # Update the repo_id in case the old repo_id didn't contain a user or organization
        self.model_card_data.set_model_id(repo_id)
        if revision is not None:
            api.create_branch(repo_id=repo_id, branch=revision, exist_ok=True)

        if commit_message is None:
            backend = self.get_backend()
            if backend == "torch":
                commit_message = f"Add new {self.__class__.__name__} model"
            else:
                commit_message = f"Add new {self.__class__.__name__} model with an {backend} backend"

        commit_description = ""
        if create_pr:
            commit_description = f"""\
Hello!

This pull request has been automatically generated to add {self.__class__.__name__} compatibility.

## Full Model Architecture:
```
{self}
```

{self._push_to_hub_usage_tip(repo_id)}"""

        if local_model_path:
            folder_url = api.upload_folder(
                repo_id=repo_id,
                folder_path=local_model_path,
                commit_message=commit_message,
                commit_description=commit_description if create_pr else None,
                create_pr=create_pr,
                revision=revision,
            )
        else:
            with tempfile.TemporaryDirectory() as tmp_dir:
                if replace_model_card:
                    create_model_card_for_path = True
                else:
                    # If replace_model_card=False, skip model card creation only if there's already a README.md.
                    # On a transient Hub error during the probe, default to skipping card creation so we
                    # don't accidentally overwrite an existing README we couldn't verify.
                    try:
                        existing_readme = load_file_path(
                            repo_id, "README.md", token=token, revision=revision, local_files_only=False
                        )
                        create_model_card_for_path = existing_readme is None
                    except Exception as exc:
                        logger.warning(
                            f"Could not check for an existing README.md on {repo_id!r} ({type(exc).__name__}: {exc}). "
                            "Skipping model card creation to avoid overwriting any existing card."
                        )
                        create_model_card_for_path = False
                self.save(
                    tmp_dir,
                    model_name=repo_id,
                    create_model_card=create_model_card_for_path,
                    train_datasets=train_datasets,
                    safe_serialization=safe_serialization,
                )
                folder_url = api.upload_folder(
                    repo_id=repo_id,
                    folder_path=tmp_dir,
                    commit_message=commit_message,
                    commit_description=commit_description if create_pr else None,
                    create_pr=create_pr,
                    revision=revision,
                )

        if create_pr:
            logger.info(f"A pull request has been created at {folder_url.pr_url}")
            return folder_url.pr_url

        return folder_url.commit_url

    def _load_modules(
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
    ) -> tuple[list[nn.Module] | OrderedDict[str, nn.Module], dict[str, Any]]:
        load_kwargs = {
            "token": token,
            "cache_folder": cache_folder,
            "revision": revision,
            "trust_remote_code": trust_remote_code,
            "local_files_only": local_files_only,
            "model_kwargs": model_kwargs,
            "processor_kwargs": processor_kwargs,
            "config_kwargs": config_kwargs,
        }

        # Check if this is a Sentence Transformer model
        modules_json_path = load_file_path(
            model_name_or_path,
            "modules.json",
            token=token,
            cache_folder=cache_folder,
            revision=revision,
            local_files_only=local_files_only,
        )
        if modules_json_path is None:
            logger.info(f"No modules.json found for {model_name_or_path}, initializing a new {self.model_type} model.")
            return self._load_default_modules(model_name_or_path, **load_kwargs)

        model_type_being_loaded = self._get_model_type(
            model_name_or_path,
            token=token,
            cache_folder=cache_folder,
            revision=revision,
            local_files_only=local_files_only,
        )
        if model_type_being_loaded == self.model_type:
            logger.info(f"Loading {self.model_type} model from {model_name_or_path}.")
            return self._load_config_modules(model_name_or_path, **load_kwargs)

        logger.warning(f"Converting {model_type_being_loaded} model {model_name_or_path} to {self.model_type}.")
        return self._load_converted_modules(model_name_or_path, **load_kwargs, model_type=model_type_being_loaded)

    @abstractmethod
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
    ) -> tuple[list[nn.Module] | OrderedDict[str, nn.Module], dict[str, Any]]:
        """

        Args:
            model_name_or_path (str): The name or path of the pre-trained model.
            token (Optional[Union[bool, str]]): The token to use for the model.
            cache_folder (Optional[str]): The folder to cache the model.
            revision (Optional[str], optional): The revision of the model. Defaults to None.
            trust_remote_code (bool, optional): Whether to trust remote code. Defaults to False.
            local_files_only (bool, optional): Whether to use only local files. Defaults to False.
            model_kwargs (Optional[Dict[str, Any]], optional): Additional keyword arguments for the model. Defaults to None.
            processor_kwargs (Optional[Dict[str, Any]], optional): Additional keyword arguments for the processor/tokenizer. Defaults to None.
            config_kwargs (Optional[Dict[str, Any]], optional): Additional keyword arguments for the config. Defaults to None.

        Returns:
            List[nn.Module]: A list containing the transformer model and the pooling model.
        """

    def _load_config_modules(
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
    ) -> tuple[list[nn.Module] | OrderedDict[str, nn.Module], dict[str, Any]]:
        """
        Loads a full model using the modules.json file.

        Args:
            model_name_or_path (str): The name or path of the pre-trained model.
            token (Optional[Union[bool, str]]): The token to use for the model.
            cache_folder (Optional[str]): The folder to cache the model.
            revision (Optional[str], optional): The revision of the model. Defaults to None.
            trust_remote_code (bool, optional): Whether to trust remote code. Defaults to False.
            local_files_only (bool, optional): Whether to use only local files. Defaults to False.
            model_kwargs (Optional[Dict[str, Any]], optional): Additional keyword arguments for the model. Defaults to None.
            processor_kwargs (Optional[Dict[str, Any]], optional): Additional keyword arguments for the processor/tokenizer. Defaults to None.
            config_kwargs (Optional[Dict[str, Any]], optional): Additional keyword arguments for the config. Defaults to None.

        Returns:
            Tuple[OrderedDict[str, nn.Module], OrderedDict[str, Any]]: An ordered dictionary containing the modules of the model and their kwargs.
        """
        # Check if the config_sentence_transformers.json file exists (exists since v2 of the framework)
        config_sentence_transformers_json_path = load_file_path(
            model_name_or_path,
            "config_sentence_transformers.json",
            token=token,
            cache_folder=cache_folder,
            revision=revision,
            local_files_only=local_files_only,
        )
        if config_sentence_transformers_json_path is not None:
            with open(config_sentence_transformers_json_path, encoding="utf8") as fIn:
                model_config = json.load(fIn)

            # Fail before any modules are loaded if the environment doesn't meet the author's requirements
            check_version_requirements(model_config.get("requirements"), source=model_name_or_path)

            if (
                "__version__" in model_config
                and "sentence_transformers" in model_config["__version__"]
                and version.parse(model_config["__version__"]["sentence_transformers"]) > version.parse(__version__)
            ):
                logger.warning(
                    f"This model was created with Sentence Transformers version {model_config['__version__']['sentence_transformers']}, "
                    f"but you're using version {__version__}. Consider updating to the latest version to avoid potential issues."
                )

            self._parse_model_config(model_config)

        # Check if a readme exists. README is optional metadata. A transient Hub error
        # here shouldn't block model loading.
        try:
            model_card_path = load_file_path(
                model_name_or_path,
                "README.md",
                token=token,
                cache_folder=cache_folder,
                revision=revision,
                local_files_only=local_files_only,
            )
        except Exception as exc:
            logger.warning(
                f"Could not fetch README.md from {model_name_or_path!r} ({type(exc).__name__}: {exc}). "
                "Model will load without a model card."
            )
            model_card_path = None
        if model_card_path is not None:
            try:
                with open(model_card_path, encoding="utf8") as fIn:
                    self._model_card_text = fIn.read()
            except Exception:
                pass

        # Load the modules
        modules_json_path = load_file_path(
            model_name_or_path,
            "modules.json",
            token=token,
            cache_folder=cache_folder,
            revision=revision,
            local_files_only=local_files_only,
        )
        with open(modules_json_path, encoding="utf8") as fIn:
            modules_config = json.load(fIn)

        for module_config in modules_config:
            _validate_relative_path(module_config["path"])

        modules = OrderedDict()
        module_kwargs = OrderedDict()
        for module_config in modules_config:
            class_ref = module_config["type"]
            module_class: type[Module] = self._load_module_class_from_ref(
                class_ref,
                model_name_or_path,
                trust_remote_code,
                revision,
                model_kwargs,
                token=token,
                cache_folder=cache_folder,
                local_files_only=local_files_only,
            )

            # Backwards compatibility: if the module is older and its `load` method only supports one parameter,
            # a path to a local directory containing the module files, then we load it with the old style
            load_signature = inspect.signature(module_class.load)
            # Check if the `load` method only accepts a single parameter (the path to the local directory).
            # This indicates an older module that does not support the newer loading method with multiple arguments.
            if len(load_signature.parameters) == 1:
                signature = inspect.signature(module_class.__init__)
                # Detect Transformer-based modules by checking for model/config kwargs in __init__.
                # Old custom modules (e.g. jinaai/jina-embeddings-v3) use model_args/config_args.
                # New-style modules use model_kwargs/config_kwargs.
                init_params = set(signature.parameters)
                uses_old_names = {"model_args", "config_args", "tokenizer_args"} & init_params
                uses_new_names = {"model_kwargs", "config_kwargs"} <= init_params
                if uses_new_names or uses_old_names:
                    init_kwargs = Transformer._load_init_kwargs(
                        model_name_or_path,
                        # Loading-specific keyword arguments
                        subfolder=module_config["path"],
                        token=token,
                        cache_folder=cache_folder,
                        revision=revision,
                        local_files_only=local_files_only,
                        # Module-specific keyword arguments
                        trust_remote_code=trust_remote_code,
                        model_kwargs=model_kwargs,
                        processor_kwargs=processor_kwargs,
                        config_kwargs=config_kwargs,
                        backend=self.backend,
                    )

                    # Remap new-style keys back to old-style for old custom modules.
                    new_to_old_name_mapping = {
                        "model_kwargs": "model_args",
                        "processor_kwargs": "tokenizer_args",
                        "config_kwargs": "config_args",
                    }
                    if uses_old_names and not uses_new_names:
                        for new_name, old_name in new_to_old_name_mapping.items():
                            if new_name in init_kwargs:
                                init_kwargs[old_name] = init_kwargs.pop(new_name)

                    # Some new config value (defaults) might not be supported by old modules, so we can drop them
                    optional_params = {"modality_config", "module_output_name"}
                    for new_name in optional_params:
                        if new_name in init_kwargs and new_name not in init_params:
                            init_kwargs.pop(new_name)

                    module = module_class(model_name_or_path, **init_kwargs)

                else:
                    # Old modules that don't support the new loading method and don't seem Transformer-based
                    # are loaded by downloading the full directories and calling .load() with the old style
                    # (i.e. only a path to the local directory)
                    local_path = load_dir_path(
                        model_name_or_path=model_name_or_path,
                        subfolder=module_config["path"],
                        token=token,
                        cache_folder=cache_folder,
                        revision=revision,
                        local_files_only=local_files_only,
                    )
                    module = module_class.load(local_path)

            else:
                # Only pass a non-empty init_defaults: third-party load() overrides without **kwargs would fail
                extra_load_kwargs: dict[str, Any] = {}
                if init_defaults := self._get_module_init_defaults(class_ref):
                    extra_load_kwargs["init_defaults"] = init_defaults
                # Modules that resolve class refs of their own (Router) opt in by declaring the parameter
                if self._module_classes and "module_classes" in load_signature.parameters:
                    extra_load_kwargs["module_classes"] = self._module_classes

                # Newer modules that support the new loading method are loaded with the new style
                # i.e. with many keyword arguments that can optionally be used by the modules
                module = module_class.load(
                    model_name_or_path,
                    # Loading-specific keyword arguments
                    subfolder=module_config["path"],
                    token=token,
                    cache_folder=cache_folder,
                    revision=revision,
                    local_files_only=local_files_only,
                    # Module-specific keyword arguments
                    trust_remote_code=trust_remote_code,
                    model_kwargs=model_kwargs,
                    processor_kwargs=processor_kwargs,
                    config_kwargs=config_kwargs,
                    backend=self.backend,
                    **extra_load_kwargs,
                )

            modules[module_config["name"]] = module
            module_kwargs[module_config["name"]] = module_config.get("kwargs", [])

        if revision is None:
            path_parts = Path(modules_json_path)
            if len(path_parts.parts) >= 2:
                revision_path_part = Path(modules_json_path).parts[-2]
                if len(revision_path_part) == 40 and all(c in "0123456789abcdef" for c in revision_path_part):
                    revision = revision_path_part
        if not local_files_only:
            self.model_card_data.set_base_model(model_name_or_path, revision=revision)
        return modules, module_kwargs

    def _parse_model_config(self, model_config: dict[str, Any]) -> None:
        """Parse model configuration and merge saved prompts/defaults with user-provided values.

        User-provided prompts and default_prompt_name take precedence over saved config values.
        Saved prompts are only used for keys not already present in ``self.prompts``, or where the
        current value is ``None`` (i.e. a default placeholder, not yet filled by the user or config).
        Empty string ``""`` is treated as an intentional user-provided value and will not be overwritten.
        """
        # Only update prompts that aren't already set by the user or defaults
        for prompt_name, prompt_text in model_config.get("prompts", {}).items():
            if prompt_name not in self.prompts or self.prompts[prompt_name] is None:
                self.prompts[prompt_name] = prompt_text
        if self.default_prompt_name is None:
            self.default_prompt_name = model_config.get("default_prompt_name", None)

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
        """Load a save of a different model type by building this class's default modules on top of it.

        The source's ``config_sentence_transformers.json`` is deliberately not parsed: this path
        replaces the source's modules with this family's defaults, so its inference-time settings
        (``prompts``, ``default_prompt_name``, ``similarity_fn_name``) no longer describe the loaded
        model and would silently misapply, e.g. a reranker's default prompt prepended to every
        ``encode`` call. Subclass overrides that reuse the saved modules instead (the
        SentenceTransformer branches of SparseEncoder and MultiVectorEncoder) do keep those settings.
        """
        return self._load_default_modules(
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

    def _get_model_type(
        self,
        model_name_or_path: str,
        token: bool | str | None,
        cache_folder: str | None,
        revision: str | None = None,
        local_files_only: bool = False,
    ) -> str:
        """
        Retrieves the model_type from the config_sentence_transformers.json file.

        This is used to determine whether the model being loaded matches the current class
        (e.g., a SentenceTransformer model loaded with SentenceTransformer, or a SparseEncoder model
        loaded with SparseEncoder). When the model type doesn't match, we switch to a converted
        loading method to ensure compatibility.

        Defaults to "SentenceTransformer" if the config file is missing or has no "model_type" key,
        for backwards compatibility with older models.

        Args:
            model_name_or_path (str): The name or path of the pre-trained model.
            token (Optional[Union[bool, str]]): The token to use for the model.
            cache_folder (Optional[str]): The folder to cache the model.
            revision (Optional[str], optional): The revision of the model. Defaults to None.
            local_files_only (bool, optional): Whether to use only local files. Defaults to False.

        Returns:
            str: The model type, e.g. "SentenceTransformer", "SparseEncoder", or "CrossEncoder".
        """
        config_sentence_transformers_json_path = load_file_path(
            model_name_or_path,
            "config_sentence_transformers.json",
            token=token,
            cache_folder=cache_folder,
            revision=revision,
            local_files_only=local_files_only,
        )

        if config_sentence_transformers_json_path is None:
            return "SentenceTransformer"

        with open(config_sentence_transformers_json_path, encoding="utf8") as fIn:
            config = json.load(fIn)
            # Older SentenceTransformer models won't have "model_type", so those default to "SentenceTransformer"
            return config.get("model_type", "SentenceTransformer")

    def _get_module_init_defaults(self, class_ref: str) -> dict[str, Any]:
        """Hook for subclasses to inject extra defaults into a module's ``__init__`` at load time.

        Returned kwargs are forwarded to ``module_class.load(..., init_defaults=...)`` and applied
        with ``setdefault`` priority: saved config wins, so this only fills keys the saved config
        omitted. Used by :class:`~sentence_transformers.multi_vector_encoder.model.MultiVectorEncoder` to flip the
        ``query_expansion`` / ``query_length`` / ``document_length`` knobs on for the backbone
        Transformer when promoting a dense SentenceTransformer or PyLate v3 checkpoint, without
        post-init ``setattr`` + re-validation. Base implementation returns ``{}``.
        """
        return {}

    def _load_module_class_from_ref(
        self,
        class_ref: str,
        model_name_or_path: str,
        trust_remote_code: bool,
        revision: str | None,
        model_kwargs: dict[str, Any] | None,
        token: bool | str | None = None,
        cache_folder: str | None = None,
        local_files_only: bool = False,
    ) -> type:
        """
        Load a module class from a class reference string, preferring a class supplied via ``module_classes``.

        Args:
            class_ref: The class reference string (e.g., "sentence_transformers.sentence_transformer.modules.Pooling")
            model_name_or_path: The model name or path
            trust_remote_code: Whether to trust remote code
            revision: The model revision
            model_kwargs: Additional model kwargs
            token: Hub auth token, required for private repos when fetching custom modeling files.
            cache_folder: Optional override for the Hub cache directory.
            local_files_only: Restrict to local cache (no Hub network calls).

        Returns:
            The module class
        """
        if module_class := self._module_classes.get(class_ref):
            return module_class

        return import_module_class(
            class_ref,
            model_name_or_path=model_name_or_path,
            trust_remote_code=trust_remote_code,
            revision=revision,
            code_revision=(model_kwargs or {}).get("code_revision"),
            token=token,
            cache_folder=cache_folder,
            local_files_only=local_files_only,
        )

    def evaluate(self, evaluator: BaseEvaluator, output_path: str | None = None) -> dict[str, float] | float:
        """
        Evaluate the model based on an evaluator

        Args:
            evaluator (BaseEvaluator): The evaluator used to evaluate the model.
            output_path (str, optional): The path where the evaluator can write the results. Defaults to None.

        Returns:
            The evaluation results.
        """
        if output_path is not None:
            os.makedirs(output_path, exist_ok=True)
        return evaluator(self, output_path)

    def activation_checkpointing_enable(
        self,
        activation_checkpointing_kwargs: dict[str, Any] | None = None,
        **kwargs,
    ) -> None:
        """Enable activation checkpointing for the model.

        Args:
            activation_checkpointing_kwargs (dict[str, Any], optional): Keyword arguments passed to
                ``torch.utils.checkpoint.checkpoint``.
            **kwargs: Additional options passed to the underlying model's checkpointing method.
        """
        for module in self.modules():
            if module is self:
                continue
            enable = getattr(module, "activation_checkpointing_enable", None)
            if enable is None:
                enable = getattr(module, "gradient_checkpointing_enable", None)
            if enable is not None:
                if getattr(module, "supports_gradient_checkpointing", True) is False:
                    # e.g. a `*ForRetrieval` wrapper that doesn't declare support while its inner
                    # model does: skip it so the supporting submodules still enable checkpointing.
                    logger.warning_once(
                        f"{type(module).__name__} does not support activation checkpointing, skipping it."
                    )
                    continue
                enable(activation_checkpointing_kwargs, **kwargs)

    def gradient_checkpointing_enable(
        self,
        gradient_checkpointing_kwargs: dict[str, Any] | None = None,
        **kwargs,
    ) -> None:
        """Alias for :meth:`activation_checkpointing_enable` using the legacy argument name."""
        self.activation_checkpointing_enable(gradient_checkpointing_kwargs, **kwargs)

    def _place_modules(self) -> None:
        """Align auxiliary modules without changing backbones or dispatched submodules."""
        device = self.device
        first_param = next(self[0].parameters(), None)
        dtype = first_param.dtype if first_param is not None else None
        modules = list(self.modules())
        protected: set[nn.Module] = set()

        def collect_hook(module: nn.Module, hook: ModelHook | None) -> None:
            if getattr(hook, "execution_device", None) is not None:
                if getattr(hook, "place_submodules", True):
                    protected.update(module.modules())
                else:
                    protected.add(module)
            for child in getattr(hook, "hooks", ()):
                collect_hook(module, child)

        for module in modules:
            if self._device_map is not None and isinstance(module, Transformer):
                protected.update(module.model.modules())
            elif self._device_map is not None and isinstance(module, PreTrainedModel):
                protected.update(module.modules())
            collect_hook(module, module.__dict__.get("_hf_hook"))

        def convert(tensor: Tensor) -> Tensor:
            return tensor.to(device=device, dtype=dtype if tensor.is_floating_point() or tensor.is_complex() else None)

        for module in reversed(modules):
            if module not in protected:
                if isinstance(module, BaseModel):
                    super(BaseModel, module)._apply(convert, recurse=False)
                else:
                    module._apply(convert, recurse=False)

    @torch.inference_mode(False)
    def _resolve_inference_device(self, device: int | str | torch.device | None) -> torch.device:
        """Resolve the input device and skip redundant or delegated model moves.

        Delegated models align auxiliary modules during construction and again on first inference
        to include modules added afterward. Finish assembling the model before that inference call,
        or clear the placement cache to prepare it again.
        """
        if self._placement_is_delegated:
            if device is not None:
                override = (
                    "To choose the device yourself, reload the model without a `device_map` or Accelerate hooks."
                    if self._accelerate_placement_hook is not None
                    else "Use `model.to(device)` to override it."
                )
                logger.warning_once(
                    f"Ignoring `device={device}`, as a device map or Accelerate hooks control "
                    f"this model's placement. {override}"
                )
            if not self._modules_placed:
                self._place_modules()
                self._modules_placed = True
            return self.device

        if device is None:
            device = self.device
            target_device = device
        else:
            # Tensor devices canonicalize aliases such as cpu:0 and an unindexed cuda device.
            target_device = torch.empty(0, device=device).device
        if any(tensor.device != target_device for tensor in chain(self.parameters(), self.buffers())):
            self.to(device)
        return target_device

    def to(self, *args: Any, **kwargs: Any) -> Self:
        """Move and/or cast the parameters and buffers, as :meth:`torch.nn.Module.to` does.

        The warning mirrors the one accelerate patches onto the backbone's own ``to``, which the
        ``nn.Module._apply`` recursion under this call never reaches.
        """
        target = args[0] if args else kwargs.get("device", kwargs.get("tensor"))
        device_requested = target is not None and not isinstance(target, torch.dtype)
        if device_requested and self._accelerate_placement_hook is not None:
            logger.warning_once("You shouldn't move a model that is dispatched using accelerate hooks.")
        result = super().to(*args, **kwargs)
        if device_requested:
            self._device_map = None
        return result

    def cpu(self) -> Self:
        """Move the model to the CPU and override its saved device map."""
        result = super().cpu()
        self._device_map = None
        return result

    def cuda(self, device: int | torch.device | None = None) -> Self:
        """Move the model to a CUDA device and override its saved device map."""
        result = super().cuda(device=device)
        self._device_map = None
        return result

    def _apply(self, *args: Any, **kwargs: Any) -> Self:
        """Apply a function to every parameter and buffer, as :meth:`torch.nn.Module._apply` does.

        accelerate patches ``to`` and ``cuda`` on the backbone to refuse moves that would strand the
        weights it offloaded, but ``nn.Module._apply`` recurses past those patches, and ``cpu()`` and
        ``half()`` never reach them at all. Every mover funnels through here, so the guard lives here.
        """
        if self._accelerate_placement_hook is not None and any(
            tensor.device.type == "meta" for tensor in chain(self.parameters(), self.buffers())
        ):
            raise RuntimeError("You can't move a model that has some modules offloaded to cpu or disk.")
        return super()._apply(*args, **kwargs)

    def clear_placement_cache(self) -> None:
        """Clear the cached Accelerate hook and repeat auxiliary alignment on the next inference.

        Call this after attaching, replacing, or removing Accelerate hooks on an existing model.
        It also prepares modules added after the first inference call.
        """
        self.__dict__.pop("_accelerate_placement_hook", None)
        self._modules_placed = False

    @cached_property
    def _accelerate_placement_hook(self) -> ModelHook | None:
        """The first placement hook, including hooks on ordinary modules and inside SequentialHook."""

        def find_hook(hook: ModelHook | None) -> ModelHook | None:
            if getattr(hook, "execution_device", None) is not None:
                return hook
            for child in getattr(hook, "hooks", ()):
                if (found := find_hook(child)) is not None:
                    return found
            return None

        for module in self.modules():
            hook = module.__dict__.get("_hf_hook")
            if hook is not None and (placement_hook := find_hook(hook)) is not None:
                return placement_hook
        return None

    @property
    def _placement_is_delegated(self) -> bool:
        """Whether a requested device map or live placement hooks control inference placement."""
        return self._device_map is not None or self._accelerate_placement_hook is not None

    def get_device_name(self) -> str:
        """Choose a default device for model loading and multi-process pools."""
        return get_device_name()

    @property
    def device(self) -> torch.device:
        """Return the execution device, falling back to model tensors and then CPU."""
        # An offloaded module keeps its parameters on ``meta`` until accelerate streams them in, so the
        # first parameter is not where the model runs. accelerate resolved that when it dispatched.
        if (execution_device := getattr(self._accelerate_placement_hook, "execution_device", None)) is not None:
            return torch.device(execution_device)

        transformers_model = self.transformers_model
        if (device := getattr(transformers_model, "device", None)) is not None:
            return device

        if (parameter := next(self.parameters(), None)) is not None:
            return parameter.device
        if (buffer := next(self.buffers(), None)) is not None:
            return buffer.device

        # DataParallel replicas store their weights as ordinary tensor attributes.
        for module in self.modules():
            for value in vars(module).values():
                if torch.is_tensor(value):
                    return value.device

        return torch.device("cpu")

    def start_multi_process_pool(
        self, target_devices: list[str] | None = None
    ) -> dict[Literal["input", "output", "processes"], Any]:
        """
        Starts a multi-process pool to infer with several independent processes.

        This method is recommended if you want to predict on multiple GPUs or CPUs. It is advised
        to start only one process per GPU. This method works together with predict and
        stop_multi_process_pool.

        Args:
            target_devices (List[str], optional): PyTorch target devices, e.g. ["cuda:0", "cuda:1", ...],
                ["npu:0", "npu:1", ...], ["neuron:0", "neuron:1", ...], or ["cpu", "cpu", "cpu", "cpu"].
                If target_devices is None, :meth:`get_device_name` selects the device type. All available
                devices of that type are used for CUDA, NPU, XPU, and Neuron. Other types use 4 CPU workers.
                Neuron pools require a fresh process with the model loaded on CPU.

        Returns:
            Dict[str, Any]: A dictionary with the target processes, an input queue, and an output queue.

        Note:
            Share a pool by batching inputs together or running inference calls sequentially.
            Submitting work to a pool already in use by another thread in the same process raises
            ``RuntimeError``. If inference is interrupted before all results are collected, stop the
            pool and start a new one before retrying.
        """
        if self._accelerate_placement_hook is not None:
            raise ValueError(
                "Multi-process encoding places the model on each target device itself, which a model "
                "dispatched by accelerate does not allow. Load it without a `device_map` to encode "
                "with a pool."
            )

        if target_devices is None:
            device_type = self.get_device_name().split(":")[0]
            if device_type in ("cuda", "npu", "xpu", "neuron"):
                target_devices = [f"{device_type}:{i}" for i in range(getattr(torch, device_type).device_count())]
            else:
                logger.info("No supported multi-process accelerator is available. Starting 4 CPU workers")
                target_devices = ["cpu"] * 4

        logger.info(f"Starting multi-process pool on devices: {', '.join(map(str, target_devices))}")

        neuron_worker_cores = self._get_neuron_worker_cores(target_devices)

        # Move model to CPU and share memory so child processes can access it.
        # Note: this modifies the model in-place, the model will remain on CPU after this call.
        self.to("cpu")
        self.share_memory()
        ctx = mp.get_context("spawn")
        input_queue = ctx.Queue()
        output_queue = ctx.Queue()
        processes = []
        pool = {"input": input_queue, "output": output_queue, "processes": processes}

        try:
            for device_id in target_devices:
                worker_device = device_id
                core = neuron_worker_cores.get(str(device_id))
                if core is not None:
                    visible_cores = os.environ.get("NEURON_RT_VISIBLE_CORES")
                    # Spawn must inherit visibility before torch caches the device count.
                    os.environ["NEURON_RT_VISIBLE_CORES"] = str(core)
                    worker_device = "neuron:0"
                try:
                    p = ctx.Process(
                        target=self.__class__._multi_process_worker,
                        args=(worker_device, self, input_queue, output_queue),
                        daemon=True,
                    )
                    p.start()
                finally:
                    if core is not None:
                        if visible_cores is None:
                            os.environ.pop("NEURON_RT_VISIBLE_CORES", None)
                        else:
                            os.environ["NEURON_RT_VISIBLE_CORES"] = visible_cores
                processes.append(p)
        except BaseException:
            self.stop_multi_process_pool(pool)
            raise

        return pool

    @staticmethod
    def _get_neuron_worker_cores(target_devices: list[str]) -> dict[str, int]:
        """Validate Neuron pool allocation and map requested devices to visible cores."""
        neuron_devices = [str(device) for device in target_devices if str(device).split(":")[0] == "neuron"]
        if not neuron_devices:
            return {}
        if torch.neuron.is_initialized():
            raise ValueError(
                "Neuron multiprocessing requires a fresh parent process with the model loaded on CPU "
                "(`device='cpu'`). A parent that has used Neuron retains its cores until it exits."
            )

        visible_cores = os.environ.get("NEURON_RT_VISIBLE_CORES")
        if visible_cores:
            neuron_cores = []
            for part in visible_cores.split(","):
                bounds = [int(value) for value in part.strip().split("-")]
                neuron_cores.extend(range(bounds[0], bounds[-1] + 1))
        else:
            neuron_cores = list(range(torch.neuron.device_count()))

        worker_cores = {}
        for device in neuron_devices:
            index = torch.device(device).index
            index = torch.neuron.current_device() if index is None else index
            if index >= len(neuron_cores):
                raise ValueError(f"Neuron device index {index} exceeds the {len(neuron_cores)} visible cores.")
            core = neuron_cores[index]
            if core in worker_cores.values():
                raise ValueError("Each Neuron worker must use a different core.")
            worker_cores[device] = core
        return worker_cores

    @staticmethod
    def stop_multi_process_pool(pool: dict[Literal["input", "output", "processes"], Any]) -> None:
        """
        Stops all processes started with start_multi_process_pool.

        Args:
            pool (Dict[str, object]): A dictionary containing the input queue, output queue, and process list.

        Returns:
            None
        """
        for p in pool["processes"]:
            p.terminate()

        for p in pool["processes"]:
            p.join()
            p.close()

        pool["input"].cancel_join_thread()
        pool["input"].close()
        pool["output"].close()

    def _inference(self, inputs: list, **kwargs) -> Any:
        """Run local inference on normalized inputs with resolved arguments."""
        raise NotImplementedError("This method should be implemented in subclasses.")

    def _multi_process(
        self,
        inputs: Sequence,
        show_progress_bar: bool | None = True,
        pool: dict[Literal["input", "output", "processes"], Any] | None = None,
        device: str | torch.device | list[str | torch.device] | None = None,
        chunk_size: int | None = None,
        **kwargs,
    ) -> list | Tensor:
        """Run inference in a provided pool or a temporary pool created from a list of devices."""
        if chunk_size is not None and chunk_size <= 0:
            raise ValueError(f"chunk_size must be a positive integer, got {chunk_size}.")
        if not inputs:
            return []
        kwargs["show_progress_bar"] = False

        created_pool = False
        if pool is None and isinstance(device, list):
            pool = self.start_multi_process_pool(device)
            created_pool = True

        try:
            if chunk_size is None:
                chunk_size = max(1, min(math.ceil(len(inputs) / len(pool["processes"]) / 10), 5000))
            chunk_starts = range(0, len(inputs), chunk_size)
            num_chunks = len(chunk_starts)

            input_queue: Queue = pool["input"]
            with _POOL_INPUTS_LOCK:
                if input_queue in _BUSY_POOL_INPUTS:
                    raise RuntimeError(
                        "The multi-process pool is already in use. Wait for the current call to finish. "
                        "If it was interrupted, stop the pool and start a new one."
                    )
                _BUSY_POOL_INPUTS.add(input_queue)

            for chunk_id, start in enumerate(chunk_starts):
                input_queue.put([chunk_id, inputs[start : start + chunk_size], kwargs])

            outputs = [None] * num_chunks
            dense_output = None
            copied = 0
            for _ in trange(num_chunks, desc="Chunks", disable=not show_progress_bar):
                chunk_id, output = self._get_worker_result(pool)
                # Copy dense chunks directly into the result to release their shared memory.
                if isinstance(output, Tensor) and output.layout == torch.strided and output.ndim:
                    if dense_output is None:
                        dense_output = output.new_empty((len(inputs), *output.shape[1:]))
                    start = chunk_starts[chunk_id]
                    rows = dense_output[start : start + chunk_size]
                    if rows.shape == output.shape and rows.dtype == output.dtype:
                        output = rows.copy_(output)
                        copied += 1
                outputs[chunk_id] = output

            # Chunk IDs restart at zero, so only release the pool once all results have been collected.
            with _POOL_INPUTS_LOCK:
                _BUSY_POOL_INPUTS.remove(input_queue)

            if copied == num_chunks:
                return dense_output
            for output in outputs:
                if isinstance(output, Exception):
                    raise output

            if isinstance(outputs[0], Tensor):
                return torch.cat(outputs)
            return [item for chunk in outputs for item in chunk]
        finally:
            if created_pool:
                self.stop_multi_process_pool(pool)

    @classmethod
    def _multi_process_worker(
        cls,
        target_device: str,
        model: BaseModel,
        input_queue: Queue,
        results_queue: Queue,
    ) -> None:
        """Run inference on queued chunks in a worker process.

        Workers are terminated externally via ``stop_multi_process_pool``.
        """
        while True:
            chunk_id, inputs, kwargs = input_queue.get()
            try:
                outputs = model._inference(inputs, device=target_device, **kwargs)
                outputs = _move_tensors_to_cpu(outputs)
            except Exception as exc:
                results_queue.put(cls._report_worker_failure(chunk_id, exc, target_device))
            else:
                results_queue.put([chunk_id, outputs])

    @staticmethod
    def _get_worker_result(
        pool: dict[Literal["input", "output", "processes"], Any], poll_interval: float = 1.0
    ) -> Any:
        """Wait for a result, checking for dead workers whenever the queue is empty."""
        while True:
            try:
                return pool["output"].get(timeout=poll_interval)
            except queue.Empty:
                pass
            dead = [p for p in pool["processes"] if not p.is_alive()]
            if dead:
                details = ", ".join(f"pid {p.pid} (exit code {p.exitcode})" for p in dead)
                raise RuntimeError(
                    f"{len(dead)} multi-process pool worker(s) died unexpectedly: {details}. "
                    "Stop the pool and start a new one before retrying."
                )

    @classmethod
    def _report_worker_failure(cls, chunk_id: int, exc: Exception, target_device: str) -> list[int | Exception]:
        """Log a chunk that a worker failed to process and build the result to enqueue for it.

        :meth:`_multi_process` blocks for exactly one result per submitted chunk, so a worker that
        dies without reporting leaves it waiting forever. The queue pickles in a feeder thread
        after ``put`` returns, so an exception that cannot round-trip is replaced by its formatted
        traceback rather than being dropped there.
        """
        logger.exception(f"Error in {cls.__name__} worker process on {target_device} for chunk {chunk_id}")
        try:
            pickle.loads(pickle.dumps(exc))
        except Exception:
            exc = RuntimeError("".join(traceback.format_exception(exc)))
        return [chunk_id, exc]

    @property
    def tokenizer(self) -> Any:
        """
        Property to get the tokenizer that is used by this model
        """
        return self[0].tokenizer

    @tokenizer.setter
    def tokenizer(self, value) -> None:
        """
        Property to set the tokenizer that should be used by this model
        """
        try:
            self[0].tokenizer = value
        except AttributeError:
            raise AttributeError(
                f"The first module ({type(self[0]).__name__}) does not have a 'tokenizer' attribute."
            ) from None

    @property
    def processor(self) -> Any:
        """
        Property to get the processor that is used by this model
        """
        return self[0].processor

    @property
    def max_seq_length(self) -> int | None:
        """
        Returns the maximal input sequence length for the model. Longer inputs will be truncated.

        Returns:
            Optional[int]: The maximal input sequence length, or None if not defined.
        """
        return getattr(self[0], "max_seq_length", None)

    @max_seq_length.setter
    def max_seq_length(self, value) -> None:
        """
        Property to set the maximal input sequence length for the model. Longer inputs will be truncated.
        """
        self[0].max_seq_length = value

    @property
    def transformers_model(self) -> PreTrainedModel | None:
        """
        Property to get the underlying transformers PreTrainedModel instance, if it exists.
        Note that it's possible for a model to have multiple underlying transformers models, but this property
        will return the first one it finds in the module hierarchy.

        .. note::

            This property can also return e.g. ORTModelForFeatureExtraction or OVModelForFeatureExtraction instances
            from the optimum-intel and optimum-onnx libraries, if the model is loaded using ``backend="onnx"`` or
            ``backend="openvino"``.

        Returns:
            PreTrainedModel or None: The underlying transformers model or None if not found.
        """
        for module in self.modules():
            # The Transformer check allows for returning underlying models with backend="onnx" or "openvino"
            if isinstance(module, Transformer):
                return module.model
            if isinstance(module, PreTrainedModel):
                return module
        return None

    @property
    def config(self) -> PretrainedConfig | None:
        """The transformers ``PretrainedConfig`` of the underlying model.

        Several integrations (most notably Deepspeed and ``transformers.Trainer``) read
        ``model.config.hidden_size`` directly. Without this delegation those integrations
        crash with ``AttributeError: 'SentenceTransformer' object has no attribute 'config'``
        because :class:`BaseModel` is an ``nn.Sequential`` rather than a ``PreTrainedModel``.

        Returns the config of :attr:`transformers_model`, or ``None`` when no underlying
        transformers model can be located (e.g. a pure StaticEmbedding-only setup).
        """
        underlying = self.transformers_model
        return getattr(underlying, "config", None)

    @config.setter
    def config(self, value: PretrainedConfig) -> None:
        """Sets the config on the underlying transformer model.
        Has no effect if the model has no underlying transformer model.
        """
        underlying = self.transformers_model
        if underlying is not None:
            underlying.config = value

    @property
    def _target_device(self) -> torch.device:
        logger.warning(
            f"`{self.__class__.__name__}._target_device` has been deprecated. Please use `{self.__class__.__name__}.device` instead.",
        )
        return self.device

    @_target_device.setter
    def _target_device(self, device: int | str | torch.device | None = None) -> None:
        logger.warning(
            f"`{self.__class__.__name__}._target_device` has been deprecated. Please use `to(device)` instead.",
        )
        self.to(device)

    @property
    def dtype(self) -> torch.dtype | None:
        """
        `torch.dtype`: The dtype of the module (assuming that all the module parameters have the same dtype).
        """
        try:
            return next(self.parameters()).dtype
        except StopIteration:
            return None

    @property
    def _no_split_modules(self) -> list[str]:
        """
        Return the list of modules that should not be split when using model parallelism.
        """
        return []

    @property
    def _keys_to_ignore_on_save(self) -> list[str]:
        """
        Return the list of keys to ignore when saving the model.
        """
        return []

    def _push_to_hub_usage_tip(self, repo_id: str) -> str:
        """Return a usage tip snippet for the push_to_hub PR description.

        Subclasses can override this to provide model-type-specific example code.
        """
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
```
"""
