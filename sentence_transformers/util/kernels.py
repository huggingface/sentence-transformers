"""Helpers for configuring optional kernels."""

from __future__ import annotations

import inspect
import os
from contextlib import nullcontext

import torch
from huggingface_hub import constants
from packaging.version import Version
from torch import nn
from transformers import KernelConfig
from transformers import __version__ as transformers_version
from transformers.utils import is_kernels_available, logging
from transformers.utils.import_utils import is_env_variable_true

from sentence_transformers.util.file_io import httpx

if is_kernels_available():
    from transformers.integrations.hub_kernels import use_kernel_forward_from_hub
else:

    def use_kernel_forward_from_hub(name):
        return lambda module: module


logger = logging.get_logger(__name__)
_DEFAULT_KERNELS = Version(transformers_version) >= Version("5.25.0")
_SUPPORTS_DEVICE_MAPPINGS = "device" in inspect.signature(KernelConfig.create_compatible_mapping).parameters
_TRUSTED_KERNEL_REPOS = [
    "sentence-transformers/late-interaction-kernels",
    "sentence-transformers/ward-clustering",
]


def _validate_kernel_config(config: KernelConfig) -> None:
    if not isinstance(config, KernelConfig):
        raise TypeError("kernel_config must be a transformers.KernelConfig")
    if not _SUPPORTS_DEVICE_MAPPINGS:
        for entry in config.kernel_mapping.values():
            providers = entry.values() if isinstance(entry, dict) else (entry,)
            if any(isinstance(provider, (str, tuple)) for provider in providers):
                raise ValueError(
                    "Custom kernel repositories require per-device mappings. "
                    "Upgrade Transformers to a version that includes huggingface/transformers#52135."
                )


def _resolve_use_kernels(use_kernels: bool | None, kernel_config: KernelConfig | None = None) -> bool:
    if "USE_HUB_KERNELS" in os.environ and not is_env_variable_true("USE_HUB_KERNELS"):
        return False
    if kernel_config is not None:
        _validate_kernel_config(kernel_config)
        return True
    return use_kernels if use_kernels is not None else _DEFAULT_KERNELS and is_kernels_available()


def _configure_kernel(
    kernel_layers: list[nn.Module],
    config: KernelConfig | None,
    device: torch.device,
    *,
    default_kernel_mapping: dict[str, dict[str, tuple[str, dict]]],
    training: bool = False,
) -> None:
    """Kernelize the supplied kernel-aware layers in place."""
    if config is None:
        config = KernelConfig()
    if not _resolve_use_kernels(True, config):
        return
    if not is_kernels_available():
        raise ImportError('Install compatible kernel support with pip install "sentence-transformers[kernels]"')

    from kernels import Mode
    from transformers.integrations.hub_kernels import kernelize
    from transformers.utils.import_utils import get_device_type

    target_names = {layer.kernel_layer_name for layer in kernel_layers}
    unknown_targets = config.kernel_mapping.keys() - target_names
    if unknown_targets:
        raise ValueError(f"Unknown kernel targets: {sorted(unknown_targets)}. Available: {sorted(target_names)}")

    mode = Mode.TRAINING if training else Mode.INFERENCE
    selected = KernelConfig(
        dict(config.kernel_mapping), use_local_kernel=config.use_local_kernel, inherit_mapping=False
    )
    if config.inherit_mapping and not config.use_local_kernel:
        device_type = get_device_type(device)
        for target, providers in default_kernel_mapping.items():
            if target in selected.kernel_mapping or device_type not in providers:
                continue

            repo_layer, metadata = providers[device_type]
            repo_id, layer_name = repo_layer.split(":")
            selected.update_kernel(
                repo_id=repo_id,
                registered_name=target,
                layer_name=layer_name,
                device=device_type,
                mode=mode,
                trust_remote_code=_TRUSTED_KERNEL_REPOS,
                **metadata,
            )

    # Parameterless layers need an explicit device for Transformers' kernel loader.
    view = nn.ModuleList(kernel_layers)
    view.device = device
    view.train(training)
    view.kernel_config = selected

    with torch.cuda.device(device) if device.type == "cuda" else nullcontext():
        try:
            kernelize(view, mode=mode)
        except (httpx.HTTPError, ValueError) as exc:
            if not (isinstance(exc, httpx.HTTPError) or constants.HF_HUB_OFFLINE):
                raise
            logger.warning_once(f"Could not load kernels for {sorted(target_names)}, falling back to PyTorch: {exc}")
            # A provider may have patched one layer before the next one failed.
            view.kernel_config = KernelConfig({target: {} for target in target_names}, inherit_mapping=False)
            kernelize(view, mode=mode)
