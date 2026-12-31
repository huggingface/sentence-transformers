from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

_FORWARD_DECORATORS_DISABLED: ContextVar[bool] = ContextVar("forward_decorators_disabled", default=False)


def are_forward_decorators_disabled() -> bool:
    """Return whether wrapper-loss forward decorators are currently bypassed."""
    return _FORWARD_DECORATORS_DISABLED.get()


@contextmanager
def forward_decorators_disabled() -> Iterator[None]:
    """Temporarily bypass wrapper-loss forward decorators (e.g. MatryoshkaLoss, AdaptiveLayerLoss).

    Used when an inner loss runs a guide model that may be the same model (or share modules) as
    the training model, so the guide executes at full depth and full dimensionality without
    polluting wrapper-loss caches or KL-divergence embedding buffers.
    """
    token = _FORWARD_DECORATORS_DISABLED.set(True)
    try:
        yield
    finally:
        _FORWARD_DECORATORS_DISABLED.reset(token)
