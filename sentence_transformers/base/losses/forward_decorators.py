from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

_LOSS_DECORATORS_DISABLED: ContextVar[bool] = ContextVar("loss_decorators_disabled", default=False)


def are_loss_decorators_disabled() -> bool:
    """Return True when auxiliary forwards should bypass loss-modifier forward decorators."""
    return _LOSS_DECORATORS_DISABLED.get()


@contextmanager
def loss_decorators_disabled() -> Iterator[None]:
    """Bypass forward decorators installed by wrapper losses such as MatryoshkaLoss and AdaptiveLayerLoss."""
    token = _LOSS_DECORATORS_DISABLED.set(True)
    try:
        yield
    finally:
        _LOSS_DECORATORS_DISABLED.reset(token)
