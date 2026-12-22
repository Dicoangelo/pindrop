"""PinDrop (AION-PinDrop): Unified state, contradiction, and discovery engine."""

from .crypto import seal_capsule, verify_capsule
from .engine import PinDropEngine
from .extractors import Pin

__version__ = "1.0.0"

__all__ = [
    "Pin",
    "PinDropEngine",
    "__version__",
    "seal_capsule",
    "verify_capsule",
]
