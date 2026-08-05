"""Model implementations. Importing this package registers every architecture
kind with the spec compiler."""

from foundry.models.common import ModelOutput  # noqa: F401
from foundry.models.baselines import (  # noqa: F401
    MemoryTransformer, SelectiveSSM, TokenMixer, Transformer,
)
from foundry.models.rhsn import RHSN  # noqa: F401
from foundry.models import builders  # noqa: F401  (registration side effect)

__all__ = ["ModelOutput", "RHSN", "Transformer", "SelectiveSSM",
           "MemoryTransformer", "TokenMixer"]
