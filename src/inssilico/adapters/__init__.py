from .base import Designer, Folder, Scorer
from .mock import MockDesigner, MockFolder, MockScorer

__all__ = [
    "Designer", "Folder", "Scorer",
    "MockDesigner", "MockFolder", "MockScorer",
]


def __getattr__(name):
    # Heavy adapters are imported lazily so `core` tests never pull in torch.
    if name == "ProteinMPNNDesigner":
        from .mpnn import ProteinMPNNDesigner
        return ProteinMPNNDesigner
    if name == "ESMFold2Folder":
        from .esmfold2 import ESMFold2Folder
        return ESMFold2Folder
    if name in {"IpsaeScorer", "ProdigyScorer", "CompositeScorer"}:
        from . import scorers
        return getattr(scorers, name)
    raise AttributeError(name)
