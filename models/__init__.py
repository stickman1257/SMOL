import inspect

from .smol     import SMOL
from .stid     import STID
from .gwnet    import GraphWaveNet
from .mtgnn    import MTGNN
from .agcrn    import AGCRN
from .stgcn    import STGCN
from .dcrnn    import DCRNN
from .megacrn  import MegaCRN
from .stmamba  import STMamba
from .pdformer import PDFormer


MODEL_REGISTRY = {
    "smol":     SMOL,
    "stid":     STID,
    "gwnet":    GraphWaveNet,
    "mtgnn":    MTGNN,
    "agcrn":    AGCRN,
    "stgcn":    STGCN,
    "dcrnn":    DCRNN,
    "megacrn":  MegaCRN,
    "stmamba":  STMamba,
    "pdformer": PDFormer,
}


def build_model(name: str, **kwargs):
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{name}'. Available: {list(MODEL_REGISTRY)}")
    cls = MODEL_REGISTRY[name]
    sig = inspect.signature(cls.__init__)
    valid_keys = set(sig.parameters) - {"self"}
    has_var_keyword = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    if not has_var_keyword:
        filtered = {k: v for k, v in kwargs.items() if k in valid_keys}
        dropped = set(kwargs) - set(filtered)
        if dropped:
            print(f"  [build_model] {name}: ignoring unsupported kwargs {dropped}")
        kwargs = filtered
    return cls(**kwargs)
