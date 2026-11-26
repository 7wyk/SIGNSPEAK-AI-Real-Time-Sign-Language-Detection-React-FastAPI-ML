"""
Pretrained 250-class ASL Transformer (ported from the ASL-translator project).

The architecture, feature ordering and inference parameters in this package are
faithful ports of ``src/live_demo_transformer.py`` from the upstream project so the
shipped checkpoint (``sign_transformer_best.pth``) sees exactly the input it was
trained on. The upstream LICENSE is preserved in LICENSE.ASL-translator.
"""

from .inference import ASLInferenceEngine, get_engine
from .model import SignTransformer, load_model

__all__ = ["ASLInferenceEngine", "get_engine", "SignTransformer", "load_model"]
