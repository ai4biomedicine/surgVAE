"""Read the original surgVAE whole-model pickles on CPU, including CUDA saves."""

import io
import pickle
from collections import OrderedDict
from pathlib import Path

import torch
from torch import nn

import model


# Figshare 10.6084/m9.figshare.26213066.v2, in fold order.
FIGSHARE_IDS = (47514932, 47514938, 47514929, 47514926, 47514935)


def published_checkpoint(fold):
    """Download the requested fold once, then reuse the local file."""
    path = Path("checkpoints") / f"model_fold{fold}.pickle"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://ndownloader.figshare.com/files/{FIGSHARE_IDS[fold]}"
        print(f"Downloading fold {fold} from Figshare to {path} (~870 MiB)...")
        torch.hub.download_url_to_file(url, str(path))
    return path


def _cpu_storage(data):
    return torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)


# The Figshare files predate the rename from proposed_vae_model.py to model.py.
# Resolve only the globals used in the model, without patching sys.modules or torch.
_CLASSES = (
    model.VAE_attention,
    model.Encoder,
    model.AttentionBlock,
    model.feature_encoder_1d,
    nn.Linear,
    nn.modules.linear.NonDynamicallyQuantizableLinear,
    nn.BatchNorm1d,
    nn.MultiheadAttention,
    nn.LayerNorm,
    nn.Sequential,
    nn.ReLU,
    nn.ModuleList,
    nn.Dropout,
    OrderedDict,
    torch._utils._rebuild_parameter,
    torch._utils._rebuild_tensor_v2,
)
_GLOBALS = {(cls.__module__, cls.__name__): cls for cls in _CLASSES}
_GLOBALS["torch.storage", "_load_from_bytes"] = _cpu_storage


class _ModelUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "proposed_vae_model":
            module = "model"
        try:
            return _GLOBALS[module, name]
        except KeyError:
            raise pickle.UnpicklingError(f"Unexpected checkpoint global: {module}.{name}") from None


def load_model(path):
    """Load a trusted Figshare or train.py checkpoint in evaluation mode."""
    with Path(path).open("rb") as f:
        net = _ModelUnpickler(f).load()
    if not isinstance(net, model.VAE_attention):
        raise ValueError("Expected a surgVAE model pickle.")
    return net.eval()
