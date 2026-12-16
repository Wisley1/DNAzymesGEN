"""DNABERT-2 embeddings and the published LightGBM activity gate."""

import os
import sys

from inference.checkpoints import CLASSIFIER_MODEL, DNABERT_NAME, PROBA_THRESHOLD, REPO_ROOT

CLASSIFIER_DIR = REPO_ROOT / "screening_pipeline" / "classifier_new_version"


def _allow_pytorch_attention() -> None:
    """Let DNABERT-2 import on a machine that has no Triton wheel.

    The published checkpoint uses PyTorch attention whenever dropout is non-zero.
    ``classifier_utils.initialize_model`` sets that dropout. Triton is only an
    optional kernel, and macOS does not ship a Triton build. Transformers still
    refuses to load the remote module unless ``import triton`` succeeds.

    Call this only after ``import torch``. Torch treats an already-imported
    ``triton`` as a real install and then reads ``triton.language.dtype``.
    ``import triton.language`` still fails, the model's own try/except drops
    the kernel, and scoring stays on PyTorch.
    """
    import importlib.util
    import types

    if "triton" in sys.modules:
        return
    try:
        found = importlib.util.find_spec("triton") is not None
    except ValueError:
        return
    if found:
        return
    stub = types.ModuleType("triton")
    stub.__path__ = []
    sys.modules["triton"] = stub


def _restore_pad_token_id() -> None:
    """DNABERT-2 was saved with transformers 4.28.

    That release set ``pad_token_id`` to None when the field was absent from
    ``config.json``. Transformers 5 drops the attribute instead, and the remote
    embedding layer reads it during construction. None matches the 4.28 default,
    so the pad row is a normal vector, as it was when the LightGBM model was fit.
    """
    from transformers.configuration_utils import PretrainedConfig

    if getattr(PretrainedConfig.__init__, "_dnabert_pad", False):
        return
    original = PretrainedConfig.__init__

    def _init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        if not hasattr(self, "pad_token_id"):
            self.pad_token_id = kwargs.get("pad_token_id")

    _init._dnabert_pad = True
    PretrainedConfig.__init__ = _init


def score_sequences(sequences: list[str], batch_size: int = 32) -> list[dict]:
    """Return one row per sequence with ``probability`` and ``passed`` at 0.95."""
    if not sequences:
        return []
    if not CLASSIFIER_MODEL.is_file():
        raise FileNotFoundError(f"LightGBM file is missing: {CLASSIFIER_MODEL}")

    sys.path.insert(0, str(CLASSIFIER_DIR))
    from classifier_utils import (  # noqa: E402
        build_final_dataframe,
        embed_sequences,
        initialize_model,
        load_model,
    )
    from constants import selected_features  # noqa: E402

    # After torch has decided Triton is absent. A stub before that import makes
    # torch touch triton.language and crash. from_pretrained still scans imports.
    _allow_pytorch_attention()
    _restore_pad_token_id()
    # transformers starts a non-daemon thread that tries to open a safetensors PR
    # for this checkpoint. That thread keeps the campaign process from exiting.
    os.environ["DISABLE_SAFETENSORS_CONVERSION"] = "true"
    model, tokenizer, device = initialize_model(DNABERT_NAME)
    embedded = embed_sequences(sequences, model, tokenizer, device, batch_size=batch_size)
    frame = build_final_dataframe(embedded)
    import warnings

    warnings.filterwarnings(
        "ignore",
        message="Trying to unpickle estimator",
        category=UserWarning,
    )
    classifier = load_model(str(CLASSIFIER_MODEL))
    probabilities = classifier.predict_proba(frame[selected_features])[:, 1]

    rows = []
    for sequence, probability in zip(
        frame["sequence"].tolist(), probabilities.tolist(), strict=True
    ):
        probability = float(probability)
        rows.append(
            {
                "sequence": sequence,
                "probability": probability,
                "passed": probability >= PROBA_THRESHOLD,
            }
        )
    return rows
