"""Sample a WGAN-GP checkpoint until ``n`` sequences pass the length gate.

The gate matches the paper: keep strings with ``20 <= length < 100``. Padding
backticks are removed. The ``unk`` token is left in the string, same as
``improved_wgan_training/generate_sequences.py``. MFE is not computed.
"""

import sys

import numpy as np

from inference.checkpoints import MAX_LENGTH, MIN_LENGTH, REPO_ROOT

WGAN_DIR = REPO_ROOT / "improved_wgan_training"
INV_CHARMAP = ["unk", "`", "A", "T", "C", "G"]
SEQ_LEN = 100
DIM = 512
VOCAB = 6


def _decode(sample: np.ndarray) -> str:
    return "".join(INV_CHARMAP[int(index)] for index in sample).replace("`", "")


def _passes_length(sequence: str) -> bool:
    length = len(sequence)
    return MIN_LENGTH <= length < MAX_LENGTH


def generate_cores(checkpoint, n: int, seed: int, batch_size: int = 64) -> tuple[list[str], int]:
    """Return ``(accepted sequences, number of raw samples drawn)``.

    TensorFlow eager mode is disabled in this process. Call once per process.
    """
    import tensorflow as tf
    from tensorflow.compat import v1 as tfv1

    tfv1.disable_eager_execution()
    tfv1.set_random_seed(seed)
    np.random.seed(seed)

    sys.path.insert(0, str(WGAN_DIR))
    from gan_language import build_generator  # noqa: E402

    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

    fake_inputs = build_generator(batch_size, SEQ_LEN, DIM, VOCAB)
    session_config = tfv1.ConfigProto(allow_soft_placement=True)
    session_config.gpu_options.allow_growth = True

    accepted: list[str] = []
    drawn = 0
    # A broken checkpoint should fail instead of sampling forever.
    draw_limit = max(n * 40, batch_size)

    with tfv1.Session(config=session_config) as session:
        saver = tfv1.train.Saver()
        saver.restore(session, str(checkpoint))
        while len(accepted) < n:
            if drawn >= draw_limit:
                raise RuntimeError(
                    f"Length gate kept {len(accepted)} of {drawn} samples, "
                    f"short of the requested {n}."
                )
            samples = session.run(fake_inputs)
            tokens = np.argmax(samples, axis=2)
            drawn += int(tokens.shape[0])
            for sample in tokens:
                if len(accepted) >= n:
                    break
                sequence = _decode(sample)
                if _passes_length(sequence):
                    accepted.append(sequence)

    return accepted, drawn
