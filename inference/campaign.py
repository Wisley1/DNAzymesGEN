"""One inference campaign, shared by the CLI and the HTTP worker."""

import time

from inference.checkpoints import (
    DEFAULT_N,
    MAX_LENGTH,
    MIN_LENGTH,
    PROBA_THRESHOLD,
    QUANTILE,
    STOP,
    resolve_checkpoint,
)
from inference.levenshtein_q1 import first_quartile, load_sequencecraft


def run_campaign(checkpoint: str, n: int = DEFAULT_N, seed: int = 1) -> dict:
    """Generate, score, and keep the first Levenshtein quartile.

    The process exits this function before any AlphaFold 3 step. TensorFlow is
    released before DNABERT is loaded.
    """
    if n < 1 or n > 5000:
        raise ValueError("n must be from 1 to 5000")
    if seed < 0:
        raise ValueError("seed must be >= 0")

    checkpoint_path = resolve_checkpoint(checkpoint)
    started = time.perf_counter()

    from inference.generate import generate_cores

    generated_at = time.perf_counter()
    sequences, drawn = generate_cores(checkpoint_path, n=n, seed=seed)
    generate_sec = time.perf_counter() - generated_at

    from inference.classify import score_sequences

    classified_at = time.perf_counter()
    scored = score_sequences(sequences)
    classify_sec = time.perf_counter() - classified_at
    passed = [row for row in scored if row["passed"]]

    ranked_at = time.perf_counter()
    references = load_sequencecraft()
    kept, cutoff = first_quartile(passed, references)
    rank_sec = time.perf_counter() - ranked_at

    survivors = [
        {
            "sequence": row["sequence"],
            "probability": row["probability"],
            "levenshtein_min": row["levenshtein_min"],
            "nearest_sequencecraft": row["nearest_sequencecraft"],
        }
        for row in kept
    ]
    return {
        "checkpoint": checkpoint,
        "checkpoint_path": str(checkpoint_path),
        "n_requested": n,
        "seed": seed,
        "counts": {
            "sampled": drawn,
            "generated": len(sequences),
            "after_classifier": len(passed),
            "after_levenshtein_q1": len(survivors),
        },
        "thresholds": {
            "min_length": MIN_LENGTH,
            "max_length_exclusive": MAX_LENGTH,
            "probability": PROBA_THRESHOLD,
            "quantile": QUANTILE,
            "levenshtein_cutoff": cutoff,
            "sequencecraft_cores": len(references),
        },
        "elapsed_sec": {
            "generate": round(generate_sec, 3),
            "classify": round(classify_sec, 3),
            "levenshtein": round(rank_sec, 3),
            "total": round(time.perf_counter() - started, 3),
        },
        "sequences": survivors,
        "stop": STOP,
    }
