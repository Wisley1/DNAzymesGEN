"""Published WGAN-GP checkpoints a campaign is allowed to sample."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# Snapshots retained in the paper: lowest n-gram JSD, except MFE fine-tune,
# where the last iterate won the offline SequenceCraft check.
CHECKPOINTS = {
    "eds": REPO_ROOT / "checkpoints" / "eds" / "model-1400",
    "mfe": REPO_ROOT / "checkpoints" / "mfe" / "model-3000",
    "eds_ft": REPO_ROOT / "checkpoints" / "eds_ft" / "model-999",
    "mfe_ft": REPO_ROOT / "checkpoints" / "mfe_ft" / "model-999",
    "sequence_craft": REPO_ROOT / "checkpoints" / "sequence_craft" / "model-700",
}

DEFAULT_N = 5000
MAX_N = 5000
MIN_LENGTH = 20
MAX_LENGTH = 100
PROBA_THRESHOLD = 0.95
QUANTILE = 0.25

SEQUENCECRAFT_CSV = REPO_ROOT / "Data" / "Sequence_Craft" / "SequenceCraft_dataset.csv"
CLASSIFIER_MODEL = (
    REPO_ROOT / "screening_pipeline" / "classifier_new_version" / "model" / "LGBM_model.pkl"
)
DNABERT_NAME = "zhihan1996/DNABERT-2-117M"

STOP = {
    "stage": "levenshtein_q1",
    "next": "alphafold3_apo_dot_bracket",
    "reason": (
        "Дальше скобочная запись снимается с apo-моделей AlphaFold 3, "
        "затем идут tree edit distance и геометрия комплекса с РНК. "
        "Сервис эти шаги не вызывает."
    ),
}


def resolve_checkpoint(name: str) -> Path:
    """Return the checkpoint prefix for a published run name."""
    try:
        path = CHECKPOINTS[name]
    except KeyError as exc:
        known = ", ".join(CHECKPOINTS)
        raise ValueError(f"Unknown checkpoint {name!r}. Choose one of: {known}.") from exc
    if not Path(str(path) + ".index").is_file():
        raise FileNotFoundError(
            f"Checkpoint file is missing: {path}.index. Pull Git LFS objects before sampling."
        )
    return path
