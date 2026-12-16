"""Command line for one campaign and for the HTTP service.

Examples:
  python -m inference.cli run --checkpoint eds_ft --n 5000 --seed 1
  python -m inference.cli serve --host 127.0.0.1 --port 8000
"""

import argparse
import json
import sys
from pathlib import Path

from inference.checkpoints import CHECKPOINTS, DEFAULT_N


def _run(args: argparse.Namespace) -> int:
    from inference.campaign import run_campaign

    try:
        result = run_campaign(args.checkpoint, n=args.n, seed=args.seed)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    output_dir = Path(args.output_dir) if args.output_dir else None
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "result.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        _write_csv(output_dir / "quartile.csv", result["sequences"])

    if args.json or output_dir is None:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        counts = result["counts"]
        print(f"checkpoint: {result['checkpoint']}")
        print(
            "counts: sampled={sampled} generated={generated} "
            "classifier={after_classifier} quartile={after_levenshtein_q1}".format(**counts)
        )
        print(f"elapsed_sec: {result['elapsed_sec']['total']}")
        print(f"wrote: {output_dir / 'result.json'}")
    return 0


def _write_csv(path: Path, rows: list[dict]) -> None:
    import csv

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["sequence", "probability", "levenshtein_min", "nearest_sequencecraft"],
        )
        writer.writeheader()
        writer.writerows(rows)


def _serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run(
        "inference.api:app",
        host=args.host,
        port=args.port,
        reload=False,
        factory=False,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="DNAzyme inference campaign")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Generate, classify, and apply the Levenshtein quartile")
    run.add_argument("--checkpoint", required=True, choices=sorted(CHECKPOINTS))
    run.add_argument("--n", type=int, default=DEFAULT_N, help="Length-filtered sequences to keep")
    run.add_argument("--seed", type=int, default=1)
    run.add_argument(
        "--output-dir", default=None, help="Directory for result.json and quartile.csv"
    )
    run.add_argument("--json", action="store_true", help="Print the full JSON result")
    run.set_defaults(func=_run)

    serve = sub.add_parser("serve", help="HTTP API: GET /health and POST /v1/campaigns")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.set_defaults(func=_serve)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
