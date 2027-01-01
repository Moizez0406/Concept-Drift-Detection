"""Generate a reproducible abrupt-stream diagnostic without detector inputs leaking metadata."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import __version__ as pillow_version

from unsupervised.plotting import save_stream_plot
from unsupervised.stream import load_unsupervised_generator


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n", type=int, default=5000)
    parser.add_argument("--drift-at", type=int, default=2500)
    parser.add_argument("--output", type=Path, default=Path("unsupervised/outputs/abrupt_stream.png"))
    args = parser.parse_args()

    make_stream_unsup = load_unsupervised_generator()
    X, t, mu, p = make_stream_unsup(
        "abrupt", n=args.n, drift_at=args.drift_at, seed=args.seed
    )
    if X.shape != (args.n, 2) or any(len(item) != args.n for item in (t, mu, p)):
        raise ValueError("make_stream_unsup returned arrays that violate its documented contract")
    save_stream_plot(X, args.drift_at, args.output)
    print(f"Saved {args.output} ({X.shape[0]} samples, 2 features, seed={args.seed}).")
    print(f"Plot dependency: Pillow {pillow_version}; detector input contract: X only.")


if __name__ == "__main__":
    main()
