"""Honest SciFact maximization entry point.

The stages are separate so a test score can never be used to pick the next stage:

    python -m ir.maximize fusion-tune
    python -m ir.maximize fusion-test
    python -m ir.maximize train --model minilm-l12
    python -m ir.maximize test
    python -m ir.analysis

``fusion-tune`` and ``train`` read the train split only. ``fusion-test`` and
``test`` each score a frozen recipe once. The log is ``ir/results/maximize_log.md``.
"""
from __future__ import annotations

import argparse

from ir.max_ce import MODELS, test as ce_test
from ir.max_ce import train as ce_train
from ir.max_fusion import test as fusion_test
from ir.max_fusion import tune as fusion_tune


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("fusion-tune", "fusion-test", "train", "test"))
    parser.add_argument("--model", default="minilm-l12", choices=sorted(MODELS))
    args = parser.parse_args()
    if args.command == "fusion-tune":
        fusion_tune()
    elif args.command == "fusion-test":
        fusion_test()
    elif args.command == "train":
        ce_train(args.model)
    else:
        ce_test()


if __name__ == "__main__":
    main()
