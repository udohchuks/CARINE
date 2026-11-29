"""Generate deterministic episode sets and write them to a JSONL file."""

from __future__ import annotations

import argparse
from pathlib import Path

from robot_agent.sim.config import resolve_path
from robot_agent.sim.objects import load_catalog
from robot_agent.tasks import packing, tidy
from robot_agent.tasks.episode import write_jsonl

_HELP_EPILOG = (
    "Seed convention: seeds 0-999 are for development; "
    "seeds 10000-10999 are held out for testing."
)


def main(argv: list[str] | None = None) -> None:
    """Generate ``--n`` episodes starting at ``--seed-start`` and save as JSONL."""
    parser = argparse.ArgumentParser(
        description="Generate deterministic task episodes to a JSONL file.",
        epilog=_HELP_EPILOG,
    )
    parser.add_argument(
        "--task",
        required=True,
        choices=("order_packing", "sort_and_tidy"),
        help="Task to generate episodes for.",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=50,
        help="Number of episodes to generate (default: 50).",
    )
    parser.add_argument(
        "--seed-start",
        type=int,
        default=0,
        help="First seed to use (default: 0). Use 0-999 for dev, 10000-10999 for held-out tests.",
    )
    parser.add_argument(
        "--catalog",
        default=None,
        help="Object catalog YAML (default: configs/objects/catalog.yaml).",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Output JSONL path (default: outputs/episodes/<task>_<seed_start>_<n>.jsonl).",
    )
    args = parser.parse_args(argv)

    catalog = load_catalog(args.catalog)
    if args.task == "order_packing":
        task_cfg = packing.load_packing_config()
        episodes = [
            packing.generate(seed, catalog=catalog, task_cfg=task_cfg)
            for seed in range(args.seed_start, args.seed_start + args.n)
        ]
    else:
        task_cfg = tidy.load_tidy_config()
        episodes = [
            tidy.generate(seed, catalog=catalog, task_cfg=task_cfg)
            for seed in range(args.seed_start, args.seed_start + args.n)
        ]

    if args.out is None:
        out_path = resolve_path("outputs/episodes") / f"{args.task}_{args.seed_start}_{args.n}.jsonl"
    else:
        out_path = Path(args.out)

    write_jsonl(out_path, episodes)
    print(f"Wrote {len(episodes)} {args.task} episodes to {out_path}")


if __name__ == "__main__":
    main()
