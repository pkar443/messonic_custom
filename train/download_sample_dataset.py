#!/usr/bin/env python3
"""Download the sample lemon parquet for the demo fine-tuning script."""

import argparse
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fetch the sample Meissonic lemon parquet and store it at the requested location."
        )
    )
    parser.add_argument(
        "--target",
        type=Path,
        default=Path("train/sample_data/0000.parquet"),
        help="Where to copy the parquet after downloading (defaults inside the repo).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Optional custom Hugging Face cache directory (useful when the repo drive is small).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite the target file if it already exists.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    cache_dir = str(args.cache_dir) if args.cache_dir is not None else None
    downloaded_path = Path(
        hf_hub_download(
            repo_id="MeissonFlow/lemon",
            filename="0000.parquet",
            repo_type="dataset",
            cache_dir=cache_dir,
        )
    )

    target_path = args.target.expanduser().resolve()
    target_path.parent.mkdir(parents=True, exist_ok=True)

    if target_path.exists() and not args.overwrite:
        print(f"Sample parquet already exists at {target_path}. Use --overwrite to refresh it.")
    elif downloaded_path.resolve() == target_path:
        print(f"Sample parquet cached at {target_path}.")
    else:
        shutil.copy(downloaded_path, target_path)
        print(f"Sample parquet copied to {target_path}.")

    env_hint = f"export MEISSONIC_SAMPLE_DATASET=\"{target_path}\""
    windows_hint = f"set MEISSONIC_SAMPLE_DATASET={target_path}"

    print("\nSet the MEISSONIC_SAMPLE_DATASET environment variable before running train.sh:")
    print(f"  {env_hint}")
    print(f"  {windows_hint}")


if __name__ == "__main__":
    main()
