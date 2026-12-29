"""
Sharded batch launcher delegating to cli_batch.py (replaces hardcoded macOS batch script).

Example:
  python run_batch.py 1 --input-dir D:/keirin_raw --output-dir D:/keirin_out --total-batches 8
"""

import argparse
import sys
import cli_batch


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a numbered shard of Keirin batch video processing")
    parser.add_argument("batch_num", type=int, help="1-indexed batch shard number (e.g. 1..8)")
    parser.add_argument("--input-dir", required=True, help="Directory containing source videos")
    parser.add_argument("--output-dir", required=True, help="Directory for rendered output videos")
    parser.add_argument("--total-batches", type=int, default=8, help="Total number of shards (default: 8)")
    parser.add_argument("--resume-manifest", default="batch_manifest.jsonl", help="Resume manifest JSONL path")
    parser.add_argument("--preset", default="A", choices=["A", "B", "G"])
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    args = parser.parse_args()

    if args.batch_num < 1 or args.batch_num > args.total_batches:
        print(f"Error: batch_num must be between 1 and {args.total_batches}", file=sys.stderr)
        return 1

    return cli_batch.main([
        "--input-dir", args.input_dir,
        "--output-dir", args.output_dir,
        "--shard", f"{args.batch_num}/{args.total_batches}",
        "--resume-manifest", args.resume_manifest,
        "--preset", args.preset,
        "--device", args.device,
    ])


if __name__ == "__main__":
    sys.exit(main())
