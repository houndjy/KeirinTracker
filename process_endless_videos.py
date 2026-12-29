"""
Process all videos in a folder sequentially with resume support via cli_batch.py.

Example:
  python process_endless_videos.py --input-dir D:/keirin_endless --output-dir D:/keirin_out
"""

import argparse
import sys
import cli_batch


def main() -> int:
    parser = argparse.ArgumentParser(description="Process all Keirin videos in a directory with resume manifest")
    parser.add_argument("--input-dir", required=True, help="Directory containing source videos")
    parser.add_argument("--output-dir", required=True, help="Directory for rendered output videos")
    parser.add_argument("--resume-manifest", default="endless_manifest.jsonl", help="Resume manifest JSONL path")
    parser.add_argument("--preset", default="A", choices=["A", "B", "G"])
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    args = parser.parse_args()

    return cli_batch.main([
        "--input-dir", args.input_dir,
        "--output-dir", args.output_dir,
        "--resume-manifest", args.resume_manifest,
        "--preset", args.preset,
        "--device", args.device,
    ])


if __name__ == "__main__":
    sys.exit(main())
