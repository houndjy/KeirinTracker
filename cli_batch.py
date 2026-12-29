"""
Unified headless batch video processor for KeirinTracker.
- Reuses YOLO model in-process across videos (CUDA FP16 / MPS / CPU)
- Shares KeirinTrackerCore + Al Jazeera Senior Broadcast Renderer with the live app
- Supports case-insensitive glob patterns, sharding (--shard 1/8), and JSONL resume manifest
- Exits non-zero if any video fails (never swallows errors silently)
"""

import argparse
from datetime import datetime
import fnmatch
import gc
import json
import os
from pathlib import Path
import sys
import time

# Import AI stack before PyQt6 on Windows (WinError 1114 guard)
from ultralytics import YOLO  # type: ignore
import cv2  # type: ignore
import torch  # type: ignore

from PyQt6.QtWidgets import QApplication  # type: ignore

from race_data import PLAYER_CLASS_IDS, RaceLineupManager
from renderer import Renderer
from tracking import (
    BASE_DIR,
    KeirinTrackerCore,
    fp16_predict_kwargs,
    process_team_data,
    select_inference_device,
    validate_model_schema,
)


def discover_videos(input_dir: Path, patterns: list[str], recursive: bool = False) -> list[Path]:
    if not input_dir.exists() or not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    iterator = input_dir.rglob("*") if recursive else input_dir.iterdir()
    found = []
    lower_patterns = [p.strip().lower() for p in patterns if p.strip()]
    for p in iterator:
        if not p.is_file():
            continue
        if p.name.startswith("._"):
            continue
        lname = p.name.lower()
        if any(fnmatch.fnmatch(lname, pat) for pat in lower_patterns):
            found.append(p)
    found.sort()
    return found


def load_completed_from_manifest(manifest_path: Path) -> set[str]:
    done = set()
    if not manifest_path.exists():
        return done
    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if rec.get("status") == "ok" and rec.get("input"):
                    done.add(str(Path(rec["input"]).resolve()))
            except Exception:
                continue
    return done


def append_manifest(manifest_path: Path, record: dict):
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def apply_shard(videos: list[Path], shard_spec: str) -> list[Path]:
    if not shard_spec:
        return videos
    parts = shard_spec.split("/")
    if len(parts) != 2:
        raise ValueError(f"Invalid --shard '{shard_spec}', expected format like 1/8")
    idx, total = int(parts[0]), int(parts[1])
    if idx < 1 or total < 1 or idx > total:
        raise ValueError(f"Invalid --shard range: {idx}/{total}")
    return [v for i, v in enumerate(videos) if (i % total) == (idx - 1)]


def build_default_players(lineup_json: str | None) -> dict:
    if lineup_json:
        mgr = RaceLineupManager()
        race = mgr.load_from_json(lineup_json)
        if race and race.get("players"):
            return race["players"]
    return {
        cid: {"text1": f"{cid.split('_')[0]}번", "text2": "", "team_name": "개인"}
        for cid in PLAYER_CLASS_IDS
    }


def process_single_video(
    video_path: Path,
    output_path: Path,
    model,
    device: str,
    use_half: bool,
    players: dict,
    preset: str,
    conf_thresh: float,
    stabilize_strong: bool,
) -> dict:
    t0 = time.perf_counter()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open input video: {video_path}")

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1.0 or fps > 120.0:
        fps = 30.0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, float(fps), (w, h))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Failed to open VideoWriter: {output_path}")

    cfg = {
        "players": players,
        "player_team_data": process_team_data(players),
        "design_variant": preset,
    }
    ui_state = {
        "design_variant": preset,
        "show_team_lines": True,
        "show_overlays": True,
        "skyline_rail": False,
        "stabilize_strong": stabilize_strong,
        "focused_num": None,
        "muted_nums": set(),
        "bg_mode": "video",
    }

    core = KeirinTrackerCore(conf_thresh=conf_thresh)
    renderer = Renderer(cfg)

    frame_count = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            frame_count += 1
            results = model.predict(
                frame,
                conf=conf_thresh,
                iou=0.63,
                verbose=False,
                device=device,
                **fp16_predict_kwargs(use_half),
            )
            res = core.process_detections(
                frame, results, model.names, players, frame_count / fps, check_cut=True
            )
            if res["scene_cut"]:
                renderer.reset_smoothing()
            renderer.update_layout(w, h, res["bboxes"], ui_state, advance_time=True)
            out_bgr = renderer.render_to_cv_frame(
                frame, res["bboxes"], res["opacities"], ui_state
            )
            writer.write(out_bgr)
    finally:
        cap.release()
        writer.release()

    elapsed = time.perf_counter() - t0
    return {
        "frames": frame_count,
        "fps_out": float(fps),
        "elapsed_sec": round(elapsed, 2),
        "proc_fps": round(frame_count / max(1e-3, elapsed), 2),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="KeirinTracker Headless Batch Video Processor")
    parser.add_argument("--input-dir", required=True, help="Directory containing source videos")
    parser.add_argument("--output-dir", required=True, help="Directory to write rendered MP4s")
    parser.add_argument("--pattern", default="*.mp4,*.mxf,*.mov,*.mkv", help="Comma-separated glob patterns (case-insensitive)")
    parser.add_argument("--recursive", action="store_true", help="Search subdirectories recursively")
    default_model = BASE_DIR / "keirin_model_yolo11m_v13.pt"
    if not default_model.exists():
        default_model = BASE_DIR / "keirin_model_v13.pt"
    parser.add_argument("--model", default=str(default_model), help="Path to YOLO .pt/.engine weights")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"], help="Inference device")
    parser.add_argument("--conf", type=float, default=0.22, help="YOLO confidence threshold")
    parser.add_argument("--preset", default="A", choices=["A", "B"], help="Broadcast overlay preset")
    parser.add_argument("--lineup-json", default=None, help="Optional race lineup JSON path")
    parser.add_argument("--shard", default="", help="Optional shard slice, e.g. 1/8")
    parser.add_argument("--resume-manifest", default="", help="Optional JSONL manifest path to skip completed videos")
    parser.add_argument("--standard-smooth", action="store_true", help="Use standard smoothing instead of strong broadcast stabilization")
    parser.add_argument("--dry-run", action="store_true", help="List matched videos without processing")
    args = parser.parse_args(argv)

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    patterns = [p.strip() for p in args.pattern.split(",") if p.strip()]
    videos = discover_videos(input_dir, patterns, recursive=args.recursive)
    videos = apply_shard(videos, args.shard)

    if not videos:
        print(f"[cli_batch] No videos matched in {input_dir} (patterns={patterns}, shard='{args.shard}')", file=sys.stderr)
        return 1

    manifest_path = Path(args.resume_manifest) if args.resume_manifest else None
    completed = load_completed_from_manifest(manifest_path) if manifest_path else set()
    pending = [v for v in videos if str(v.resolve()) not in completed]

    print(f"[cli_batch] Matched {len(videos)} videos ({len(completed)} already done, {len(pending)} pending)")
    if args.dry_run:
        for idx, v in enumerate(pending, 1):
            print(f"  [{idx}/{len(pending)}] {v}")
        return 0

    if not pending:
        print("[cli_batch] Nothing left to process.")
        return 0

    # Ensure Qt application exists for QFont/QPainter rendering
    os.environ.setdefault("QT_QPA_PLATFORM", "windows" if sys.platform == "win32" else "offscreen")
    _app = QApplication.instance() or QApplication(sys.argv[:1])

    device, use_half = select_inference_device(args.device)
    model_path = Path(args.model)
    if not model_path.exists():
        print(f"[cli_batch] Model file not found: {model_path}", file=sys.stderr)
        return 1

    print(f"[cli_batch] Loading model {model_path.name} on {device} (half={use_half})...")
    model = YOLO(str(model_path)).to(device)
    validate_model_schema(model)
    players = build_default_players(args.lineup_json)

    failures = 0
    for idx, vid in enumerate(pending, 1):
        out_file = output_dir / f"{vid.stem}_keirin.mp4"
        print(f"[{idx}/{len(pending)}] Processing {vid.name} -> {out_file.name}")
        try:
            stats = process_single_video(
                video_path=vid,
                output_path=out_file,
                model=model,
                device=device,
                use_half=use_half,
                players=players,
                preset=args.preset,
                conf_thresh=args.conf,
                stabilize_strong=not args.standard_smooth,
            )
            print(f"  OK: {stats['frames']} frames in {stats['elapsed_sec']}s ({stats['proc_fps']} fps)")
            if manifest_path:
                append_manifest(manifest_path, {
                    "ts": datetime.now().isoformat(timespec="seconds"),
                    "status": "ok",
                    "input": str(vid.resolve()),
                    "output": str(out_file.resolve()),
                    **stats,
                })
        except Exception as e:
            failures += 1
            print(f"  FAILED: {vid.name}: {e}", file=sys.stderr)
            if manifest_path:
                append_manifest(manifest_path, {
                    "ts": datetime.now().isoformat(timespec="seconds"),
                    "status": "error",
                    "input": str(vid.resolve()),
                    "error": str(e),
                })
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if failures > 0:
        print(f"[cli_batch] Finished with {failures} failure(s).", file=sys.stderr)
        return 2
    print("[cli_batch] All videos processed successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
