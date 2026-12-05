"""録画を1コマずつ読み、HUDの数値を時系列データ（CSV）として保存する。

使い方:
    python -m sf6drive.extract "録画.mp4" -o out
"""
import argparse
import os
from collections.abc import Callable
from pathlib import Path

import cv2
import pandas as pd

from .hud import measure_frame


def extract(
    video: Path,
    step: int = 1,
    on_progress: Callable[[float], None] | None = None,
) -> pd.DataFrame:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"動画を開けません: {video}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    # 長い録画でも進捗が止まって見えないよう、約0.5%ごとに報告する
    report_every = max(30, total // 200) if total else 60
    rows = []
    idx = 0
    last_report = -report_every
    while True:
        ok = cap.grab()
        if not ok:
            break
        if idx % step == 0:
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            ok, frame = cap.retrieve()
            if not ok:
                break
            row = {"frame": idx, "t": round(t, 3)}
            row.update(measure_frame(frame))
            rows.append(row)
        if on_progress and idx - last_report >= report_every:
            frac = min(1.0, idx / total) if total else 0.0
            on_progress(frac)
            last_report = idx
        idx += 1
    if on_progress:
        on_progress(1.0)
    cap.release()
    return pd.DataFrame(rows)


def _progress_printer(frac: float) -> None:
    """ダッシュボードなどが読み取れるよう、進捗を1行で出す。"""
    print(f"PROGRESS {frac:.4f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("-o", "--out", type=Path, default=Path("out"))
    ap.add_argument("--step", type=int, default=1, help="何コマおきに解析するか")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    on_progress = _progress_printer if os.environ.get("SF6_PROGRESS") == "1" else None
    df = extract(args.video, args.step, on_progress=on_progress)
    path = args.out / f"{args.video.stem}_frames.csv"
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"{len(df)} フレーム -> {path}")


if __name__ == "__main__":
    main()
