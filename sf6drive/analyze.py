"""録画1本（またはフォルダ内の全録画）を解析し、ラウンド集計・イベント一覧・グラフを出力する。

使い方:
    python -m sf6drive.analyze "録画.mp4"
    python -m sf6drive.analyze 録画フォルダ
自分が 1P/2P のどちらかは画面の「YOU」表示から自動判定する（--me で上書き可）。
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from .events import summarize
from .extract import _progress_printer, extract
from .plot import plot

VIDEO_EXTS = {".mp4", ".mkv", ".mov"}
ROUND_STATS = [
    "avg_drive", "low_drive_ratio", "burnout_ratio", "burnouts",
    "burnout_recovered", "burnout_stunned", "burnout_forced", "spent_bars", "big_spends",
]
# CPUデコードは全体で頭打ちになるため（7950X3Dで約4本以上は速くならない）、並列数は控えめにする
CORES_PER_JOB = 8


def default_jobs() -> int:
    return max(1, (os.cpu_count() or 1) // CORES_PER_JOB)


def detect_me(df: pd.DataFrame) -> str | None:
    if "p1_you" not in df.columns:
        return None
    d = df[df["hud"]]
    s1, s2 = d["p1_you"].median(), d["p2_you"].median()
    if max(s1, s2) < 0.05:
        return None
    return "p1" if s1 > s2 else "p2"


def to_my_view(rounds: pd.DataFrame, me: str) -> pd.DataFrame:
    opp = "p2" if me == "p1" else "p1"
    out = rounds[["video", "round", "video_start", "length_s"]].copy()
    out.insert(2, "me", me)
    out["i_won"] = rounds["winner"] == me
    for k in ROUND_STATS:
        out[f"my_{k}"] = rounds[f"{me}_{k}"]
    for k in ROUND_STATS:
        out[f"opp_{k}"] = rounds[f"{opp}_{k}"]
    return out


def analyze_one(video: Path, out: Path, me: str | None, reuse: bool) -> pd.DataFrame | None:
    out.mkdir(parents=True, exist_ok=True)
    frames_csv = out / f"{video.stem}_frames.csv"
    df = pd.read_csv(frames_csv) if reuse and frames_csv.exists() else None
    if df is None or "p1_stun" not in df.columns:
        on_progress = _progress_printer if os.environ.get("SF6_PROGRESS") == "1" else None
        df = extract(video, on_progress=on_progress)
        df.to_csv(frames_csv, index=False, encoding="utf-8-sig")

    me = me or detect_me(df)
    d, rounds, bo, drops = summarize(df)
    if rounds.empty:
        print(f"== {video.name}  対戦が見つかりませんでした")
        return None
    rounds.insert(0, "video", video.name)
    if me and len(bo):
        bo.insert(0, "who", bo["side"].map(lambda s: "me" if s == me else "opp"))
    rounds.to_csv(out / f"{video.stem}_rounds.csv", index=False, encoding="utf-8-sig")
    bo.to_csv(out / f"{video.stem}_burnouts.csv", index=False, encoding="utf-8-sig")
    drops.to_csv(out / f"{video.stem}_spends.csv", index=False, encoding="utf-8-sig")
    plot(d, out / f"{video.stem}_rounds.png", f"{video.stem} (me={me})")

    print(f"== {video.name}  自分={me or '不明'}")
    if not me:
        return None
    view = to_my_view(rounds, me)
    print(view[["round", "i_won", "my_avg_drive", "my_low_drive_ratio", "my_burnouts",
                "opp_avg_drive", "opp_burnouts"]].to_string(index=False))
    if len(bo):
        print(bo[["who", "round", "video_time", "duration_s", "pre_drive_1s", "end_recovery", "outcome",
                  "stun_video_time"]]
              .to_string(index=False))
    return view


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("path", type=Path, help="録画ファイルまたはフォルダ")
    ap.add_argument("-o", "--out", type=Path, default=Path("out"))
    ap.add_argument("--me", choices=["p1", "p2"], help="自分の側を手動指定する")
    ap.add_argument("--reuse", action="store_true", help="抽出済みの _frames.csv があれば再利用する")
    ap.add_argument("--jobs", type=int, default=default_jobs(), help="同時に解析する録画の本数")
    args = ap.parse_args()

    if args.path.is_dir():
        videos = sorted(p for p in args.path.iterdir() if p.suffix.lower() in VIDEO_EXTS)
    else:
        videos = [args.path]
    n = len(videos)
    with ProcessPoolExecutor(max_workers=max(1, min(args.jobs, n))) as pool:
        results = pool.map(analyze_one, videos, [args.out] * n, [args.me] * n, [args.reuse] * n)
        views = [v for v in results if v is not None]
    if len(views) > 1:
        all_rounds = pd.concat(views, ignore_index=True)
        all_rounds.to_csv(args.out / "all_rounds.csv", index=False, encoding="utf-8-sig")
        print(f"\n全 {len(all_rounds)} ラウンド -> {args.out / 'all_rounds.csv'}")


if __name__ == "__main__":
    main()
