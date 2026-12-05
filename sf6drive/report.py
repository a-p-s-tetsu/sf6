"""解析済みデータ（out/ の _frames.csv）を読み込み、ダッシュボード用の表にまとめる。"""
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .analyze import VIDEO_EXTS, detect_me, to_my_view
from .events import summarize

VIDEO_PREFIX = "Street Fighter 6"  # Xbox Game Bar はゲーム名をファイル名の先頭に付ける

OUTCOME_LABELS = {
    "kill": "倒し切り",
    "burned_loss": "焼かれ負け",
    "recovered": "自力で凌いだ",
    "stunned": "スタン",
    "forced": "途中復帰（原因不明）",
}


@dataclass
class Report:
    rounds: pd.DataFrame  # 1行=1ラウンド（自分視点）
    burnouts: pd.DataFrame  # 1行=1回のバーンアウト
    spends: pd.DataFrame  # 1行=1回のゲージ消費
    series: dict[str, pd.DataFrame] = field(default_factory=dict)  # 動画名 -> 平滑化済み時系列
    paths: dict[str, Path] = field(default_factory=dict)  # 動画名 -> ファイルの場所
    missing: list[str] = field(default_factory=list)  # 未解析の動画
    no_match: list[str] = field(default_factory=list)  # 解析済みだが対戦が見つからなかった動画


def find_videos(video_dirs: list[Path]) -> dict[str, Path]:
    """複数フォルダから SF6 の録画を探す。同名ファイルは最初に見つかった方を使う。"""
    found: dict[str, Path] = {}
    for folder in video_dirs:
        if not folder.is_dir():
            continue
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() in VIDEO_EXTS and p.name.startswith(VIDEO_PREFIX):
                found.setdefault(p.name, p)
    return dict(sorted(found.items()))


def _label(row: pd.Series) -> str:
    if row["outcome"] == "round_end":
        return OUTCOME_LABELS["kill" if row["owner_won"] else "burned_loss"]
    return OUTCOME_LABELS.get(row["outcome"], row["outcome"])


def load(video_dirs: list[Path], out_dir: Path) -> Report:
    paths = find_videos(video_dirs)
    rounds, burnouts, spends, series, missing, no_match = [], [], [], {}, [], []
    for v in paths.values():
        frames_csv = out_dir / f"{v.stem}_frames.csv"
        if not frames_csv.exists():
            missing.append(v.name)
            continue
        df = pd.read_csv(frames_csv)
        if "p1_stun" not in df.columns:  # 古い形式の抽出結果は取り直す
            missing.append(v.name)
            continue
        me = detect_me(df)
        d, r, bo, dr = summarize(df)
        if me is None or r.empty:
            no_match.append(v.name)
            continue
        r.insert(0, "video", v.name)
        view = to_my_view(r, me)
        rounds.append(view)
        series[v.name] = d.assign(me=me)

        won = view.set_index("round")["i_won"]
        if len(bo):
            bo = bo.assign(video=v.name, who=bo["side"].map(lambda s: "自分" if s == me else "相手"))
            bo["i_won"] = bo["round"].map(won)
            bo["owner_won"] = (bo["who"] == "自分") == bo["i_won"]
            burnouts.append(bo)
        if len(dr):
            spends.append(dr.assign(video=v.name, who=dr["side"].map(lambda s: "自分" if s == me else "相手")))

    rounds_df = pd.concat(rounds, ignore_index=True) if rounds else pd.DataFrame()
    bo_df = pd.concat(burnouts, ignore_index=True) if burnouts else pd.DataFrame()
    if len(bo_df):
        bo_df["label"] = bo_df.apply(_label, axis=1)
    sp_df = pd.concat(spends, ignore_index=True) if spends else pd.DataFrame()
    return Report(rounds_df, bo_df, sp_df, series, paths, missing, no_match)
