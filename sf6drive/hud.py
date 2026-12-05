"""1フレームの画像から、HUD（ドライブゲージ・体力・タイマー）の状態を数値化する。

座標は 2560x1440 の画面を基準にしており、16:9 の他の解像度では比率で換算する。
"""
from dataclasses import dataclass

import cv2
import numpy as np

BASE_W, BASE_H = 2560, 1440

# (x_inner, x_outer): 中央寄りの端と外側の端。ゲージは中央側から外側へ伸びる。
DRIVE_X = {"p1": (1192, 736), "p2": (1370, 1822)}
DRIVE_ROWS = (297, 304)
HEALTH_X = {"p1": (1140, 453), "p2": (1420, 2107)}
HEALTH_ROWS = (233, 245)
TIMER_BOX = (1210, 190, 1350, 310)  # x0, y0, x1, y1
# 自分側の名前の下に出る「YOU」表示の位置
YOU_BOX = {"p1": (270, 228, 350, 258), "p2": (2210, 228, 2290, 258)}

DRIVE_BARS = 6
GAP_TOLERANCE = 14  # ブロック間の隙間として許容するピクセル数（基準解像度）
STUN_MIN_STRIPES = 10


@dataclass
class SideState:
    drive: float  # 通常時の残量 0.0〜6.0（バーンアウト中は 0）
    burnout: bool
    recovery: float  # バーンアウト中の回復率 0.0〜1.0
    health: float  # 0.0〜1.0
    stun: bool  # スタン中の黄色い斜線表示


def _scale_x(x: int, w: int) -> int:
    return int(round(x * w / BASE_W))


def _scale_y(y: int, h: int) -> int:
    return int(round(y * h / BASE_H))


def _line(hsv: np.ndarray, rows: tuple[int, int], xs: tuple[int, int]) -> np.ndarray:
    """中央側→外側の順に並べた、指定行範囲の平均 HSV（形状: [長さ, 3]）。"""
    h, w = hsv.shape[:2]
    y0, y1 = _scale_y(rows[0], h), _scale_y(rows[1], h) + 1
    xi, xo = _scale_x(xs[0], w), _scale_x(xs[1], w)
    if xi < xo:
        band = hsv[y0:y1, xi:xo]
    else:
        band = hsv[y0:y1, xo:xi][:, ::-1]
    return band.astype(np.float32).mean(axis=0)


def _extent(mask: np.ndarray, gap: int) -> float:
    """中央側の端から、隙間 gap 以下を許容して mask が連続する長さの割合。"""
    n = len(mask)
    last = -1
    run_gap = 0
    for i in range(n):
        if mask[i]:
            last = i
            run_gap = 0
        else:
            run_gap += 1
            if run_gap > gap:
                break
    return (last + 1) / n


def hud_visible(hsv: np.ndarray) -> bool:
    h, w = hsv.shape[:2]
    x0, y0, x1, y1 = TIMER_BOX
    box = hsv[_scale_y(y0, h):_scale_y(y1, h), _scale_x(x0, w):_scale_x(x1, w)]
    hh, ss, vv = box[..., 0], box[..., 1], box[..., 2]
    magenta = (hh > 125) & (hh < 165) & (ss > 120) & (vv > 150)
    return magenta.mean() > 0.15


def you_score(hsv: np.ndarray, side: str) -> float:
    """「YOU」の白文字らしいピクセルの割合。自分の側だけ高くなる。"""
    h, w = hsv.shape[:2]
    x0, y0, x1, y1 = YOU_BOX[side]
    box = hsv[_scale_y(y0, h):_scale_y(y1, h), _scale_x(x0, w):_scale_x(x1, w)]
    return float(((box[..., 1] < 50) & (box[..., 2] > 200)).mean())


def measure_side(hsv: np.ndarray, side: str) -> SideState:
    w = hsv.shape[1]
    gap = max(2, _scale_x(GAP_TOLERANCE, w))

    d = _line(hsv, DRIVE_ROWS, DRIVE_X[side])
    hh, ss, vv = d[:, 0], d[:, 1], d[:, 2]
    colored = (ss > 140) & (vv > 90) & (hh > 8) & (hh < 60)
    bo_dark = (ss < 75) & (vv > 18) & (vv < 135)
    bo_light = (ss < 45) & (vv >= 125)

    # スタン中はバーンアウトの灰色バーに細い黄色の斜線が十数本重なる（通常ゲージの黄色は最大6塊）
    yellow = (hh > 18) & (hh < 40) & (ss > 90) & (vv > 140)
    yellow_runs = int(np.sum(np.diff(np.concatenate([[0], yellow.astype(int)])) == 1))
    stun = yellow_runs >= STUN_MIN_STRIPES and 0.08 < yellow.mean() < 0.6

    gray_ratio = (bo_dark | bo_light).mean()
    burnout = gray_ratio > 0.75 and colored.mean() < 0.1
    if burnout:
        drive = 0.0
        recovery = _extent(bo_light, gap)
    else:
        drive = _extent(colored, gap) * DRIVE_BARS
        recovery = 0.0

    hl = _line(hsv, HEALTH_ROWS, HEALTH_X[side])
    health_mask = (hl[:, 1] > 100) & (hl[:, 2] > 120)
    health = _extent(health_mask, gap)

    return SideState(drive=drive, burnout=burnout, recovery=recovery, health=health, stun=stun)


def measure_frame(bgr: np.ndarray) -> dict:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    row: dict = {"hud": hud_visible(hsv)}
    for side in ("p1", "p2"):
        s = measure_side(hsv, side)
        row[f"{side}_drive"] = round(s.drive, 3)
        row[f"{side}_burnout"] = s.burnout
        row[f"{side}_recovery"] = round(s.recovery, 3)
        row[f"{side}_health"] = round(s.health, 3)
        row[f"{side}_stun"] = s.stun
        row[f"{side}_you"] = round(you_score(hsv, side), 3)
    return row
