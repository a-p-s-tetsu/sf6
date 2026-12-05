"""時系列データから、ラウンド分割・バーンアウトなどのイベント検出とラウンド集計を行う。"""
import numpy as np
import pandas as pd

SIDES = ("p1", "p2")
SMOOTH_FRAMES = 9  # 中央値フィルタの窓（コマ数）
ROUND_GAP_S = 1.0  # HUDがこれ以上消えたらラウンドの区切り候補
MIN_ROUND_S = 5.0
MAX_ATTACH_GAP_S = 10.0  # ラウンド途中のHUDの途切れ（SA演出など）はこれより短い
ABORTED_HEALTH = 0.9  # 終了時に両者の体力がこれ以上残っていれば不成立のラウンドとみなす
BURNOUT_GAP_FILL_S = 1.5  # エフェクトで一瞬読めなくなった程度の途切れはつなげる
MIN_BURNOUT_S = 0.5  # 灰色バーと読めた時間の合計がこれ未満ならノイズとして捨てる
MIN_STUN_S = 0.3  # バーンアウト中にスタン表示がこの時間以上出ていたらスタンとみなす
UNREADABLE_DRIVE = 0.2  # 通常状態でこれ未満の残量は読み取り失敗とみなす
RECOVERED_THRESHOLD = 0.85  # BO中の回復率ピーク（上位3コマ中央値）がここ以上なら「凌いだ」
FULL_RETURN_DRIVE = 5.5  # BO終了後に通常ゲージがここまで戻っていれば正規復帰とみなす
DROP_WINDOW_S = 0.4
DROP_MIN_BARS = 0.7
LEVEL_WINDOW_S = 0.5  # 消費検出に使う残量の中央値窓
HOLD_S = 0.5  # 減った後この時間戻らなければ消費とみなす
ROUND_INTRO_SKIP_S = 1.5  # ラウンド開始直後のゲージ表示アニメーションを無視する
LOW_DRIVE_BARS = 2.0
KO_WINDOW_S = 5.0  # KO後もHUDはスロー演出の間しばらく残る
KO_MIN_ZERO_S = 0.3
ZERO_HEALTH = 0.005
KO_MAX_PRE_HEALTH = 0.5  # 1秒でこれ以上の体力が一気に0になるのは読み取りミス


def smooth(df: pd.DataFrame) -> pd.DataFrame:
    d = df[df["hud"]].copy().reset_index(drop=True)
    # HUDが連続して見えている区間。ラウンドをまたいで状態を引き継がないための単位
    piece = (d["t"].diff().fillna(np.inf) > ROUND_GAP_S).cumsum()
    for s in SIDES:
        # 通常状態で残量0は存在しない（0になった瞬間にバーンアウトになる）ため、
        # 「バーンアウトでもゲージでもない」コマは読み取り不能として直前の状態を引き継ぐ
        raw_bo = d[f"{s}_burnout"].to_numpy(dtype=bool)
        unknown = ~d[f"{s}_burnout"] & (d[f"{s}_drive"] < UNREADABLE_DRIVE)
        if f"{s}_stun" in d:
            unknown |= d[f"{s}_stun"].astype(bool)
        bo = d[f"{s}_burnout"].astype(float).mask(unknown)
        drive = d[f"{s}_drive"].mask(unknown)
        recovery = d[f"{s}_recovery"].mask(unknown)
        d[f"{s}_burnout"] = bo.groupby(piece).ffill().fillna(0.0)
        d[f"{s}_drive"] = drive.groupby(piece).ffill().fillna(0.0)
        d[f"{s}_recovery"] = recovery.groupby(piece).ffill().fillna(0.0)

        bo = d[f"{s}_burnout"]
        d[f"{s}_burnout"] = bo.rolling(SMOOTH_FRAMES, center=True, min_periods=1).median() >= 0.5
        for col in (f"{s}_drive", f"{s}_recovery", f"{s}_health"):
            d[col] = d[col].rolling(SMOOTH_FRAMES, center=True, min_periods=1).median()
        parts = []
        for _, idx in d.groupby(piece).groups.items():
            m = d.loc[idx, f"{s}_burnout"]
            # 単発の誤判定どうしがつながらないよう、先に裏付けの弱い区間を捨ててからつなぐ
            m = _drop_weak_runs(m, raw_bo[idx], d.loc[idx, "t"], MIN_BURNOUT_S)
            m = _fill_short_gaps(m, d.loc[idx, "t"], BURNOUT_GAP_FILL_S)
            m = _merge_continuing(m, d.loc[idx, f"{s}_recovery"])
            m = _drop_weak_runs(m, raw_bo[idx], d.loc[idx, "t"], MIN_BURNOUT_S)
            parts.append(m)
        d[f"{s}_burnout"] = pd.concat(parts).sort_index()
        d.loc[d[f"{s}_burnout"], f"{s}_drive"] = 0.0
    return d


def _drop_weak_runs(mask: pd.Series, raw: np.ndarray, t: pd.Series, min_s: float) -> pd.Series:
    """実際に灰色バーと読めた時間の合計が min_s 未満の区間は誤検出として捨てる。

    読み取り不能コマの引き継ぎで、1コマの誤判定が引き延ばされるのを防ぐ。
    """
    m = mask.to_numpy().copy()
    dt = np.median(np.diff(t.to_numpy())) if len(t) > 1 else 0.0
    for a, b in _runs(mask):
        if raw[a:b + 1].sum() * dt < min_s:
            m[a:b + 1] = False
    return pd.Series(m, index=mask.index)


def _fill_short_gaps(mask: pd.Series, t: pd.Series, max_gap_s: float) -> pd.Series:
    m = mask.to_numpy().copy()
    tt = t.to_numpy()
    runs = _runs(mask)
    for (_, e1), (s2, _) in zip(runs, runs[1:]):
        # HUD非表示で抜けている時間は数えず、実際に「通常」と読めていた時間だけで判断する
        steps = np.diff(tt[e1:s2 + 1])
        observed = steps[steps < 0.2].sum()
        if observed <= max_gap_s:
            m[e1:s2] = True
    return pd.Series(m, index=mask.index)


def _merge_continuing(mask: pd.Series, recovery: pd.Series) -> pd.Series:
    """途切れの後も回復率が続きから伸びていれば、キャラ等に隠れていただけとみなしてつなげる。

    新しく突入したバーンアウトなら回復率は 0 付近から始まる。
    """
    m = mask.to_numpy().copy()
    rec = recovery.to_numpy()
    runs = _runs(mask)
    for (s1, e1), (s2, e2) in zip(runs, runs[1:]):
        before = np.median(rec[max(s1, e1 - 4):e1 + 1])
        after = np.median(rec[s2:min(e2, s2 + 4) + 1])
        if after >= 0.03 and after >= before - 0.03:
            m[e1:s2] = True
    return pd.Series(m, index=mask.index)


def _is_round_start(seg: pd.DataFrame) -> bool:
    head = seg[seg["t"] <= seg["t"].iloc[0] + 1.0]
    full_health = (head["p1_health"].median() >= 0.95) and (head["p2_health"].median() >= 0.95)
    # ラウンド開始直後はゲージの表示アニメーション中で少なく読めるため、最大値で見る
    full_drive = (head["p1_drive"].max() >= 5.5) and (head["p2_drive"].max() >= 5.5)
    return bool(full_health and full_drive)


def _has_damage(seg: pd.DataFrame) -> bool:
    """回線切断などで成立しなかったラウンドは、両者ほぼ満タンのまま終わる。"""
    tail = seg[seg["t"] >= seg["t"].iloc[-1] - 1.0]
    return min(tail["p1_health"].median(), tail["p2_health"].median()) < ABORTED_HEALTH


def split_rounds(d: pd.DataFrame) -> pd.DataFrame:
    gap = d["t"].diff().fillna(np.inf)
    piece = (gap > ROUND_GAP_S).cumsum()
    # HUDが消えるのはラウンド間だけでなくSA演出中なども。体力・ゲージ満タンで再開した時だけ新ラウンドにする
    seg = np.full(len(d), -1, dtype=int)
    current = -1  # 最初のラウンド開始より前（メニュー画面の誤検出など）は捨てる
    last_end = -np.inf
    for _, chunk in d.groupby(piece, sort=True):
        if _is_round_start(chunk):
            current += 1
        elif chunk["t"].iloc[0] - last_end > MAX_ATTACH_GAP_S:
            continue  # 長い録画で試合間のメニュー画面などを前のラウンドにつなげない
        seg[chunk.index] = current
        last_end = chunk["t"].iloc[-1]
    d = d.assign(segment=seg)
    d = d[d["segment"] >= 0]
    g = d.groupby("segment")
    keep = (g["t"].agg(lambda t: t.iloc[-1] - t.iloc[0]) >= MIN_ROUND_S) & g.apply(_has_damage)
    d = d[d["segment"].isin(keep[keep].index)].copy()
    d["round"] = d["segment"].rank(method="dense").astype(int)
    return d.drop(columns="segment")


def _runs(mask: pd.Series):
    """True が連続する区間の (開始位置, 終了位置) を返す。"""
    m = mask.to_numpy()
    edges = np.diff(np.concatenate([[0], m.astype(int), [0]]))
    starts = np.where(edges == 1)[0]
    ends = np.where(edges == -1)[0] - 1
    return list(zip(starts, ends))


def _sustained_start(flag: pd.Series, t: pd.Series, min_s: float, max_gap: int = 2) -> float | None:
    """flag が（max_gap コマ以下の欠けを許して）min_s 秒以上続いた最初の区間の開始時刻。"""
    m = flag.to_numpy(dtype=bool)
    tt = t.to_numpy()
    start = last = None
    miss = 0
    for i, v in enumerate(m):
        if v:
            if start is None:
                start = i
            last = i
            miss = 0
            if tt[last] - tt[start] >= min_s:
                return float(tt[start])
        elif start is not None:
            miss += 1
            if miss > max_gap:
                start = last = None
                miss = 0
    return None


def burnout_events(r: pd.DataFrame, side: str) -> list[dict]:
    t = r["t"].to_numpy()
    t0 = t[0]
    bo_mask = r[f"{side}_burnout"].to_numpy(dtype=bool)
    drv = r[f"{side}_drive"].to_numpy()
    rec_all = r[f"{side}_recovery"].to_numpy()
    events = []
    runs = _runs(r[f"{side}_burnout"])
    i = 0
    while i < len(runs):
        a, b = runs[i]
        consumed = i
        drop = False

        # BO終了と読めても、通常ゲージが低いままなら偽陽性/暗転欠損の可能性が高い。
        # 直後に再びBOへ戻るなら同一イベントとして結合し、戻らないならノイズとして破棄する。
        while b < len(r) - 1:
            post = b + 1
            if not bo_mask[post] and drv[post] >= FULL_RETURN_DRIVE:
                break
            nxt = consumed + 1
            if nxt < len(runs):
                _, b = runs[nxt]
                consumed = nxt
                continue
            drop = True
            break

        if drop:
            i = consumed + 1
            continue

        before = r[(r["t"] >= t[a] - 1.0) & (r["t"] < t[a] - 0.3)]
        pre_drive = float(before[f"{side}_drive"].max()) if len(before) else np.nan
        rec = rec_all[a:b + 1]
        top_n = min(3, len(rec))
        end_recovery = float(np.median(np.sort(rec)[-top_n:])) if top_n else 0.0
        stun_col = f"{side}_stun"
        stun_at = _sustained_start(r[stun_col].iloc[a:b + 1], r["t"].iloc[a:b + 1], MIN_STUN_S) \
            if stun_col in r else None
        stunned = stun_at is not None
        if stunned:
            outcome = "stunned"  # バーンアウト中にスタンした
        elif b == len(r) - 1:
            outcome = "round_end"  # バーンアウトのままラウンド終了
        elif end_recovery >= RECOVERED_THRESHOLD:
            outcome = "recovered"  # 自力で凌いだ
        else:
            outcome = "forced"  # 回復途中で通常ゲージに戻った（原因不明）
        events.append({
            "side": side,
            "start_s": round(t[a] - t0, 2),
            "end_s": round(t[b] - t0, 2),
            "duration_s": round(t[b] - t[a], 2),
            "video_time": round(t[a], 2),
            "pre_drive_1s": round(pre_drive, 2),
            "end_recovery": round(end_recovery, 2),
            "outcome": outcome,
            "stun_video_time": round(stun_at, 2) if stunned else np.nan,
            "round_ended": b == len(r) - 1,
        })
        i = consumed + 1
    return events


def _time_median(values: pd.Series, t: pd.Series, window_s: float) -> np.ndarray:
    s = pd.Series(values.to_numpy(), index=pd.to_timedelta(t.to_numpy(), unit="s"))
    fwd = s.rolling(f"{int(window_s * 1000)}ms").median()
    # 中心揃えにするため、半窓ぶん後ろの値を参照する
    shifted = fwd.reindex(s.index + pd.Timedelta(seconds=window_s / 2), method="nearest")
    return shifted.to_numpy()


def drive_drops(r: pd.DataFrame, side: str) -> list[dict]:
    """短時間でまとまって減り、その後も戻らなかったゲージを「消費」として拾う。

    自然回復や相手の攻撃による削りと重なるため、消費量は近似値。
    """
    t = r["t"].to_numpy()
    v = _time_median(r[f"{side}_drive"], r["t"], LEVEL_WINDOW_S)
    bo = r[f"{side}_burnout"].to_numpy()
    drops = []
    n = len(r)
    i = int(np.searchsorted(t, t[0] + ROUND_INTRO_SKIP_S))
    while i < n - 1:
        j = min(int(np.searchsorted(t, t[i] + DROP_WINDOW_S)), n - 1)
        if v[i] - v[i:j + 1].min() < DROP_MIN_BARS:
            i += 1
            continue
        k = i + int(np.argmin(v[i:j + 1]))
        while k + 1 < n and v[k + 1] <= v[k] + 0.02 and t[k + 1] - t[k] < 0.5:
            k += 1
        hold = v[k:min(int(np.searchsorted(t, t[k] + HOLD_S)), n - 1) + 1]
        sustained = bo[k] or (len(hold) > 1 and np.median(hold) <= v[k] + 0.3)
        if sustained:
            # バーンアウト突入時は、表示上の 0 ではなく突入直前の値までを消費とみなす
            end_val = 0.0 if bo[k] else v[k]
            drops.append({
                "side": side,
                "at_s": round(t[i] - t[0], 2),
                "video_time": round(t[i], 2),
                "amount": round(v[i] - end_val, 2),
                "from": round(v[i], 2),
                "to": round(end_val, 2),
                "into_burnout": bool(bo[k]),
            })
        i = k + 1
    return drops


def _zero_runs(r: pd.DataFrame, side: str) -> list[tuple[float, bool, float]]:
    """終盤で体力0が続いた区間の (開始時刻, 最後まで続いたか, 直前の体力)。"""
    h = r[f"{side}_health"]
    in_tail = r["t"] >= r["t"].iloc[-1] - KO_WINDOW_S
    out = []
    for s, e in _runs((h < ZERO_HEALTH) & in_tail):
        t0 = r["t"].iloc[s]
        if r["t"].iloc[e] - t0 < KO_MIN_ZERO_S:
            continue
        before = h[(r["t"] >= t0 - 1.0) & (r["t"] < t0)]
        out.append((float(t0), e == len(r) - 1, float(before.median()) if len(before) else 0.0))
    return out


def _loser_by_ko(r: pd.DataFrame) -> str | None:
    """先にKOされた側。満タン近くから一瞬0に読めるのはエフェクトの誤読、
    KO後に空のバーから背景が透けて体力が戻ったように読めることもあるため、2段階で判定する。"""
    runs = {s: _zero_runs(r, s) for s in SIDES}
    final = {s: [t for t, to_end, _ in v if to_end] for s, v in runs.items()}
    plausible = {s: [t for t, _, pre in v if pre < KO_MAX_PRE_HEALTH] for s, v in runs.items()}
    for cand in (final, plausible):
        t1 = min(cand["p1"], default=None)
        t2 = min(cand["p2"], default=None)
        if t1 is not None and t2 is None:
            return "p1"
        if t2 is not None and t1 is None:
            return "p2"
        if t1 is not None and t2 is not None and t1 != t2:
            return "p1" if t1 < t2 else "p2"
    return None


def round_winner(r: pd.DataFrame) -> str:
    loser = _loser_by_ko(r)
    if loser:
        return "p2" if loser == "p1" else "p1"
    tail = r[r["t"] >= r["t"].iloc[-1] - 1.0]
    h1, h2 = tail["p1_health"].median(), tail["p2_health"].median()
    if abs(h1 - h2) < 0.01:
        return "draw?"
    return "p1" if h1 > h2 else "p2"


def summarize(df: pd.DataFrame):
    if not df["hud"].any():
        return df.iloc[:0].copy(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    d = split_rounds(smooth(df))
    rounds, bo_events, drops = [], [], []
    for rnd, r in d.groupby("round"):
        r = r.reset_index(drop=True)
        dt = r["t"].diff().fillna(0).clip(upper=0.2)
        winner = round_winner(r)
        row = {
            "round": rnd,
            "video_start": round(r["t"].iloc[0], 2),
            "length_s": round(r["t"].iloc[-1] - r["t"].iloc[0], 1),
            "winner": winner,
        }
        for s in SIDES:
            be = burnout_events(r, s)
            dr = drive_drops(r, s)
            for e in be:
                e["round"] = rnd
            for e in dr:
                e["round"] = rnd
            bo_events += be
            drops += dr
            normal = ~r[f"{s}_burnout"]
            row.update({
                f"{s}_avg_drive": round(float(r.loc[normal, f"{s}_drive"].mean()), 2),
                f"{s}_low_drive_ratio": round(float(dt[normal & (r[f"{s}_drive"] < LOW_DRIVE_BARS)].sum() / dt.sum()), 3),
                f"{s}_burnout_ratio": round(float(dt[r[f"{s}_burnout"]].sum() / dt.sum()), 3),
                f"{s}_burnouts": len(be),
                f"{s}_burnout_recovered": sum(e["outcome"] == "recovered" for e in be),
                f"{s}_burnout_stunned": sum(e["outcome"] == "stunned" for e in be),
                f"{s}_burnout_forced": sum(e["outcome"] == "forced" for e in be),
                f"{s}_spent_bars": round(sum(e["amount"] for e in dr), 2),
                f"{s}_big_spends": sum(e["amount"] >= 2.5 for e in dr),
            })
        rounds.append(row)
    return d, pd.DataFrame(rounds), pd.DataFrame(bo_events), pd.DataFrame(drops)
