"""SF6 ドライブゲージ分析ダッシュボード。

起動:
    .\\.venv\\Scripts\\streamlit run dashboard.py
"""
import os
import subprocess
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from sf6drive.report import find_videos, load

ROOT = Path(__file__).parent
OUT = ROOT / "out"
VIDEO_DIRS = [ROOT, Path.home() / "Videos" / "Captures"]
SIDE_COLORS = alt.Scale(domain=["自分", "相手"], range=["#1f77b4", "#d62728"])
LABEL_ORDER = ["倒し切り", "自力で凌いだ", "焼かれ負け", "スタン", "途中復帰（原因不明）"]
LABEL_COLORS = alt.Scale(domain=LABEL_ORDER, range=["#2ca02c", "#17becf", "#ff7f0e", "#d62728", "#7f7f7f"])
COMPARE_COLS = {
    "my_avg_drive": "自分の平均ゲージ（本）",
    "my_low_drive_ratio": "自分のゲージ2本未満の時間割合",
    "my_burnout_ratio": "自分のバーンアウト時間割合",
    "my_spent_bars": "自分の消費量（本・近似）",
    "my_big_spends": "自分の約3本消費の回数",
    "opp_avg_drive": "相手の平均ゲージ（本）",
    "opp_burnout_ratio": "相手のバーンアウト時間割合",
    "opp_spent_bars": "相手の消費量（本・近似）",
}

st.set_page_config(page_title="SF6 ドライブゲージ分析", layout="wide")


def video_dir_state() -> tuple:
    files = list(find_videos(VIDEO_DIRS).values())
    csvs = sorted(OUT.glob("*_frames.csv")) if OUT.exists() else []
    return tuple((str(p), p.stat().st_mtime) for p in files + csvs)


@st.cache_data(show_spinner="集計中…")
def cached_report(state: tuple):
    return load(VIDEO_DIRS, OUT)


def run_analysis(video: Path, on_progress=None) -> str | None:
    """録画1本を別プロセスで解析する。失敗したらエラー出力の末尾を返す。

    on_progress があれば、抽出中の PROGRESS 行を読んで進捗を通知する。
    """
    proc = subprocess.Popen(
        [sys.executable, "-m", "sf6drive.analyze", str(video), "-o", str(OUT), "--reuse"],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", errors="replace",
        env={**os.environ, "PYTHONIOENCODING": "utf-8", "SF6_PROGRESS": "1"},
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        if on_progress and line.startswith("PROGRESS "):
            try:
                on_progress(float(line.split()[1]))
            except (IndexError, ValueError):
                pass
    err = proc.stderr.read() if proc.stderr else ""
    code = proc.wait()
    return None if code == 0 else (err or "解析プロセスが失敗しました")[-1500:]


def short(name: str) -> str:
    return name.removeprefix("Street Fighter 6 ").removesuffix(".mp4")


# ---------------- サイドバー ----------------
rep = cached_report(video_dir_state())

with st.sidebar:
    st.header("データ")
    if rep.missing:
        st.warning(f"未解析の録画が {len(rep.missing)} 本あります")
        if st.button("未解析の録画を解析する", type="primary"):
            n = len(rep.missing)
            # 1本の長い録画でも進捗が動くよう、本数ごとではなくフレーム進捗を反映する
            bar = st.progress(0.0, text="解析を開始します…")
            failed = []
            for i, name in enumerate(rep.missing):
                label = short(name)

                def on_progress(frac: float, i=i, label=label):
                    overall = (i + frac) / n
                    bar.progress(overall, text=f"{i + 1}/{n}: {label}  {frac:.0%}")

                err = run_analysis(rep.paths[name], on_progress=on_progress)
                if err:
                    failed.append((name, err))
                bar.progress((i + 1) / n, text=f"完了 {i + 1}/{n}: {label}")
            st.cache_data.clear()
            if failed:
                for name, err in failed:
                    st.error(f"{short(name)} の解析に失敗しました\n\n{err}")
            else:
                st.rerun()
    else:
        st.caption("すべての録画が解析済みです")
    st.caption("録画の場所: " + " / ".join(str(p) for p in VIDEO_DIRS))
    if rep.no_match:
        with st.expander(f"対戦が見つからなかった録画（{len(rep.no_match)}本）"):
            st.write("\n".join(f"- {short(n)}" for n in rep.no_match))

    if rep.rounds.empty:
        st.stop()
    all_videos = sorted(rep.rounds["video"].unique())
    picked = st.multiselect("対象の録画", all_videos, default=all_videos, format_func=short)

rounds = rep.rounds[rep.rounds["video"].isin(picked)]
bo = rep.burnouts[rep.burnouts["video"].isin(picked)] if len(rep.burnouts) else rep.burnouts
if rounds.empty:
    st.info("録画を1つ以上選んでください")
    st.stop()


def gauge_chart(video: str, rnd: int, highlight: tuple[float, float] | None = None) -> alt.Chart:
    d = rep.series[video]
    d = d[d["round"] == rnd]
    me = d["me"].iloc[0]
    opp = "p2" if me == "p1" else "p1"
    t0 = d["t"].iloc[0]
    long = pd.concat([
        pd.DataFrame({"秒": d["t"] - t0, "ゲージ": d[f"{me}_drive"], "側": "自分"}),
        pd.DataFrame({"秒": d["t"] - t0, "ゲージ": d[f"{opp}_drive"], "側": "相手"}),
    ])
    lines = alt.Chart(long).mark_line(interpolate="step-after").encode(
        x=alt.X("秒:Q", title="ラウンド開始からの秒数"),
        y=alt.Y("ゲージ:Q", scale=alt.Scale(domain=[0, 6]), title="ドライブゲージ（本）"),
        color=alt.Color("側:N", scale=SIDE_COLORS),
        tooltip=["側", alt.Tooltip("秒:Q", format=".1f"), alt.Tooltip("ゲージ:Q", format=".1f")],
    )
    layers = []
    rb = bo[(bo["video"] == video) & (bo["round"] == rnd)] if len(bo) else bo
    if len(rb):
        rects = alt.Chart(rb).mark_rect(opacity=0.18).encode(
            x="start_s:Q", x2="end_s:Q",
            color=alt.Color("who:N", scale=SIDE_COLORS, legend=None),
            tooltip=[alt.Tooltip("who", title="側"), alt.Tooltip("label", title="結末"),
                     alt.Tooltip("duration_s", title="継続秒")],
        )
        layers.append(rects)
    if highlight:
        hl = pd.DataFrame({"s": [highlight[0]], "e": [highlight[1]]})
        layers.append(alt.Chart(hl).mark_rect(fill=None, stroke="#facc15", strokeWidth=2).encode(x="s:Q", x2="e:Q"))
    return alt.layer(*layers, lines).properties(height=260)


tab_overview, tab_bo, tab_round = st.tabs(["概要", "バーンアウト", "ラウンド詳細"])

# ---------------- 概要 ----------------
with tab_overview:
    rw = int(rounds["i_won"].sum())
    my_bo = bo[bo["who"] == "自分"] if len(bo) else bo
    opp_bo_rounds = rounds[rounds["opp_burnouts"] > 0]

    c = st.columns(3)
    c[0].metric("ラウンド", f"{rw}勝 {len(rounds) - rw}敗", f"勝率 {rw / len(rounds):.0%}", delta_color="off")
    kills = int((my_bo["label"] == "倒し切り").sum()) if len(my_bo) else 0
    c[1].metric("自分のバーンアウト", f"{len(my_bo)}回", f"うち倒し切り {kills}回", delta_color="off")
    ow = int(opp_bo_rounds["i_won"].sum())
    c[2].metric("相手がバーンアウトしたラウンド", f"{ow}勝 {len(opp_bo_rounds) - ow}敗")

    left, right = st.columns(2)
    with left:
        st.subheader("バーンアウトの結末")
        if len(bo):
            counts = bo.groupby(["who", "label"]).size().reset_index(name="回数")
            counts["順"] = counts["label"].map(LABEL_ORDER.index)
            chart = alt.Chart(counts).mark_bar().encode(
                y=alt.Y("who:N", title=None, sort=["自分", "相手"]),
                x=alt.X("回数:Q"),
                color=alt.Color("label:N", title="結末", scale=LABEL_COLORS, sort=LABEL_ORDER),
                order=alt.Order("順:Q"),
                tooltip=["who", "label", "回数"],
            ).properties(height=160)
            st.altair_chart(chart, width="stretch")
            st.caption("倒し切り＝バーンアウトのままラウンドを取った／焼かれ負け＝バーンアウトのまま倒された")
        else:
            st.write("バーンアウトはありません")

    with right:
        st.subheader("バーンアウト状況別のラウンド成績")
        sit = rounds.assign(
            状況=lambda x: (x["my_burnouts"] > 0).map({True: "自分", False: ""})
            + (x["opp_burnouts"] > 0).map({True: "相手", False: ""})
        )
        sit["状況"] = sit["状況"].replace({"自分相手": "両者", "自分": "自分だけ", "相手": "相手だけ", "": "なし"})
        tbl = sit.groupby("状況")["i_won"].agg(勝ち="sum", ラウンド数="count")
        tbl["負け"] = tbl["ラウンド数"] - tbl["勝ち"]
        tbl["勝率"] = (tbl["勝ち"] / tbl["ラウンド数"]).map("{:.0%}".format)
        order = [s for s in ["自分だけ", "相手だけ", "両者", "なし"] if s in tbl.index]
        st.dataframe(tbl.loc[order, ["ラウンド数", "勝ち", "負け", "勝率"]], width="stretch")

    st.subheader("勝ちラウンドと負けラウンドの比較（平均）")
    comp = rounds.groupby("i_won")[list(COMPARE_COLS)].mean().T
    comp = comp.rename(index=COMPARE_COLS, columns={True: "勝ちラウンド", False: "負けラウンド"})
    comp = comp[[c for c in ["勝ちラウンド", "負けラウンド"] if c in comp.columns]]
    st.dataframe(comp.style.format("{:.2f}"), width="stretch")

    st.subheader("ラウンド一覧")
    st.dataframe(pd.DataFrame({
        "録画": rounds["video"].map(short),
        "R": rounds["round"],
        "勝敗": rounds["i_won"].map({True: "勝ち", False: "負け"}),
        "秒数": rounds["length_s"],
        "自分の平均ゲージ": rounds["my_avg_drive"],
        "自分の消費（近似）": rounds["my_spent_bars"],
        "自分のバーンアウト": rounds["my_burnouts"],
        "相手の平均ゲージ": rounds["opp_avg_drive"],
        "相手のバーンアウト": rounds["opp_burnouts"],
    }), hide_index=True, width="stretch")

# ---------------- バーンアウト ----------------
with tab_bo:
    if bo.empty:
        st.write("バーンアウトはありません")
    else:
        f1, f2 = st.columns(2)
        who = f1.multiselect("側", ["自分", "相手"], default=["自分", "相手"])
        labels = f2.multiselect("結末", LABEL_ORDER, default=[x for x in LABEL_ORDER if x in set(bo["label"])])
        view = bo[bo["who"].isin(who) & bo["label"].isin(labels)].sort_values(["video", "video_time"])
        table = pd.DataFrame({
            "録画": view["video"].map(short),
            "R": view["round"],
            "側": view["who"],
            "結末": view["label"],
            "突入（動画の秒）": view["video_time"],
            "継続秒": view["duration_s"],
            "突入1秒前のゲージ": view["pre_drive_1s"],
            "終了時の回復率": view["end_recovery"],
            "スタン時刻": view["stun_video_time"],
        })
        st.caption("行を選ぶと、該当ラウンドのゲージ推移をハイライト表示します")
        sel = st.dataframe(table, hide_index=True, width="stretch",
                           on_select="rerun", selection_mode="single-row")
        rows = sel.selection.rows
        if rows:
            ev = view.iloc[rows[0]]
            st.markdown(f"**{short(ev['video'])} / ラウンド{ev['round']} / {ev['who']}：{ev['label']}**")
            st.altair_chart(gauge_chart(ev["video"], ev["round"], (ev["start_s"], ev["end_s"])),
                            width="stretch")

# ---------------- ラウンド詳細 ----------------
with tab_round:
    c1, c2 = st.columns(2)
    video = c1.selectbox("録画", sorted(rounds["video"].unique()), format_func=short)
    vr = rounds[rounds["video"] == video]
    rnd = c2.selectbox("ラウンド", vr["round"].tolist(),
                       format_func=lambda r: f"ラウンド{r}（{'勝ち' if vr.set_index('round').loc[r, 'i_won'] else '負け'}）")
    row = vr.set_index("round").loc[rnd]

    c = st.columns(4)
    c[0].metric("自分の平均ゲージ", f"{row['my_avg_drive']:.1f}本")
    c[1].metric("相手の平均ゲージ", f"{row['opp_avg_drive']:.1f}本")
    c[2].metric("自分の消費（近似）", f"{row['my_spent_bars']:.1f}本")
    c[3].metric("バーンアウト（自分／相手）", f"{int(row['my_burnouts'])} / {int(row['opp_burnouts'])}")

    st.altair_chart(gauge_chart(video, rnd), width="stretch")
    st.caption("網掛け＝バーンアウト中（青：自分、赤：相手）")

    if len(rep.spends):
        sp = rep.spends[(rep.spends["video"] == video) & (rep.spends["round"] == rnd)]
        if len(sp):
            with st.expander(f"ゲージ消費の一覧（{len(sp)}件・近似）"):
                st.dataframe(pd.DataFrame({
                    "側": sp["who"], "ラウンド内の秒": sp["at_s"], "動画の秒": sp["video_time"],
                    "消費（本）": sp["amount"], "前": sp["from"], "後": sp["to"],
                }), hide_index=True, width="stretch")

