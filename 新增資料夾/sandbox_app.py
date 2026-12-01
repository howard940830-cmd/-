from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from microgrid_physics import (
    KINMEN_NODES,
    MicrogridConfig,
    get_load_profile_kw,
    get_preset_config,
    run_dispatch_simulation,
)

st.set_page_config(
    page_title="金門微電網 AI 沙盒模擬系統 v3.1",
    page_icon="⚡",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
SCENARIOS_DIR = BASE_DIR / "scenarios"

BUILTIN_SCENARIOS = {
    "秋季東北季風（10 月標準情境）": {
        "month": 10,
        "default_season": "winter",
        "wind": [
            5.2, 5.0, 4.8, 4.6, 4.5, 4.8,
            5.5, 6.2, 6.8, 7.2, 7.5, 7.8,
            8.0, 8.2, 7.9, 7.4, 6.8, 6.2,
            5.8, 5.5, 5.3, 5.2, 5.1, 5.0,
        ],
        "sunshine": [
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.3, 0.8, 1.0, 1.0, 1.0, 1.0,
            1.0, 1.0, 0.9, 0.8, 0.5, 0.1,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ],
    },
    "夏季晴熱低風（7 月尖峰用電）": {
        "month": 7,
        "default_season": "summer",
        "wind": [
            2.4, 2.2, 2.1, 2.0, 2.1, 2.5,
            3.0, 3.4, 3.8, 4.1, 4.3, 4.5,
            4.6, 4.4, 4.1, 3.8, 3.5, 3.1,
            2.8, 2.6, 2.5, 2.4, 2.3, 2.3,
        ],
        "sunshine": [
            0.0, 0.0, 0.0, 0.0, 0.0, 0.2,
            0.7, 0.9, 1.0, 1.0, 1.0, 1.0,
            1.0, 1.0, 1.0, 0.9, 0.8, 0.4,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ],
    },
    "冬季強風陰天（1 月季風壓測）": {
        "month": 1,
        "default_season": "winter",
        "wind": [
            8.5, 8.8, 9.0, 8.7, 8.4, 8.6,
            9.2, 9.8, 10.5, 11.0, 11.2, 11.5,
            11.8, 11.4, 10.8, 10.2, 9.6, 9.2,
            8.9, 8.7, 8.5, 8.4, 8.3, 8.2,
        ],
        "sunshine": [
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.1, 0.2, 0.3, 0.3, 0.4,
            0.4, 0.3, 0.2, 0.1, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ],
    },
    "春季霧霾無風陰雨（4 月 Dunkelflaute）": {
        "month": 4,
        "default_season": "winter",
        "wind": [
            1.8, 1.7, 1.5, 1.6, 1.8, 2.0,
            2.2, 2.5, 2.6, 2.8, 2.7, 2.5,
            2.4, 2.2, 2.0, 1.9, 1.8, 1.7,
            1.6, 1.5, 1.6, 1.7, 1.8, 1.8,
        ],
        "sunshine": [
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.05, 0.1, 0.15, 0.2, 0.2, 0.2,
            0.2, 0.15, 0.1, 0.1, 0.05, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ],
    },
}


@st.cache_data
def load_official_scenarios_meta() -> dict:
    summary_path = SCENARIOS_DIR / "scenarios_summary.json"
    if not summary_path.exists():
        return {}
    with open(summary_path, encoding="utf-8") as f:
        return json.load(f)


def detect_ai_models() -> list[str]:
    wind_dir = BASE_DIR / "artifacts_wind_v3"
    sun_dir = BASE_DIR / "artifacts_sunshine_v3"
    available = []
    for m, ext in [("lightgbm", "joblib"), ("xgboost", "joblib"), ("pytorch_mlp", "pt")]:
        if (wind_dir / f"{m}.{ext}").exists() and (sun_dir / f"{m}.{ext}").exists():
            available.append(m)
    return available


@st.cache_resource
def load_predictor(model_type: str):
    from predict import KinmenWeatherPredictor
    return KinmenWeatherPredictor(wind_model=model_type, sunshine_model=model_type)


def run_ai_inference(wind_obs: list[float], sun_obs: list[float], month: int, model_type: str) -> tuple[list[float], list[float]]:
    season = (month % 12) // 3 + 1
    rows = []
    for h in range(24):
        rows.append({
            "month": month,
            "hour": h,
            "season": season,
            "wind_speed_lag_1": wind_obs[(h - 1) % 24],
            "wind_speed_lag_3": wind_obs[(h - 3) % 24],
            "wind_speed_lag_24": wind_obs[h],
            "sunshine_lag_1": sun_obs[(h - 1) % 24],
            "sunshine_lag_3": sun_obs[(h - 3) % 24],
            "sunshine_lag_24": sun_obs[h],
        })
    predictor = load_predictor(model_type)
    preds = predictor.predict_both(pd.DataFrame(rows))
    return preds["pred_wind_speed"].tolist(), preds["pred_sunshine"].tolist()


def build_weather_df(
    months: list[int],
    hours: list[int],
    wind_vals: list[float],
    sun_vals: list[float],
    wind_scale: float = 1.0,
    sun_scale: float = 1.0,
    typhoon_gust: bool = False,
) -> pd.DataFrame:
    w_eff = []
    for h, w in zip(hours, wind_vals):
        val = max(0.0, float(w) * float(wind_scale))
        if typhoon_gust and 12 <= int(h) <= 16:
            val = 28.0
        w_eff.append(val)
    s_eff = [min(1.0, max(0.0, float(s) * float(sun_scale))) for s in sun_vals]
    return pd.DataFrame({
        "month": [int(m) for m in months],
        "hour": [int(h) % 24 for h in hours],
        "pred_wind_speed": w_eff,
        "pred_sunshine": s_eff,
    })


def parse_uploaded_csv(df: pd.DataFrame, default_month: int) -> tuple[list[int], list[int], list[float], list[float], list[float] | None]:
    n = len(df)
    months = df["month"].astype(int).tolist() if "month" in df.columns else [default_month] * n
    hours = (df["hour"].astype(int) % 24).tolist() if "hour" in df.columns else [i % 24 for i in range(n)]

    if {"pred_wind_speed", "pred_sunshine"}.issubset(df.columns):
        w_col, s_col = "pred_wind_speed", "pred_sunshine"
    elif {"wind_speed", "sunshine"}.issubset(df.columns):
        w_col, s_col = "wind_speed", "sunshine"
    elif {"obs_wind_speed", "obs_sunshine"}.issubset(df.columns):
        w_col, s_col = "obs_wind_speed", "obs_sunshine"
    else:
        raise ValueError("CSV 缺少必要欄位：`pred_wind_speed`/`pred_sunshine` 或 `wind_speed`/`sunshine`。")

    wind_vals = pd.to_numeric(df[w_col], errors="coerce").fillna(0.0).tolist()
    sun_vals = pd.to_numeric(df[s_col], errors="coerce").fillna(0.0).tolist()
    custom_load = pd.to_numeric(df["load_kw"], errors="coerce").fillna(0.0).tolist() if "load_kw" in df.columns else None
    return months, hours, wind_vals, sun_vals, custom_load


def plot_dispatch_and_soc(sim_df: pd.DataFrame, cfg: MicrogridConfig, kpi: dict):
    p_unit = kpi["power_unit"]
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(10.8, 6.8), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.1]}
    )
    x = sim_df["step"]

    ax1.stackplot(
        x,
        sim_df["p_wind"],
        sim_df["p_solar"],
        sim_df["p_dis"],
        sim_df["p_diesel"],
        labels=[f"Wind ({p_unit})", f"Solar ({p_unit})", f"BESS Discharge ({p_unit})", f"Diesel/Backup ({p_unit})"],
        colors=["#3B82F6", "#F59E0B", "#10B981", "#94A3B8"],
        alpha=0.86,
    )
    ax1.plot(
        x, sim_df["load"],
        color="#0F172A", linewidth=2.3, marker="o", markersize=4, label=f"Load Demand ({p_unit})",
    )
    if sim_df["p_curtail"].max() > 0:
        ax1.bar(
            x, sim_df["p_curtail"], bottom=sim_df["load"],
            color="#EF4444", alpha=0.35, width=0.55, label=f"Curtailment ({p_unit})",
        )
    ax1.set_ylabel(f"Power ({p_unit})")
    ax1.set_title(
        f"Kinmen Microgrid v3.1 Dispatch ({cfg.mode_name} | {kpi['strategy']}) — "
        f"Self-Sufficiency: {kpi['green_self_sufficiency_pct']:.1f}%"
    )
    ax1.legend(loc="upper left", ncol=3, fontsize=8.5)
    ax1.grid(alpha=0.28)

    ax2.plot(
        x, sim_df["soc_pct"],
        color="#0D9488", linewidth=2.3, marker="s", markersize=4, label="Battery SoC (%)",
    )
    ax2.axhline(cfg.soc_min * 100, color="#EF4444", linestyle="--", linewidth=1.1, label=f"SoC Min ({cfg.soc_min*100:.0f}%)")
    ax2.axhline(cfg.soc_max * 100, color="#6366F1", linestyle="--", linewidth=1.1, label=f"SoC Max ({cfg.soc_max*100:.0f}%)")

    ax2_r = ax2.twinx()
    ax2_r.plot(
        x, sim_df["ren_penetration_pct"],
        color="#F97316", linewidth=1.6, linestyle=":", marker="^", markersize=3.5, label="Ren. Penetration (%)",
    )
    ax2_r.axhline(
        cfg.ren_penetration_warn_pct,
        color="#DC2626", linestyle="-.", linewidth=1.0, alpha=0.75,
        label=f"Alert ({cfg.ren_penetration_warn_pct:.0f}%)",
    )
    ax2_r.set_ylabel("Ren. Penetration (%)", color="#EA580C")
    ax2_r.set_ylim(0, max(50.0, float(sim_df["ren_penetration_pct"].max()) + 12.0))

    ax2.set_xlabel("Hour (Taiwan Time, UTC+8)")
    ax2.set_ylabel("SoC (%)", color="#0D9488")
    ax2.set_ylim(0, 100)
    tick_idx = list(range(0, len(x), 2))
    ax2.set_xticks(tick_idx)
    ax2.set_xticklabels([str(int(sim_df["hour"].iloc[i])) for i in tick_idx])
    ax2.grid(alpha=0.28)

    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, loc="upper right", ncol=3, fontsize=8.0)

    plt.tight_layout()
    return fig


def plot_weather_inputs(sim_df: pd.DataFrame, cfg: MicrogridConfig):
    fig, ax1 = plt.subplots(figsize=(10.5, 3.1))
    x = sim_df["step"]
    v_hub = sim_df["pred_wind_ms"] * ((cfg.hub_height_m / 10.0) ** cfg.wind_shear_alpha)

    ax1.plot(x, sim_df["pred_wind_ms"], color="#2563EB", linewidth=2.0, marker="o", markersize=4, label="Wind @10m (m/s)")
    ax1.plot(x, v_hub, color="#1D4ED8", linewidth=1.6, linestyle="--", label=f"Wind @{cfg.hub_height_m:.0f}m Hub (m/s)")
    ax1.axhline(cfg.v_out, color="#EF4444", linestyle=":", linewidth=1.2, label=f"Cut-out ({cfg.v_out:.0f} m/s)")
    ax1.set_xlabel("Hour (UTC+8)")
    ax1.set_ylabel("Wind Speed (m/s)", color="#2563EB")
    ax1.set_ylim(bottom=0)
    tick_idx = list(range(0, len(x), 2))
    ax1.set_xticks(tick_idx)
    ax1.set_xticklabels([str(int(sim_df["hour"].iloc[i])) for i in tick_idx])
    ax1.grid(alpha=0.28)

    ax2 = ax1.twinx()
    ax2.fill_between(x, 0, sim_df["pred_sunshine"], color="#F59E0B", alpha=0.24, label="Sunshine (0-1 hr)")
    ax2.plot(x, sim_df["pred_sunshine"], color="#D97706", linewidth=1.6, linestyle="-.")
    ax2.set_ylabel("Sunshine Duration (hr/hr)", color="#D97706")
    ax2.set_ylim(-0.05, 1.15)

    ax1.set_title("Effective Weather Inputs & Hub-Height Wind Speed")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", ncol=2, fontsize=8.0)
    plt.tight_layout()
    return fig


# ==================== Sidebar Controls ====================
st.sidebar.title("⚙️ 金門沙盒控制台 v3.1")

st.sidebar.subheader("1. 電網尺度與調度策略")
mode_choice_label = st.sidebar.radio(
    "模擬電網尺度",
    ["全金門孤島電網 (MW 級)", "社區示範微電網 (kW 級)"],
    index=0,
)
mode_key = "kinmen_island" if "MW" in mode_choice_label else "community_kw"
preset_cfg = get_preset_config(mode_key)
div = preset_cfg.unit_divisor
p_unit = preset_cfg.display_unit
e_unit = "MWh" if p_unit == "MW" else "kWh"

strategy_label = st.sidebar.radio(
    "儲能調度策略",
    ["即時反應調度 (reactive)", "AI 預測式傍晚削峰 (predictive)"],
    index=0,
    help="predictive 模式於非傍晚尖峰時段將電池保留水位維持在 70%，專供 17:00~21:00 下班尖峰放電削峰。",
)
strategy_key = "predictive" if "predictive" in strategy_label else "reactive"

st.sidebar.markdown("---")
st.sidebar.subheader("2. 氣象資料來源")
official_meta = load_official_scenarios_meta()
available_models = detect_ai_models()

source_options = []
if official_meta:
    source_options.append("官方 3 大歷史極端情境 (scenarios/)")
source_options.append("內建四季典型情境")
default_csv = BASE_DIR / "artifacts" / "tomorrow_ai_forecast_realtime.csv"
sample_csv = BASE_DIR / "sample_tomorrow_forecast.csv"
if default_csv.exists():
    source_options.append("本地明日 AI 預報 (artifacts/...csv)")
elif sample_csv.exists():
    source_options.append("範例明日預報 CSV")
source_options.append("上傳預報 CSV")

data_source = st.sidebar.radio("選擇輸入來源", source_options, index=0)

months = [10] * 24
hours = list(range(24))
wind_base = list(BUILTIN_SCENARIOS["秋季東北季風（10 月標準情境）"]["wind"])
sun_base = list(BUILTIN_SCENARIOS["秋季東北季風（10 月標準情境）"]["sunshine"])
custom_load_kw: list[float] | None = None
default_season = "winter"
source_badge = ""
scenario_note = ""
official_compare_df: pd.DataFrame | None = None

if data_source == "官方 3 大歷史極端情境 (scenarios/)":
    key_list = list(official_meta.keys())
    label_map = {
        k: f"{official_meta[k]['title']} ({official_meta[k]['date']})"
        for k in key_list
    }
    selected_key = st.sidebar.selectbox(
        "選擇官方極端氣象案例",
        key_list,
        format_func=lambda k: label_map[k],
    )
    meta = official_meta[selected_key]
    raw_df = pd.read_csv(SCENARIOS_DIR / meta["filename"])
    official_compare_df = raw_df.copy()
    default_season = meta.get("default_season", "winter")

    col_source = st.sidebar.radio(
        "情境欄位來源",
        ["歷史觀測實測值 (obs / pred)", "AI v3 模型推論值 (ai_*)"],
        index=0,
    )
    use_ai_col = "AI" in col_source
    months = raw_df["month"].astype(int).tolist()
    hours = (raw_df["hour"].astype(int) % 24).tolist()
    if use_ai_col and {"ai_wind_speed", "ai_sunshine"}.issubset(raw_df.columns):
        wind_base = raw_df["ai_wind_speed"].astype(float).tolist()
        sun_base = raw_df["ai_sunshine"].astype(float).tolist()
        col_tag = "AI v3 預報欄"
    else:
        wind_base = raw_df["pred_wind_speed"].astype(float).tolist()
        sun_base = raw_df["pred_sunshine"].astype(float).tolist()
        col_tag = "歷史觀測實測"

    source_badge = f"官方情境：{meta['title']} ({meta['date']}｜{col_tag})"
    scenario_note = (
        f"**測試目的：** {meta['purpose']}  \n"
        f"10m 平均風速 {meta['wind_mean_ms']} m/s ｜ 10m 最大 {meta['wind_max_10m_ms']} m/s ｜ "
        f"70m 輪轂最大 {meta['wind_max_70m_ms']} m/s ｜ 總日照 {meta['sunshine_total_hr']} hr"
    )

elif data_source == "內建四季典型情境":
    scen_name = st.sidebar.selectbox("選擇典型季節情境", list(BUILTIN_SCENARIOS.keys()))
    scen = BUILTIN_SCENARIOS[scen_name]
    sim_month = st.sidebar.slider("模擬月份（影響太陽仰角）", 1, 12, scen["month"])
    default_season = scen["default_season"]
    months = [sim_month] * 24
    wind_base = list(scen["wind"])
    sun_base = list(scen["sunshine"])

    if available_models:
        use_ai = st.sidebar.checkbox("套用 AI 氣象模型 v3 推論", value=True)
        if use_ai:
            model_choice = st.sidebar.selectbox("AI 模型引擎", available_models)
            wind_base, sun_base = run_ai_inference(wind_base, sun_base, sim_month, model_choice)
            source_badge = f"內建情境 + AI 模型 ({model_choice})"
        else:
            source_badge = f"內建觀測情境 ({scen_name})"
    else:
        st.sidebar.info("尚未偵測到 `artifacts_wind_v3/` 與 `artifacts_sunshine_v3/`，目前直接使用情境數據模擬。")
        source_badge = f"內建觀測情境 ({scen_name})"

elif data_source == "本地明日 AI 預報 (artifacts/...csv)":
    fc_df = pd.read_csv(default_csv)
    sim_month = st.sidebar.slider("模擬月份", 1, 12, pd.Timestamp.now().month)
    default_season = "summer" if 5 <= sim_month <= 9 else "winter"
    months, hours, wind_base, sun_base, custom_load_kw = parse_uploaded_csv(fc_df, sim_month)
    source_badge = f"本地即時預報 ({default_csv.name})"

elif data_source == "範例明日預報 CSV":
    fc_df = pd.read_csv(sample_csv)
    sim_month = st.sidebar.slider("模擬月份", 1, 12, 10)
    default_season = "winter"
    months, hours, wind_base, sun_base, custom_load_kw = parse_uploaded_csv(fc_df, sim_month)
    source_badge = "範例明日預報 CSV"

else:
    uploaded = st.sidebar.file_uploader(
        "上傳預報 CSV（相容 pred_wind_speed/pred_sunshine 或 wind_speed/sunshine）",
        type=["csv"],
    )
    sim_month = st.sidebar.slider("模擬月份", 1, 12, pd.Timestamp.now().month)
    default_season = "summer" if 5 <= sim_month <= 9 else "winter"
    if uploaded is not None:
        fc_df = pd.read_csv(uploaded)
        try:
            months, hours, wind_base, sun_base, custom_load_kw = parse_uploaded_csv(fc_df, sim_month)
            source_badge = f"上傳檔案 ({uploaded.name})"
        except ValueError as err:
            st.sidebar.error(str(err))
            source_badge = "預設秋季情境（CSV 格式錯誤退回）"
    else:
        st.sidebar.warning("請上傳 CSV，目前先以預設秋季情境顯示。")
        source_badge = "預設秋季情境"

season_choice = st.sidebar.selectbox(
    "負載季節曲線（金門傍晚 17~21 時尖峰）",
    ["summer", "winter"],
    index=0 if default_season == "summer" else 1,
    format_func=lambda s: "夏季尖峰負載 (summer)" if s == "summer" else "冬季負載 (winter)",
)

st.sidebar.markdown("---")
st.sidebar.subheader("3. What-If 壓力測試倍率")
wind_scale = st.sidebar.slider("風速倍率 (Wind Scale)", 0.0, 3.0, 1.0, 0.05)
sun_scale = st.sidebar.slider("日照倍率 (Sunshine Scale)", 0.0, 1.5, 1.0, 0.05)
load_scale = st.sidebar.slider("負載倍率 (Load Scale)", 0.5, 2.0, 1.0, 0.05)
typhoon_gust = st.sidebar.checkbox("強制疊加午後颱風切機 (12~16 時 28 m/s)", value=False)

st.sidebar.markdown("---")
st.sidebar.subheader(f"4. 硬體配置 ({p_unit} / {e_unit})")
if mode_key == "kinmen_island":
    wind_rated_disp = st.sidebar.slider("風機額定容量 (MW)", 0.0, 20.0, float(preset_cfg.wind_rated_kw / div), 0.5)
    pv_rated_disp = st.sidebar.slider("全島光電容量 (MW)", 0.0, 60.0, float(preset_cfg.pv_rated_kw / div), 1.0)
    bess_cap_disp = st.sidebar.slider("儲能電池容量 (MWh)", 1.0, 60.0, float(preset_cfg.bess_cap_kwh / div), 1.0)
    bess_max_disp = st.sidebar.slider("儲能最大功率 (MW)", 0.5, 25.0, float(preset_cfg.bess_max_kw / div), 0.5)
    diesel_min_disp = st.sidebar.slider("最低柴油基載 (MW)", 0.0, 15.0, float(preset_cfg.diesel_min_kw / div), 0.5)
else:
    wind_rated_disp = st.sidebar.slider("風機額定容量 (kW)", 0.0, 300.0, float(preset_cfg.wind_rated_kw), 10.0)
    pv_rated_disp = st.sidebar.slider("光電額定容量 (kW)", 0.0, 400.0, float(preset_cfg.pv_rated_kw), 10.0)
    bess_cap_disp = st.sidebar.slider("儲能電池容量 (kWh)", 50.0, 1200.0, float(preset_cfg.bess_cap_kwh), 50.0)
    bess_max_disp = st.sidebar.slider("儲能最大功率 (kW)", 30.0, 400.0, float(preset_cfg.bess_max_kw), 10.0)
    diesel_min_disp = st.sidebar.slider("最低柴油基載 (kW)", 0.0, 50.0, float(preset_cfg.diesel_min_kw), 5.0)

init_soc_pct = st.sidebar.slider("初始電量 SoC (%)", 15, 90, 50, 5)

with st.sidebar.expander("進階物理與成本參數"):
    hub_height_m = st.number_input("風機輪轂高度 (m)", 10.0, 120.0, float(preset_cfg.hub_height_m), 5.0)
    v_in = st.number_input("切入風速 v_in (m/s)", 1.0, 6.0, float(preset_cfg.v_in), 0.5)
    v_rated = st.number_input("額定風速 v_rated (m/s)", 8.0, 16.0, float(preset_cfg.v_rated), 0.5)
    v_out = st.number_input("切出風速 v_out (m/s)", 18.0, 35.0, float(preset_cfg.v_out), 1.0)
    pv_pr = st.slider("光電系統效率 PR", 0.50, 0.95, float(preset_cfg.pv_pr), 0.01)
    eta_c = st.slider("電池充電效率", 0.75, 0.99, float(preset_cfg.eta_c), 0.01)
    eta_d = st.slider("電池放電效率", 0.75, 0.99, float(preset_cfg.eta_d), 0.01)
    soc_min = st.slider("SoC 下限", 0.05, 0.30, float(preset_cfg.soc_min), 0.05)
    soc_max = st.slider("SoC 上限", 0.70, 1.00, float(preset_cfg.soc_max), 0.05)
    diesel_cost = st.number_input("柴油發電成本 (TWD/kWh)", 1.0, 20.0, float(preset_cfg.diesel_cost_twd_per_kwh), 0.5)
    ren_warn_pct = st.slider("孤島綠電滲透率警戒線 (%)", 15.0, 80.0, float(preset_cfg.ren_penetration_warn_pct), 5.0)

cfg = MicrogridConfig(
    mode_name=mode_key,
    display_unit=p_unit,
    wind_rated_kw=float(wind_rated_disp * div),
    hub_height_m=float(hub_height_m),
    v_in=float(v_in),
    v_rated=float(v_rated),
    v_out=float(v_out),
    pv_rated_kw=float(pv_rated_disp * div),
    pv_pr=float(pv_pr),
    bess_cap_kwh=float(bess_cap_disp * div),
    bess_max_kw=float(bess_max_disp * div),
    eta_c=float(eta_c),
    eta_d=float(eta_d),
    soc_min=float(soc_min),
    soc_max=float(soc_max),
    diesel_min_kw=float(diesel_min_disp * div),
    diesel_cost_twd_per_kwh=float(diesel_cost),
    ren_penetration_warn_pct=float(ren_warn_pct),
)

# ==================== Main Simulation ====================
weather_df = build_weather_df(
    months=months,
    hours=hours,
    wind_vals=wind_base,
    sun_vals=sun_base,
    wind_scale=wind_scale,
    sun_scale=sun_scale,
    typhoon_gust=typhoon_gust,
)

base_load_kw = custom_load_kw if (custom_load_kw is not None and len(custom_load_kw) >= 24) else get_load_profile_kw(mode_key, season=season_choice)
load_profile_kw = [float(v) * float(load_scale) for v in base_load_kw]

sim_df, kpi = run_dispatch_simulation(
    weather_df=weather_df,
    cfg=cfg,
    load_profile_kw=load_profile_kw,
    season=season_choice,
    init_soc=init_soc_pct / 100.0,
    strategy=strategy_key,
)

st.title("⚡ 金門微電網 AI 氣象預測與調度沙盒 v3.1")
st.caption(
    f"資料來源：{source_badge} ｜ 尺度：{mode_choice_label} ｜ 負載：{season_choice} ｜ "
    f"策略：{strategy_key} ｜ 配置：風機 {wind_rated_disp:g} {p_unit} / 光電 {pv_rated_disp:g} {p_unit} / 儲能 {bess_cap_disp:g} {e_unit}"
)

if scenario_note:
    st.info(scenario_note)

if kpi["grid_alert_hours"] > 0:
    st.warning(
        f"⚠️ 孤島電網穩定警示：本日有 **{kpi['grid_alert_hours']} 小時** 再生能源瞬時滲透率超過 "
        f"{cfg.ren_penetration_warn_pct:.0f}%（最高達 {kpi['max_ren_penetration_pct']:.1f}%），建議強化儲能調頻與旋轉備轉。"
    )

# KPI Row 1
r1 = st.columns(4)
r1[0].metric("綠能自給率", f"{kpi['green_self_sufficiency_pct']:.1f} %")
r1[1].metric("全日總負載", f"{kpi['total_load']:.2f} {e_unit}")
r1[2].metric(
    "風光總發電",
    f"{kpi['total_wind'] + kpi['total_solar']:.2f} {e_unit}",
    f"風 {kpi['total_wind']:.2f} / 光 {kpi['total_solar']:.2f}",
)
r1[3].metric(
    "柴油 / 備援發電",
    f"{kpi['total_diesel']:.2f} {e_unit}",
    f"尖峰 {kpi['peak_diesel']:.2f} {p_unit}",
    delta_color="inverse",
)

# KPI Row 2
r2 = st.columns(4)
r2[0].metric("綠電棄電量", f"{kpi['total_curtail']:.2f} {e_unit}", f"棄電率 {kpi['curtailment_pct']:.1f}%", delta_color="off")
r2[1].metric("最高綠電滲透率", f"{kpi['max_ren_penetration_pct']:.1f} %", f"警戒時數 {kpi['grid_alert_hours']} hr", delta_color="off")
r2[2].metric("估算柴油成本", f"NT$ {kpi['diesel_cost_twd']:,.0f}", f"碳排 {kpi['diesel_co2_tons']:.2f} tCO₂", delta_color="off")
r2[3].metric("電池最低 SoC", f"{kpi['min_soc_pct']:.1f} %", f"期末 {sim_df['soc_pct'].iloc[-1]:.1f}%")

tab1, tab2, tab3, tab4 = st.tabs([
    "📊 24 小時調度與 SoC",
    "⚔️ 策略與預報對照",
    "🧪 多情境壓測對照表",
    "🗺️ 金門場址與儲能掃描",
])

with tab1:
    fig_main = plot_dispatch_and_soc(sim_df, cfg, kpi)
    st.pyplot(fig_main)
    plt.close(fig_main)

    with st.expander("檢視輸入風速（含輪轂換算）與日照曲線", expanded=False):
        fig_wx = plot_weather_inputs(sim_df, cfg)
        st.pyplot(fig_wx)
        plt.close(fig_wx)

    st.subheader(f"每小時調度明細（功率單位：{p_unit}）")
    st.dataframe(sim_df, use_container_width=True, hide_index=True)

    csv_bytes = sim_df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "⬇️ 下載本次模擬明細 CSV",
        data=csv_bytes,
        file_name=f"kinmen_v3_1_{mode_key}_{strategy_key}.csv",
        mime="text/csv",
    )

with tab2:
    st.subheader("1. 即時反應 (reactive) vs. AI 預測式傍晚削峰 (predictive)")
    df_react, k_react = run_dispatch_simulation(
        weather_df=weather_df, cfg=cfg, load_profile_kw=load_profile_kw,
        season=season_choice, init_soc=init_soc_pct / 100.0, strategy="reactive",
    )
    df_pred, k_pred = run_dispatch_simulation(
        weather_df=weather_df, cfg=cfg, load_profile_kw=load_profile_kw,
        season=season_choice, init_soc=init_soc_pct / 100.0, strategy="predictive",
    )

    cmp_table = pd.DataFrame([
        {
            "調度策略": "即時反應 (reactive)",
            "綠能自給率 (%)": k_react["green_self_sufficiency_pct"],
            f"柴油總量 ({e_unit})": k_react["total_diesel"],
            f"尖峰柴油 ({p_unit})": k_react["peak_diesel"],
            f"棄電量 ({e_unit})": k_react["total_curtail"],
            "最低 SoC (%)": k_react["min_soc_pct"],
            "柴油成本 (TWD)": int(k_react["diesel_cost_twd"]),
            "碳排放 (tCO₂)": k_react["diesel_co2_tons"],
        },
        {
            "調度策略": "AI 預測式 (predictive)",
            "綠能自給率 (%)": k_pred["green_self_sufficiency_pct"],
            f"柴油總量 ({e_unit})": k_pred["total_diesel"],
            f"尖峰柴油 ({p_unit})": k_pred["peak_diesel"],
            f"棄電量 ({e_unit})": k_pred["total_curtail"],
            "最低 SoC (%)": k_pred["min_soc_pct"],
            "柴油成本 (TWD)": int(k_pred["diesel_cost_twd"]),
            "碳排放 (tCO₂)": k_pred["diesel_co2_tons"],
        },
    ])
    st.dataframe(cmp_table, use_container_width=True, hide_index=True)

    fig_st, (ax_d, ax_s) = plt.subplots(2, 1, figsize=(10.2, 5.6), sharex=True)
    ax_d.plot(df_react["step"], df_react["p_diesel"], color="#64748B", linewidth=2.0, marker="o", markersize=3.5, label=f"Reactive Diesel ({p_unit})")
    ax_d.plot(df_pred["step"], df_pred["p_diesel"], color="#2563EB", linewidth=2.2, linestyle="--", marker="s", markersize=3.5, label=f"Predictive Diesel ({p_unit})")
    ax_d.axvspan(17, 21, color="#FEF3C7", alpha=0.45, label="Evening Peak (17~21h)")
    ax_d.set_ylabel(f"Diesel ({p_unit})")
    ax_d.set_title("Strategy Comparison: Diesel Output & Battery SoC")
    ax_d.legend(loc="upper left", fontsize=8.5)
    ax_d.grid(alpha=0.28)

    ax_s.plot(df_react["step"], df_react["soc_pct"], color="#64748B", linewidth=2.0, marker="o", markersize=3.5, label="Reactive SoC (%)")
    ax_s.plot(df_pred["step"], df_pred["soc_pct"], color="#0D9488", linewidth=2.2, linestyle="--", marker="s", markersize=3.5, label="Predictive SoC (%)")
    ax_s.axvspan(17, 21, color="#FEF3C7", alpha=0.45)
    ax_s.set_xlabel("Hour (UTC+8)")
    ax_s.set_ylabel("SoC (%)")
    ax_s.set_ylim(0, 100)
    ax_s.legend(loc="upper right", fontsize=8.5)
    ax_s.grid(alpha=0.28)
    plt.tight_layout()
    st.pyplot(fig_st)
    plt.close(fig_st)

    if official_compare_df is not None and {"obs_wind_speed", "ai_wind_speed"}.issubset(official_compare_df.columns):
        st.markdown("---")
        st.subheader("2. 官方情境：歷史實測值 vs. AI v3 預報值誤差影響")
        df_obs_w = build_weather_df(
            official_compare_df["month"].tolist(),
            official_compare_df["hour"].tolist(),
            official_compare_df["obs_wind_speed"].tolist(),
            official_compare_df["obs_sunshine"].tolist(),
            wind_scale=wind_scale,
            sun_scale=sun_scale,
        )
        df_ai_w = build_weather_df(
            official_compare_df["month"].tolist(),
            official_compare_df["hour"].tolist(),
            official_compare_df["ai_wind_speed"].tolist(),
            official_compare_df["ai_sunshine"].tolist(),
            wind_scale=wind_scale,
            sun_scale=sun_scale,
        )
        _, k_obs = run_dispatch_simulation(df_obs_w, cfg, load_profile_kw=load_profile_kw, season=season_choice, init_soc=init_soc_pct / 100.0, strategy=strategy_key)
        _, k_ai = run_dispatch_simulation(df_ai_w, cfg, load_profile_kw=load_profile_kw, season=season_choice, init_soc=init_soc_pct / 100.0, strategy=strategy_key)
        err_df = pd.DataFrame([
            {"輸入來源": "歷史實測 (obs)", "綠能自給率 (%)": k_obs["green_self_sufficiency_pct"], f"風電 ({e_unit})": k_obs["total_wind"], f"光電 ({e_unit})": k_obs["total_solar"], f"柴油 ({e_unit})": k_obs["total_diesel"], "柴油成本 (TWD)": int(k_obs["diesel_cost_twd"])},
            {"輸入來源": "AI v3 預報 (ai)", "綠能自給率 (%)": k_ai["green_self_sufficiency_pct"], f"風電 ({e_unit})": k_ai["total_wind"], f"光電 ({e_unit})": k_ai["total_solar"], f"柴油 ({e_unit})": k_ai["total_diesel"], "柴油成本 (TWD)": int(k_ai["diesel_cost_twd"])},
        ])
        st.dataframe(err_df, use_container_width=True, hide_index=True)

with tab3:
    st.markdown(f"以目前硬體配置（**{mode_choice_label}**）自動執行 **5 組壓力測試情境**，快速評估孤島電網韌性：")
    stress_cases = [
        ("基準情境 (Baseline)", wind_base, sun_base, cfg, 1.0, 1.0, 1.0, False),
        ("無風陰雨壓測 (Dunkelflaute)", wind_base, sun_base, cfg, 0.3, 0.2, 1.0, False),
        ("用電尖峰 +30% (Load Surge)", wind_base, sun_base, cfg, 1.0, 1.0, 1.3, False),
        ("午後颱風切機 (12~16時 28 m/s)", wind_base, [s * 0.2 if 12 <= h <= 16 else s for h, s in zip(hours, sun_base)], cfg, 1.0, 1.0, 1.0, True),
        ("儲能擴容 2 倍 (BESS x2)", wind_base, sun_base, replace(cfg, bess_cap_kwh=cfg.bess_cap_kwh * 2.0), 1.0, 1.0, 1.0, False),
    ]

    summary_rows = []
    for name, w_s, s_s, c_case, ws, ss, ls, tg in stress_cases:
        wdf_case = build_weather_df(months, hours, w_s, s_s, wind_scale=ws, sun_scale=ss, typhoon_gust=tg)
        lp_case = [v * ls for v in base_load_kw]
        _, k = run_dispatch_simulation(
            weather_df=wdf_case, cfg=c_case, load_profile_kw=lp_case,
            season=season_choice, init_soc=init_soc_pct / 100.0, strategy=strategy_key,
        )
        summary_rows.append({
            "測試情境": name,
            "綠能自給率 (%)": k["green_self_sufficiency_pct"],
            f"風光發電 ({e_unit})": round(k["total_wind"] + k["total_solar"], 2),
            f"柴油備援 ({e_unit})": k["total_diesel"],
            f"尖峰柴油 ({p_unit})": k["peak_diesel"],
            f"棄電量 ({e_unit})": k["total_curtail"],
            "警戒時數 (hr)": k["grid_alert_hours"],
            "柴油成本 (TWD)": int(k["diesel_cost_twd"]),
        })

    stress_df = pd.DataFrame(summary_rows)
    st.dataframe(stress_df, use_container_width=True, hide_index=True)

    fig_cmp, ax_c = plt.subplots(figsize=(10, 3.8))
    x = np.arange(len(stress_df))
    w_bar = 0.26
    ax_c.bar(x - w_bar, stress_df[f"風光發電 ({e_unit})"], width=w_bar, color="#3B82F6", label=f"Renewable Gen ({e_unit})")
    ax_c.bar(x, stress_df[f"柴油備援 ({e_unit})"], width=w_bar, color="#94A3B8", label=f"Diesel Backup ({e_unit})")
    ax_c.bar(x + w_bar, stress_df[f"棄電量 ({e_unit})"], width=w_bar, color="#EF4444", alpha=0.8, label=f"Curtailment ({e_unit})")
    ax_c.set_xticks(x)
    ax_c.set_xticklabels(["Baseline", "Dunkelflaute", "Load +30%", "Typhoon Cutout", "BESS x2"])
    ax_c.set_ylabel(f"Energy ({e_unit})")
    ax_c.set_title("Multi-Scenario Stress Test Comparison")
    ax_c.legend()
    ax_c.grid(axis="y", alpha=0.28)
    plt.tight_layout()
    st.pyplot(fig_cmp)
    plt.close(fig_cmp)

with tab4:
    st.subheader("金門孤島數位孿生 5 大真實場址")
    nodes_df = pd.DataFrame(KINMEN_NODES)
    col_m1, col_m2 = st.columns([1.2, 1.0])
    with col_m1:
        st.map(nodes_df[["lat", "lon"]], zoom=11)
    with col_m2:
        st.dataframe(
            nodes_df[["name", "type", "lat", "lon", "capacity_desc"]].rename(
                columns={"name": "場址名稱", "type": "類型", "lat": "緯度", "lon": "經度", "capacity_desc": "容量／角色說明"}
            ),
            use_container_width=True,
            hide_index=True,
        )

    st.markdown("---")
    st.subheader(f"儲能容量敏感度掃描 ({e_unit})")
    caps_disp = [4, 8, 11.8, 16, 24, 32, 48, 60] if mode_key == "kinmen_island" else [100, 200, 300, 400, 600, 800, 1000, 1200]
    sweep_rows = []
    for cap in caps_disp:
        c_sw = replace(cfg, bess_cap_kwh=float(cap * div))
        _, k = run_dispatch_simulation(
            weather_df=weather_df, cfg=c_sw, load_profile_kw=load_profile_kw,
            season=season_choice, init_soc=init_soc_pct / 100.0, strategy=strategy_key,
        )
        sweep_rows.append({
            f"BESS 容量 ({e_unit})": cap,
            "綠能自給率 (%)": k["green_self_sufficiency_pct"],
            f"柴油備援 ({e_unit})": k["total_diesel"],
            f"棄電量 ({e_unit})": k["total_curtail"],
            "最低 SoC (%)": k["min_soc_pct"],
            "柴油成本 (TWD)": int(k["diesel_cost_twd"]),
        })
    sweep_df = pd.DataFrame(sweep_rows)

    fig_sw, ax_s1 = plt.subplots(figsize=(10, 3.9))
    cap_col = f"BESS 容量 ({e_unit})"
    ax_s1.plot(sweep_df[cap_col], sweep_df["綠能自給率 (%)"], color="#10B981", linewidth=2.4, marker="o", label="Self-Sufficiency (%)")
    ax_s1.set_xlabel(f"BESS Capacity ({e_unit})")
    ax_s1.set_ylabel("Self-Sufficiency (%)", color="#10B981")
    ax_s1.set_ylim(0, 105)
    ax_s1.grid(alpha=0.28)

    ax_s2 = ax_s1.twinx()
    ax_s2.plot(sweep_df[cap_col], sweep_df[f"棄電量 ({e_unit})"], color="#EF4444", linewidth=2.0, linestyle="--", marker="s", label=f"Curtailment ({e_unit})")
    ax_s2.plot(sweep_df[cap_col], sweep_df[f"柴油備援 ({e_unit})"], color="#64748B", linewidth=2.0, linestyle=":", marker="^", label=f"Diesel Backup ({e_unit})")
    ax_s2.set_ylabel(f"Energy ({e_unit})")

    ax_s1.set_title("BESS Capacity Sizing Sweep")
    l1, lb1 = ax_s1.get_legend_handles_labels()
    l2, lb2 = ax_s2.get_legend_handles_labels()
    ax_s1.legend(l1 + l2, lb1 + lb2, loc="center right")
    plt.tight_layout()
    st.pyplot(fig_sw)
    plt.close(fig_sw)

    st.dataframe(sweep_df, use_container_width=True, hide_index=True)
