import math
from dataclasses import dataclass
from typing import Literal, Sequence

import pandas as pd

KINMEN_LAT_DEG = 24.44

# 金門數位孿生 5 大真實場址座標（可直接轉 DataFrame 餵給 PyDeck / Folium / st.map）
KINMEN_NODES = [
    {
        "id": "cwa_467110",
        "name": "金門氣象站 (467110)",
        "type": "weather_station",
        "lat": 24.4073,
        "lon": 118.2893,
        "capacity_desc": "CWA 即時觀測錨點",
    },
    {
        "id": "tashan_diesel",
        "name": "塔山發電廠",
        "type": "diesel",
        "lat": 24.4146,
        "lon": 118.2856,
        "capacity_desc": "孤島柴油主力基載與備援",
    },
    {
        "id": "xiaxing_bess",
        "name": "夏興分廠儲能站",
        "type": "bess",
        "lat": 24.4328,
        "lon": 118.4044,
        "capacity_desc": "3.8 MW / 11.8 MWh (鋰電+鈉硫)",
    },
    {
        "id": "jinsha_wind",
        "name": "金沙風力發電站",
        "type": "wind",
        "lat": 24.4960,
        "lon": 118.4450,
        "capacity_desc": "4.0 MW (2 MW × 2, 輪轂 70 m)",
    },
    {
        "id": "jinhu_solar",
        "name": "金湖水庫太陽光電",
        "type": "solar",
        "lat": 24.4260,
        "lon": 118.4310,
        "capacity_desc": "全島太陽光電代表節點 (全縣 22 MW)",
    },
]

# 金門 24 小時典型負載曲線（單位：kW；索引 0~23 對應台灣時間 00:00~23:00）
# 反映金門民生／觀光用電「傍晚 17:00~21:00 下班尖峰」特性
LOAD_PROFILES_KW: dict[str, dict[str, list[float]]] = {
    "kinmen_island": {
        # 夏季：離峰約 26 MW、傍晚尖峰 58 MW
        "summer": [
            32000, 29000, 27000, 26000, 26500, 28000,
            31000, 35000, 39000, 43000, 46000, 48000,
            49000, 49500, 49000, 48500, 50000, 53500,
            56500, 58000, 57000, 52000, 44000, 37000,
        ],
        # 冬季：離峰約 18 MW、傍晚尖峰 35 MW
        "winter": [
            21000, 19500, 18500, 18000, 18200, 19500,
            22000, 25000, 27500, 28500, 28000, 27500,
            27000, 26800, 27000, 27500, 29500, 32500,
            34500, 35000, 33500, 30000, 26000, 23000,
        ],
    },
    "community_kw": {
        # 社區示範微電網（保留金門傍晚尖峰形狀，縮放至 kW 級）
        "summer": [
            62, 56, 52, 50, 51, 55,
            65, 76, 86, 95, 102, 106,
            108, 110, 108, 106, 112, 122,
            128, 130, 125, 112, 92, 74,
        ],
        "winter": [
            46, 42, 40, 39, 40, 43,
            50, 58, 64, 66, 65, 64,
            62, 62, 63, 65, 72, 82,
            88, 90, 84, 74, 62, 52,
        ],
    },
}


@dataclass
class MicrogridConfig:
    """微電網與發電物理參數。

    預設值維持與 v3 完全一致的社區微電網 kW 級參數（確保舊版程式碼零修改直接相容）；
    若要切換為全金門孤島真實尺度 (MW)，請呼叫 get_preset_config('kinmen_island')。
    """

    mode_name: str = "community_kw"
    display_unit: Literal["MW", "kW"] = "kW"

    # 風力發電（v3 預設社區微電網：100 kW、輪轂 30 m）
    wind_rated_kw: float = 100.0
    hub_height_m: float = 30.0
    wind_shear_alpha: float = 0.14
    v_in: float = 3.0
    v_rated: float = 11.5
    v_out: float = 25.0

    # 太陽光電（v3 預設：150 kW）
    pv_rated_kw: float = 150.0
    pv_diffuse_ratio: float = 0.15
    pv_pr: float = 0.80

    # 儲能系統 BESS（v3 預設：300 kWh / 150 kW）
    bess_cap_kwh: float = 300.0
    bess_max_kw: float = 150.0
    eta_c: float = 0.95
    eta_d: float = 0.95
    soc_min: float = 0.15
    soc_max: float = 0.90

    # 孤島柴油機組與電網安全指標（v3 預設 0.0，確保與舊版無基載行為一致）
    diesel_min_kw: float = 0.0
    diesel_cost_twd_per_kwh: float = 4.5
    diesel_co2_kg_per_kwh: float = 0.65
    ren_penetration_warn_pct: float = 30.0

    @property
    def unit_divisor(self) -> float:
        return 1000.0 if self.display_unit == "MW" else 1.0


def get_preset_config(mode: Literal["kinmen_island", "community_kw"] = "kinmen_island") -> MicrogridConfig:
    """快速取得預設場域設定：全金門孤島真實電網 (MW) 或 社區示範微電網 (kW)"""
    if mode == "kinmen_island":
        return MicrogridConfig(
            mode_name="kinmen_island",
            display_unit="MW",
            wind_rated_kw=4000.0,            # 金沙大型風機 4 MW (2 MW × 2)
            hub_height_m=70.0,               # 大型併網風機輪轂高度 70 m
            pv_rated_kw=22000.0,             # 金門全縣併網太陽光電 22 MW
            bess_cap_kwh=11800.0,            # 夏興儲能 11.8 MWh (鋰電+鈉硫)
            bess_max_kw=3800.0,              # 夏興儲能最大充放 3.8 MW
            diesel_min_kw=6000.0,            # 塔山／夏興維持頻率慣量之最低柴油基載 6 MW
            diesel_cost_twd_per_kwh=9.5,     # 離島柴油發電每度估算成本 (新台幣)
        )
    if mode == "community_kw":
        return MicrogridConfig()
    raise ValueError(f"不支援的預設模式: {mode}，請使用 'kinmen_island' 或 'community_kw'")


def get_load_profile_kw(
    mode: Literal["kinmen_island", "community_kw"] = "kinmen_island",
    season: Literal["summer", "winter"] = "summer",
) -> list[float]:
    """取得 24 小時負載曲線（單位：kW）"""
    return list(LOAD_PROFILES_KW[mode][season])


def solar_elevation_factor_kinmen(month: int, hour: int, day: int = 15) -> float:
    """計算金門於 [hour-1, hour] 整點累積區間內之平均有效太陽高度角因子 sin(θ_s)。

    對應氣象署整點觀測定義（如 17:00 代表 16:00~17:00 累積日照），
    修正舊版檢查 hour + 0.5 導致 17:00 提前被判為日落歸零之邊界誤差。
    """
    day_of_year = 30.44 * (month - 1) + day
    lat_rad = math.radians(KINMEN_LAT_DEG)
    decl_rad = math.radians(23.45 * math.sin(math.radians(360.0 / 365.0 * (284.0 + day_of_year))))

    end_hr = 24.0 if hour == 0 else float(hour)
    sample_hrs = (end_hr - 0.875, end_hr - 0.625, end_hr - 0.375, end_hr - 0.125)
    sin_vals = []
    for h_pt in sample_hrs:
        hour_angle_rad = math.radians(15.0 * (h_pt - 12.0))
        sin_alt = (
            math.sin(lat_rad) * math.sin(decl_rad)
            + math.cos(lat_rad) * math.cos(decl_rad) * math.cos(hour_angle_rad)
        )
        sin_vals.append(max(0.0, sin_alt))
    return sum(sin_vals) / len(sin_vals)


def is_daylight_kinmen(month: int, hour: int, day: int = 15) -> bool:
    """判定金門在 [hour-1, hour] 區間內是否處於白天"""
    return solar_elevation_factor_kinmen(month=month, hour=hour, day=day) > 0.0


def wind_speed_to_kw(v10_ms: float, cfg: MicrogridConfig) -> float:
    """將 10 公尺地表風速換算為輪轂高度風速與風機輸出功率 (kW)"""
    v_hub = max(0.0, float(v10_ms)) * ((cfg.hub_height_m / 10.0) ** cfg.wind_shear_alpha)
    if v_hub < cfg.v_in or v_hub >= cfg.v_out:
        return 0.0
    if v_hub >= cfg.v_rated:
        return cfg.wind_rated_kw
    ratio = (v_hub**3 - cfg.v_in**3) / (cfg.v_rated**3 - cfg.v_in**3)
    return cfg.wind_rated_kw * ratio


def sunshine_to_kw(
    sunshine_0_to_1: float,
    month: int,
    hour: int,
    cfg: MicrogridConfig,
    day: int = 15,
) -> float:
    """將 0~1 日照時數換算為太陽光電輸出功率 (kW)"""
    sin_alt = solar_elevation_factor_kinmen(month=month, hour=hour, day=day)
    if sin_alt <= 0.0:
        return 0.0

    s = min(1.0, max(0.0, float(sunshine_0_to_1)))
    irradiance_factor = cfg.pv_diffuse_ratio + (1.0 - cfg.pv_diffuse_ratio) * s
    return cfg.pv_rated_kw * sin_alt * irradiance_factor * cfg.pv_pr


def step_microgrid(
    pred_wind_ms: float,
    pred_sunshine: float,
    month: int,
    hour: int,
    load_kw: float,
    soc_now: float,
    cfg: MicrogridConfig,
    dt_hr: float = 1.0,
    soc_reserve_min: float | None = None,
) -> dict[str, float | bool]:
    """單小時微電網物理發電與儲能／柴油調度計算（保證每小時能量守恆）"""
    p_wind = wind_speed_to_kw(pred_wind_ms, cfg)
    p_solar = sunshine_to_kw(pred_sunshine, month, hour, cfg)
    p_ren = p_wind + p_solar

    diesel_floor = min(max(0.0, cfg.diesel_min_kw), max(0.0, load_kw))
    effective_soc_min = cfg.soc_min if soc_reserve_min is None else max(cfg.soc_min, min(cfg.soc_max, soc_reserve_min))

    p_net = p_ren + diesel_floor - load_kw

    p_chg = p_dis = p_curtail = 0.0
    p_diesel = diesel_floor
    soc_next = soc_now

    if p_net > 0.0:
        max_chg_by_soc = max(0.0, (cfg.soc_max - soc_now) * cfg.bess_cap_kwh / (cfg.eta_c * dt_hr))
        p_chg = min(p_net, cfg.bess_max_kw, max_chg_by_soc)
        if cfg.bess_cap_kwh > 0:
            soc_next = soc_now + (p_chg * cfg.eta_c * dt_hr) / cfg.bess_cap_kwh
        p_curtail = p_net - p_chg
    elif p_net < 0.0:
        p_def = -p_net
        max_dis_by_soc = max(0.0, (soc_now - effective_soc_min) * cfg.bess_cap_kwh * cfg.eta_d / dt_hr)
        p_dis = min(p_def, cfg.bess_max_kw, max_dis_by_soc)
        if cfg.bess_cap_kwh > 0:
            soc_next = soc_now - (p_dis * dt_hr) / (cfg.eta_d * cfg.bess_cap_kwh)
        p_diesel = diesel_floor + (p_def - p_dis)

    ren_penetration_pct = (p_ren / load_kw * 100.0) if load_kw > 0 else 0.0
    grid_alert = ren_penetration_pct >= cfg.ren_penetration_warn_pct
    soc_floor_hit = soc_next <= (cfg.soc_min + 1e-4)

    return {
        "p_wind_kw": round(p_wind, 2),
        "p_solar_kw": round(p_solar, 2),
        "p_ren_total_kw": round(p_ren, 2),
        "load_kw": round(load_kw, 2),
        "p_chg_kw": round(p_chg, 2),
        "p_dis_kw": round(p_dis, 2),
        "p_diesel_kw": round(p_diesel, 2),
        "p_grid_backup_kw": round(p_diesel, 2),  # 向下相容舊欄位名稱
        "p_curtail_kw": round(p_curtail, 2),
        "soc_next": round(soc_next, 4),
        "ren_penetration_pct": round(ren_penetration_pct, 1),
        "grid_stability_alert": grid_alert,
        "soc_floor_hit": soc_floor_hit,
    }


def run_dispatch_simulation(
    weather_df: pd.DataFrame,
    cfg: MicrogridConfig,
    load_profile_kw: Sequence[float] | None = None,
    season: Literal["summer", "winter"] = "summer",
    init_soc: float = 0.50,
    strategy: Literal["reactive", "predictive"] = "reactive",
    evening_peak_hours: tuple[int, ...] = (17, 18, 19, 20, 21),
) -> tuple[pd.DataFrame, dict[str, float | int | str]]:
    """一次跑完多小時（如 24~72 小時）調度模擬，回傳 (逐時結果 DataFrame, 決策 KPI 字典)。"""
    if load_profile_kw is None:
        mode_key = cfg.mode_name if cfg.mode_name in LOAD_PROFILES_KW else "kinmen_island"
        load_profile_kw = get_load_profile_kw(mode_key, season=season)

    soc = max(cfg.soc_min, min(cfg.soc_max, init_soc))
    div = cfg.unit_divisor
    records = []

    for idx, row in weather_df.reset_index(drop=True).iterrows():
        m = int(row["month"])
        h = int(row["hour"]) % 24
        w = float(row["pred_wind_speed"])
        s = float(row["pred_sunshine"])
        load_kw = float(load_profile_kw[h])

        soc_reserve = cfg.soc_min
        if strategy == "predictive" and h not in evening_peak_hours:
            soc_reserve = max(cfg.soc_min, min(cfg.soc_max, 0.70))

        step = step_microgrid(
            pred_wind_ms=w,
            pred_sunshine=s,
            month=m,
            hour=h,
            load_kw=load_kw,
            soc_now=soc,
            cfg=cfg,
            soc_reserve_min=soc_reserve,
        )
        soc = float(step["soc_next"])

        records.append({
            "step": idx,
            "month": m,
            "hour": h,
            "pred_wind_ms": round(w, 2),
            "pred_sunshine": round(s, 2),
            "p_wind": round(float(step["p_wind_kw"]) / div, 3),
            "p_solar": round(float(step["p_solar_kw"]) / div, 3),
            "p_ren_total": round(float(step["p_ren_total_kw"]) / div, 3),
            "load": round(float(step["load_kw"]) / div, 3),
            "p_chg": round(float(step["p_chg_kw"]) / div, 3),
            "p_dis": round(float(step["p_dis_kw"]) / div, 3),
            "p_diesel": round(float(step["p_diesel_kw"]) / div, 3),
            "p_curtail": round(float(step["p_curtail_kw"]) / div, 3),
            "soc_pct": round(soc * 100.0, 1),
            "ren_penetration_pct": step["ren_penetration_pct"],
            "grid_stability_alert": step["grid_stability_alert"],
            "soc_floor_hit": step["soc_floor_hit"],
        })

    sim_df = pd.DataFrame(records)

    total_load_kwh = sim_df["load"].sum() * div
    total_wind_kwh = sim_df["p_wind"].sum() * div
    total_solar_kwh = sim_df["p_solar"].sum() * div
    total_ren_kwh = total_wind_kwh + total_solar_kwh
    total_diesel_kwh = sim_df["p_diesel"].sum() * div
    total_curtail_kwh = sim_df["p_curtail"].sum() * div

    self_suff_pct = ((1.0 - total_diesel_kwh / total_load_kwh) * 100.0) if total_load_kwh > 0 else 0.0
    curtail_pct = (total_curtail_kwh / total_ren_kwh * 100.0) if total_ren_kwh > 0 else 0.0

    kpi: dict[str, float | int | str] = {
        "mode": cfg.mode_name,
        "strategy": strategy,
        "power_unit": cfg.display_unit,
        "energy_unit": "MWh" if cfg.display_unit == "MW" else "kWh",
        "total_load": round(total_load_kwh / div, 2),
        "total_wind": round(total_wind_kwh / div, 2),
        "total_solar": round(total_solar_kwh / div, 2),
        "total_diesel": round(total_diesel_kwh / div, 2),
        "peak_diesel": round(float(sim_df["p_diesel"].max()), 2),
        "total_curtail": round(total_curtail_kwh / div, 2),
        "green_self_sufficiency_pct": round(self_suff_pct, 1),
        "curtailment_pct": round(curtail_pct, 1),
        "max_ren_penetration_pct": round(float(sim_df["ren_penetration_pct"].max()), 1),
        "grid_alert_hours": int(sim_df["grid_stability_alert"].sum()),
        "min_soc_pct": round(float(sim_df["soc_pct"].min()), 1),
        "diesel_cost_twd": round(total_diesel_kwh * cfg.diesel_cost_twd_per_kwh, 0),
        "diesel_co2_tons": round(total_diesel_kwh * cfg.diesel_co2_kg_per_kwh / 1000.0, 2),
    }
    return sim_df, kpi



def run_24h_simulation(
    wind_series: Sequence[float],
    sunshine_series: Sequence[float],
    load_profile: Sequence[float],
    month: int,
    cfg: MicrogridConfig,
    init_soc: float = 0.50,
    wind_scale: float = 1.0,
    sun_scale: float = 1.0,
    load_scale: float = 1.0,
    hours: Sequence[int] | None = None,
    strategy: Literal["reactive", "predictive"] = "reactive",
) -> tuple[pd.DataFrame, dict[str, float]]:
    """向下相容 v3 舊介面的 24 小時模擬函式（底層改用 v3.1 step_microgrid 物理引擎）。"""
    n = min(len(wind_series), len(sunshine_series), len(load_profile))
    hour_list = list(hours) if hours is not None else list(range(n))

    soc = min(cfg.soc_max, max(cfg.soc_min, float(init_soc)))
    evening_peak_hours = (17, 18, 19, 20, 21)
    records = []

    for i in range(n):
        h = int(hour_list[i]) % 24
        w = max(0.0, float(wind_series[i]) * wind_scale)
        s = min(1.0, max(0.0, float(sunshine_series[i]) * sun_scale))
        load = max(0.0, float(load_profile[i]) * load_scale)

        soc_reserve = cfg.soc_min
        if strategy == "predictive" and h not in evening_peak_hours:
            soc_reserve = max(cfg.soc_min, min(cfg.soc_max, 0.70))

        res = step_microgrid(
            pred_wind_ms=w,
            pred_sunshine=s,
            month=month,
            hour=h,
            load_kw=load,
            soc_now=soc,
            cfg=cfg,
            soc_reserve_min=soc_reserve,
        )
        soc = float(res["soc_next"])
        records.append({
            "hour": h,
            "wind_ms": round(w, 2),
            "sunshine": round(s, 2),
            **res,
        })

    sim_df = pd.DataFrame(records)
    total_load = float(sim_df["load_kw"].sum())
    total_wind = float(sim_df["p_wind_kw"].sum())
    total_solar = float(sim_df["p_solar_kw"].sum())
    total_ren = total_wind + total_solar
    total_grid = float(sim_df["p_grid_backup_kw"].sum())
    total_curtail = float(sim_df["p_curtail_kw"].sum())
    total_chg = float(sim_df["p_chg_kw"].sum())
    total_dis = float(sim_df["p_dis_kw"].sum())

    self_suff = (1.0 - total_grid / total_load) * 100.0 if total_load > 0 else 100.0
    curtail_rate = (total_curtail / total_ren) * 100.0 if total_ren > 0 else 0.0

    kpi = {
        "total_load_kwh": round(total_load, 1),
        "wind_gen_kwh": round(total_wind, 1),
        "solar_gen_kwh": round(total_solar, 1),
        "ren_gen_kwh": round(total_ren, 1),
        "grid_backup_kwh": round(total_grid, 1),
        "curtail_kwh": round(total_curtail, 1),
        "bess_chg_kwh": round(total_chg, 1),
        "bess_dis_kwh": round(total_dis, 1),
        "self_sufficiency_pct": round(self_suff, 1),
        "curtail_rate_pct": round(curtail_rate, 1),
        "min_soc_pct": round(float(sim_df["soc_next"].min()) * 100.0, 1),
        "end_soc_pct": round(float(sim_df["soc_next"].iloc[-1]) * 100.0, 1),
        "peak_grid_kw": round(float(sim_df["p_grid_backup_kw"].max()), 1),
        "grid_alert_hours": int(sim_df["grid_stability_alert"].sum()),
        "diesel_cost_twd": round(total_grid * cfg.diesel_cost_twd_per_kwh, 0),
        "diesel_co2_tons": round(total_grid * cfg.diesel_co2_kg_per_kwh / 1000.0, 2),
    }
    return sim_df, kpi

if __name__ == "__main__":
    # 1. 驗證 v3 向下相容（不帶參數預設為原本 kW 社區模式、diesel_min_kw = 0）
    cfg_v3 = MicrogridConfig()
    assert cfg_v3.wind_rated_kw == 100.0 and cfg_v3.diesel_min_kw == 0.0
    print(f"[v3 相容驗證] 預設 MicrogridConfig() -> 模式={cfg_v3.mode_name}, 風機={cfg_v3.wind_rated_kw} kW, 柴油基載={cfg_v3.diesel_min_kw} kW (通過)")

    # 2. 驗證 11 月 17:00 日照邊界修正
    cfg_km = get_preset_config("kinmen_island")
    p17 = sunshine_to_kw(0.50, month=11, hour=17, cfg=cfg_km)
    p19 = sunshine_to_kw(0.50, month=11, hour=19, cfg=cfg_km)
    print(f"[日照邊界驗證] 11月 17:00 (s=0.50) 光電輸出 = {p17/1000:.2f} MW (>0 正常), 19:00 = {p19/1000:.2f} MW (應為 0)")

    # 3. 驗證全金門孤島模式 (MW) 與能量守恆
    demo_weather = pd.DataFrame({
        "month": [11] * 24,
        "hour": list(range(24)),
        "pred_wind_speed": [5.5, 5.2, 5.0, 4.8, 4.7, 5.0, 5.8, 6.5, 7.2, 7.8, 8.2, 8.5,
                            8.6, 8.4, 8.0, 7.5, 6.8, 6.0, 5.4, 5.0, 4.8, 4.7, 4.6, 4.5],
        "pred_sunshine": [0, 0, 0, 0, 0, 0, 0, 0.2, 0.5, 0.7, 0.8, 0.9,
                          0.9, 0.8, 0.7, 0.5, 0.4, 0.3, 0, 0, 0, 0, 0, 0],
    })
    df_react, kpi_react = run_dispatch_simulation(demo_weather, cfg_km, season="winter", init_soc=0.60, strategy="reactive")
    df_pred, kpi_pred = run_dispatch_simulation(demo_weather, cfg_km, season="winter", init_soc=0.60, strategy="predictive")

    diff = (df_react["p_wind"] + df_react["p_solar"] + df_react["p_diesel"] + df_react["p_dis"]) - (
        df_react["load"] + df_react["p_chg"] + df_react["p_curtail"]
    )
    assert diff.abs().max() < 1e-2, f"能量守恆誤差過大: {diff.abs().max()}"

    print(f"[全金門 MW 即時反應] 自給率: {kpi_react['green_self_sufficiency_pct']}% | 尖峰柴油: {kpi_react['peak_diesel']} MW | 警戒時數: {kpi_react['grid_alert_hours']} hr")
    print(f"[全金門 MW AI預測式] 自給率: {kpi_pred['green_self_sufficiency_pct']}% | 尖峰柴油: {kpi_pred['peak_diesel']} MW | 警戒時數: {kpi_pred['grid_alert_hours']} hr")