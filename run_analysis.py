"""Command-line run: download data, evaluate models, write charts + metrics to outputs/."""
import json

import pandas as pd
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import roadrisk as rr
import lamap
import lamiles as lm
import whorisk as wh
import whhurt as hh
import yeartrend as yt
import severitychange as scv
import recording as rc
import urbanrural as ur
import lightcond as lc
import weather as wx
import roadclass as rcl
import weekday as wd
import adjusted as adj
import casualtymode as cm
import exposure as ex
import monthly as mo
import monthmix as mmx
import nightroad as nr
import vehcount as vch
import junction as jx
import policeforce as pfmod

OUT = Path(__file__).parent / "outputs"


def main():
    OUT.mkdir(exist_ok=True)
    d = rr.load()
    train, test = rr.split_by_year(d)
    res = rr.evaluate(train, test)
    metrics = {k: v for k, v in res.items() if k != "models"}
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

    g = rr.ksi_rate_by(d, "speed_limit")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.errorbar(g["speed_limit"].astype(str), g["rate"] * 100,
                yerr=[(g["rate"] - g["low"]) * 100, (g["high"] - g["rate"]) * 100], fmt="o", capsize=4)
    ax.set_xlabel("Speed limit (mph)"); ax.set_ylabel("% of collisions fatal/serious")
    ax.set_title("Severity share by speed limit (95% CI)"); fig.tight_layout(); fig.savefig(OUT / "ksi_by_speed.png", dpi=130)

    h = rr.ksi_rate_by(d, "hour", min_n=50)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(h["hour"], h["rate"] * 100, marker="o"); ax.fill_between(h["hour"], h["low"] * 100, h["high"] * 100, alpha=.2)
    ax.set_xlabel("Hour of day"); ax.set_ylabel("% fatal/serious"); ax.set_title("Severity share by hour")
    fig.tight_layout(); fig.savefig(OUT / "ksi_by_hour.png", dpi=130)

    cmap = lamap.current_code_map(lamap.download_lookup())
    rates, dropped = lamap.severity_by_authority(d, cmap)
    lamap.draw_map(rates, lamap.download_boundaries(), OUT / "ksi_by_authority.png")
    print(f"local-authority map: {rates['enough'].sum()} authorities coloured, "
          f"{(~rates['enough']).sum()} grey, {dropped} rows with no matching authority")

    hwy = lm.county_map(lm.download_county_lookup())
    la_miles = lm.traffic_miles(lm.download_traffic())
    per_mile_la = lm.ksi_per_mile_by_authority(rates, hwy, la_miles)
    lm.draw_map(per_mile_la, lm.download_ctyua_boundaries(), OUT / "ksi_per_mile_by_authority.png")
    hi = per_mile_la[per_mile_la["enough"]].nlargest(1, "rate").iloc[0]
    print(f"per-mile map: {per_mile_la['enough'].sum()} highway authorities coloured; "
          f"highest {hi['authority']} {hi['rate']:.0f} per billion miles")

    cas = wh.load_casualties()
    veh = wh.load_vehicles()
    coll_labels = wh.load_collision_labels()
    age = wh.fatal_share_by_age_band(cas)
    wh.chart_age(age, OUT / "who_fatal_share_by_age.png")
    involved = wh.ksi_by_vehicle_involvement(coll_labels, veh)
    wh.chart_vehicles(involved, OUT / "who_ksi_by_vehicle.png")
    print(f"who: {len(age)} age bands, {len(involved)} vehicle groups; "
          f"oldest band fatal share {age.iloc[-1]['rate']:.1%}")

    mix = hh.share_by_group(hh.load_casualty_groups())
    hh.chart_mix(mix, OUT / "who_hurt_casualty_mix.png")
    lon_ped = mix[(mix["area"] == "London") & (mix["group"] == "Pedestrian")].iloc[0]
    print(f"hurt: London pedestrians {lon_ped['rate']:.1%} of KSI casualties")

    trend = yt.yearly_table()
    yt.chart_trend(trend, OUT / "year_trend.png")

    change = pd.concat([scv.yearly_pairs(), scv.group_pairs()], ignore_index=True)
    scv.chart(change, OUT / "severity_change.png")
    change_summary = scv.summary(change)
    print(f"severity change: {change_summary['distinguishable']} of {change_summary['comparisons']} "
          f"comparisons exclude zero")
    print(f"trend: per-mile KSI {trend.iloc[0]['per_bvm']:.1f} -> "
          f"{trend.iloc[-1]['per_bvm']:.1f} per billion miles, "
          f"{trend.iloc[0]['year']}-{trend.iloc[-1]['year']}")

    rec = rc.recording_table(rc.load_flagged())
    rc.chart_recording(rec, OUT / "recording_change.png")
    ib = rec[(rec["year"] == rec["year"].max()) & (rec["injury_based"] == 1)].iloc[0]
    off = rec[(rec["year"] == rec["year"].max()) & (rec["injury_based"] == 0)].iloc[0]
    print(f"recording: injury-based share {ib['adoption']:.0%}; "
          f"KSI share {ib['ksi_share']:.1%} injury-based vs {off['ksi_share']:.1%} officer")

    ur_col = ur.load_collisions()
    ur.chart_urbanrural(ur.area_table(ur_col), ur.speed_table(ur_col),
                        OUT / "urban_rural_severity.png")
    latest = ur.area_table(ur_col)
    latest = latest[latest["year"] == latest["year"].max()]
    rur = latest[latest["area"] == "Rural"].iloc[0]
    urb = latest[latest["area"] == "Urban"].iloc[0]
    print(f"urban/rural: KSI share {rur['ksi_share']:.1%} rural vs "
          f"{urb['ksi_share']:.1%} urban ({int(latest['year'].iloc[0])})")

    lc_col = lc.load_collisions()
    lc_all = lc.light_table(lc_col)
    lc.chart_light(lc_all, lc.light_table(lc_col, by_area=True), OUT / "light_conditions.png")
    lc_i = lc_all.set_index("light")["ksi_share"]
    print(f"light: KSI share {lc_i['Daylight']:.1%} daylight vs "
          f"{lc_i['Dark, lights unlit or none']:.1%} dark unlit")

    wx_col = wx.load_collisions()
    wx_w = wx.share_table(wx_col, "weather", wx.WEATHER_ORDER)
    wx_s = wx.share_table(wx_col, "surface", wx.SURFACE_ORDER)
    wx.chart_weather(wx_w, wx_s, OUT / "weather_severity.png")
    print(f"weather: KSI share {wx_w['ksi_share'].min():.1%} to {wx_w['ksi_share'].max():.1%} across weather groups")

    rc_col = rcl.load_collisions()
    rc_all = rcl.class_table(rc_col)
    rcl.chart_roadclass(rc_all, rcl.class_table(rc_col, by_area=True), OUT / "road_class_severity.png")
    rc_i = rc_all.set_index("road_class")["ksi_share"]
    print(f"road class: KSI share {rc_i['B road']:.1%} B roads vs {rc_i['Motorway']:.1%} motorways")

    wd_col = wd.load_collisions()
    wd_t = wd.day_table(wd_col)
    wd.chart_weekday(wd_t, OUT / "weekday_severity.png")
    wd_i = wd_t.set_index("day")["ksi_share"]
    print(f"weekday: KSI share {wd_i['Sun']:.1%} Sunday vs {wd_i['Tue']:.1%} Tuesday")

    adj_col = adj.load_collisions()
    adj_y = adj.year_table(adj_col)
    adj.chart_adjusted(adj_y, adj.system_table(adj_col), OUT / "adjusted_severity.png")
    print(f"adjusted: serious share rose {adj.rise(adj_y, 'raw'):+.2f} pts raw, "
          f"{adj.rise(adj_y, 'adjusted'):+.2f} pts after DfT adjustment")

    cm_cas = cm.load_casualties()
    cm_t = cm.mode_table(cm_cas)
    cm.chart_modes(cm_t, OUT / "casualty_mode_severity.png")
    print("casualty mode: KSI share " + ", ".join(f"{g} {s:.1%}" for g, s in zip(cm_t["group"], cm_t["ksi_share"])))

    pf_ksi = pfmod.force_ksi_table(pfmod.load_collisions())
    pf_rec = pfmod.force_recording_table(pfmod.load_flagged())
    pfmod.chart_forces(pf_ksi, pf_rec, OUT / "police_force_recording.png")
    print(f"police forces: {len(pf_ksi)} forces, rank correlation with adoption "
          f"{pfmod.rank_correlation(pf_ksi, pf_rec):+.2f}")

    mo_col = mo.load_collisions()
    mo_t = mo.month_table(mo_col)
    mo.chart_months(mo_t, OUT / "monthly_severity.png")
    mo_i = mo_t.set_index("name")["ksi_share"]
    print(f"monthly: volume {int(mo_t['collisions'].min()):,} (Feb) to "
          f"{int(mo_t['collisions'].max()):,} (Nov); KSI share {mo_i.min():.1%} (Jan) "
          f"to {mo_i.max():.1%} (Aug)")

    mm_cas = mmx.load_casualties()
    mm_vru = mmx.vru_table(mm_cas)
    mm_mg = mmx.month_group_table(mm_cas)
    mmx.chart_mix(mm_vru, mm_mg, OUT / "monthly_casualty_mix.png")
    mm_d = mmx.decompose(mm_cas)
    print(f"month mix: Jan-to-Aug rise {mm_d['rise']:.1%} = mix {mm_d['mix']:.1%} "
          f"+ within-group {mm_d['within']:.1%}")

    nr_t = nr.night_table(nr.load_collisions())
    nr.chart_nightroad(nr_t, OUT / "night_road_class.png")
    nr_p = nr.premium_table(nr_t)
    print("night x road class: unlit gap " + ", ".join(
        f"{r['road_class']} {r['unlit_gap_pts']:+.0f} pts" for _, r in nr_p.iterrows()))

    vch_t = vch.count_table(vch.load_collisions())
    vch.chart_vehcount(vch_t, OUT / "vehicle_count_severity.png")
    vch_g = vch.gap_table(vch_t)
    print("vehicle count: single-vehicle premium " + ", ".join(
        f"{r['area']} {r['single_gap_pts']:+.0f} pts" for _, r in vch_g.iterrows()))

    jx_t = jx.junction_table(jx.load_collisions())
    jx.chart_junction(jx_t, OUT / "junction_severity.svg")
    jx_i = jx_t.set_index("junction")["ksi_share"]
    print(f"junction: KSI share {jx_i['Roundabout']:.1%} roundabouts vs "
          f"{jx_i['Away from junction']:.1%} away from junctions")

    miles = ex.gb_vehicle_miles()
    per_mile = ex.ksi_per_billion_miles(coll_labels, veh, miles)
    ex.chart_exposure(per_mile, OUT / "who_ksi_per_billion_miles.png")
    top = per_mile.iloc[0]
    print(f"exposure: highest per-mile involvement {top['group']} "
          f"{top['rate']:.0f} per billion miles")

    cal = rr.calibration_table(res["models"]["hgb"], test)
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot(cal["predicted"], cal["observed"], marker="o"); m = max(cal["predicted"].max(), cal["observed"].max())
    ax.plot([0, m], [0, m], "--", color="grey"); ax.set_xlabel("Mean predicted"); ax.set_ylabel("Observed (2023)")
    ax.set_title("Calibration by decile"); fig.tight_layout(); fig.savefig(OUT / "calibration.png", dpi=130)


if __name__ == "__main__":
    main()
