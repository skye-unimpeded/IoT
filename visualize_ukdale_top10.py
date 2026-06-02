# -*- coding: utf-8 -*-
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd


H5_PATH = Path("ukdale.h5")
OUT_PATH = Path("ukdale_top10_visualization.html")
POINTS = 96


def natural_meter_key(key):
    match = re.fullmatch(r"/building(\d+)/elec/meter(\d+)", key)
    return int(match.group(1)), int(match.group(2))


def extract_power_series(df):
    if isinstance(df, pd.Series):
        series = df
    elif isinstance(df.columns, pd.MultiIndex) and ("power", "active") in df.columns:
        series = df[("power", "active")]
    elif isinstance(df.columns, pd.MultiIndex) and ("power", "apparent") in df.columns:
        series = df[("power", "apparent")]
    elif not isinstance(df.columns, pd.MultiIndex) and "power" in df.columns:
        series = df["power"]
    else:
        series = df.iloc[:, 0]

    if getattr(series.index, "tz", None) is not None:
        series.index = series.index.tz_localize(None)

    return pd.to_numeric(series, errors="coerce").dropna()


def build_visualization():
    if not H5_PATH.exists():
        raise FileNotFoundError("ukdale.h5 not found in current directory")

    with pd.HDFStore(H5_PATH, "r") as store:
        meter_keys = [
            key for key in store.keys()
            if re.fullmatch(r"/building\d+/elec/meter\d+", key)
        ]
        meter_keys = sorted(meter_keys, key=natural_meter_key)
        top10_keys = meter_keys[:10]

        building_counts = Counter(natural_meter_key(key)[0] for key in meter_keys)
        chart_series = []
        stat_rows = []
        time_labels = []

        for key in top10_keys:
            raw = store[key]
            series = extract_power_series(raw).resample("15min").mean().dropna()
            sample = series.head(POINTS)
            building_no, meter_no = natural_meter_key(key)
            name = f"B{building_no}-M{meter_no}"

            if not time_labels:
                time_labels = [ts.strftime("%Y-%m-%d %H:%M") for ts in sample.index]

            values = [round(float(value), 2) for value in sample.values]
            chart_series.append({"name": name, "type": "line", "smooth": True, "symbol": "none", "data": values})
            stat_rows.append({
                "key": key,
                "name": name,
                "rows": int(len(raw)),
                "start": str(raw.index.min()),
                "end": str(raw.index.max()),
                "mean": round(float(series.mean()), 2),
                "max": round(float(series.max()), 2),
                "min": round(float(series.min()), 2),
            })

    overview = {
        "file": str(H5_PATH.resolve()),
        "meter_count": len(meter_keys),
        "building_counts": dict(sorted(building_counts.items())),
        "top10_keys": top10_keys,
        "points": POINTS,
    }

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>UK-DALE 前10个电表可视化</title>
  <script src="https://cdn.jsdelivr.net/npm/echarts@5.5.0/dist/echarts.min.js"></script>
  <style>
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: "Microsoft YaHei", Arial, sans-serif;
      background: #0f172a;
      color: #e2e8f0;
    }}
    .page {{ padding: 22px; max-width: 1400px; margin: 0 auto; }}
    h1 {{ margin: 0 0 8px; font-size: 26px; color: #38bdf8; }}
    .sub {{ color: #94a3b8; margin-bottom: 18px; line-height: 1.6; }}
    .grid {{ display: grid; grid-template-columns: 1fr 360px; gap: 16px; align-items: stretch; }}
    .panel {{
      background: #1e293b;
      border: 1px solid #334155;
      border-radius: 10px;
      padding: 16px;
    }}
    #chart {{ height: 620px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
    th, td {{ border-bottom: 1px solid #334155; padding: 8px 6px; text-align: left; }}
    th {{ color: #93c5fd; font-weight: 600; }}
    code {{ color: #bae6fd; }}
    .kv {{ line-height: 1.8; font-size: 14px; }}
    @media (max-width: 980px) {{ .grid {{ grid-template-columns: 1fr; }} #chart {{ height: 520px; }} }}
  </style>
</head>
<body>
<div class="page">
  <h1>UK-DALE HDF5 前10个电表可视化</h1>
  <div class="sub">
    数据文件：<code>{overview["file"]}</code><br>
    共发现 <b>{overview["meter_count"]}</b> 个电表数据集；各 building 电表数量：<code>{json.dumps(overview["building_counts"], ensure_ascii=False)}</code>。
    下图展示按 <code>building/meter</code> 自然排序后的前 10 个 meter，每条曲线取开头 96 个 15 分钟均值点。
  </div>
  <div class="grid">
    <div class="panel"><div id="chart"></div></div>
    <div class="panel">
      <h2 style="font-size:18px;margin:0 0 10px;color:#38bdf8;">前10个路径</h2>
      <div class="kv">{"<br>".join(f"<code>{key}</code>" for key in top10_keys)}</div>
    </div>
  </div>
  <div class="panel" style="margin-top:16px;">
    <h2 style="font-size:18px;margin:0 0 10px;color:#38bdf8;">统计摘要</h2>
    <table>
      <thead><tr><th>名称</th><th>HDF5路径</th><th>原始行数</th><th>开始时间</th><th>结束时间</th><th>均值(W)</th><th>最大(W)</th><th>最小(W)</th></tr></thead>
      <tbody>
        {"".join(f"<tr><td>{r['name']}</td><td><code>{r['key']}</code></td><td>{r['rows']}</td><td>{r['start']}</td><td>{r['end']}</td><td>{r['mean']}</td><td>{r['max']}</td><td>{r['min']}</td></tr>" for r in stat_rows)}
      </tbody>
    </table>
  </div>
</div>
<script>
const labels = {json.dumps(time_labels, ensure_ascii=False)};
const series = {json.dumps(chart_series, ensure_ascii=False)};
const chart = echarts.init(document.getElementById('chart'));
chart.setOption({{
  backgroundColor: 'transparent',
  tooltip: {{ trigger: 'axis' }},
  legend: {{ type: 'scroll', top: 0, textStyle: {{ color: '#cbd5e1' }} }},
  grid: {{ left: 60, right: 28, top: 58, bottom: 70 }},
  dataZoom: [{{ type: 'inside' }}, {{ type: 'slider', bottom: 18, textStyle: {{ color: '#cbd5e1' }} }}],
  xAxis: {{
    type: 'category',
    data: labels,
    axisLabel: {{ color: '#cbd5e1', rotate: 35 }},
    axisLine: {{ lineStyle: {{ color: '#475569' }} }}
  }},
  yAxis: {{
    type: 'value',
    name: '功率 / W',
    nameTextStyle: {{ color: '#cbd5e1' }},
    axisLabel: {{ color: '#cbd5e1' }},
    splitLine: {{ lineStyle: {{ color: '#334155' }} }}
  }},
  series
}});
window.addEventListener('resize', () => chart.resize());
</script>
</body>
</html>"""
    OUT_PATH.write_text(html, encoding="utf-8")
    return overview, stat_rows


if __name__ == "__main__":
    overview_data, rows = build_visualization()
    print("Generated:", OUT_PATH.resolve())
    print("Meter dataset count:", overview_data["meter_count"])
    print("Building meter counts:", overview_data["building_counts"])
    print("Top 10:")
    for row in rows:
        print(f"{row['name']} {row['key']} rows={row['rows']} mean={row['mean']}W max={row['max']}W")
