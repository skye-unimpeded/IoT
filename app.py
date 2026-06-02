# -*- coding: utf-8 -*-
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
import pandas as pd
import numpy as np
import os
import re

from demand_response_core import DataPreprocessor, LoadForecast, DemandResponseSimulator

app = Flask(__name__)
CORS(app)

SCALE_FACTOR = 1
HISTORY_POINTS = 96

preprocessor = DataPreprocessor()

print("当前运行目录:", os.getcwd())
print("ukdale.h5 是否存在:", os.path.exists("ukdale.h5"))
print("ukdale.h5 绝对路径:", os.path.abspath("ukdale.h5"))

try:
    if os.path.exists("ukdale.h5"):
        print("正在从 ukdale.h5 直接读取第 1 号家庭的数据...")
        df_raw = preprocessor.load_real_data_hdf5("ukdale.h5", house=1)
        print("ukdale.h5 读取成功，使用真实数据。")
    else:
        raise FileNotFoundError("当前目录未找到 ukdale.h5，系统禁止使用模拟数据")
except Exception as e:
    print("加载真实数据失败:", e)
    raise RuntimeError("ukdale.h5 加载失败，系统禁止使用模拟数据") from e

if df_raw.index.min().year >= 2020:
    raise RuntimeError("检测到非 UK-DALE 历史数据，系统禁止使用模拟样本")

print("df_raw 时间范围:", df_raw.index.min(), "~", df_raw.index.max())
print("df_raw 前5行:")
print(df_raw.head())

df_clean = preprocessor.clean_data(df_raw)
series = preprocessor.resample_data(df_clean, freq="15T")

if isinstance(series, pd.DataFrame):
    series = series.iloc[:, 0]

series = pd.to_numeric(series, errors="coerce").dropna()
series = series.sort_index()

orig_min = float(series.min())
orig_max = float(series.max())
orig_mean = float(series.mean())
print(f"原始数据（瓦特） - 功率范围: {orig_min:.2f} ~ {orig_max:.2f} W, 均值: {orig_mean:.2f} W")

series = series / 1000.0
print(f"转换为千瓦后 - 功率范围: {series.min():.2f} ~ {series.max():.2f} kW, 均值: {series.mean():.2f} kW")

series = series * SCALE_FACTOR
DATASET_CURRENT_TIME = series.index.max()

APPLIANCE_METERS = {
    "fridge": {"name": "冰箱", "meter": 5},
    "air_conditioner": {"name": "空调/取暖", "meter": 2},
    "washing_machine": {"name": "洗衣机", "meter": 6},
    "dishwasher": {"name": "洗碗机", "meter": 7},
    "kettle": {"name": "厨房小电器", "meter": 3},
}

DEVICE_METER_CATALOG = [
    {"code": "air_conditioner", "name": "空调/取暖", "meter": 2, "category": "可调节设备", "category_code": "shiftable"},
    {"code": "kitchen", "name": "厨房小电器", "meter": 3, "category": "间歇运行设备", "category_code": "intermittent"},
    {"code": "lighting", "name": "照明", "meter": 4, "category": "低耗设备", "category_code": "low_consumption"},
    {"code": "fridge", "name": "冰箱", "meter": 5, "category": "长期运行设备", "category_code": "long_running"},
    {"code": "washing_machine", "name": "洗衣机", "meter": 6, "category": "可调节设备", "category_code": "shiftable"},
    {"code": "dishwasher", "name": "洗碗机", "meter": 7, "category": "可调节设备", "category_code": "shiftable"},
]

APPLIANCE_ZH = {
    "active speaker": "有源音箱",
    "active subwoofer": "有源低音炮",
    "audio amplifier": "音频功放",
    "audio system": "音响系统",
    "baby monitor": "婴儿监护器",
    "boiler": "热水器",
    "breadmaker": "面包机",
    "broadband router": "宽带路由器",
    "charger": "通用充电器",
    "clothes iron": "电熨斗",
    "coffee maker": "咖啡机",
    "computer": "台式电脑",
    "computer monitor": "电脑显示器",
    "cooker": "炉灶",
    "desktop computer": "台式电脑",
    "dish washer": "洗碗机",
    "drill": "电钻",
    "DVD player": "DVD播放器",
    "electric oven": "电烤箱",
    "electric space heater": "电暖器",
    "electric stove": "电炉",
    "ethernet switch": "以太网交换机",
    "external hard disk": "移动硬盘",
    "fan": "风扇",
    "food processor": "食物料理机",
    "freezer": "立式冰柜",
    "fridge": "单门冰箱",
    "fridge freezer": "冷藏冷冻冰箱",
    "games console": "游戏主机",
    "hair dryer": "吹风机",
    "hair straighteners": "直发器",
    "HTPC": "家庭影院电脑",
    "immersion heater": "浸入式加热器",
    "kettle": "电水壶",
    "kitchen aid": "厨师机",
    "laptop computer": "笔记本电脑",
    "light": "照明灯",
    "microwave": "微波炉",
    "mobile phone charger": "手机充电器",
    "modem": "调制解调器",
    "network attached storage": "网络存储服务器",
    "oven": "烤箱",
    "printer": "打印机",
    "projector": "投影仪",
    "radio": "收音机",
    "rice cooker": "电饭煲",
    "running machine": "跑步机",
    "security alarm": "安防报警器",
    "server computer": "服务器电脑",
    "set top box": "机顶盒",
    "soldering iron": "电烙铁",
    "solar thermal pumping station": "太阳能热力泵站",
    "tablet computer charger": "平板充电器",
    "television": "电视机",
    "toasted sandwich maker": "三明治烤机",
    "toaster": "烤面包机",
    "USB hub": "USB集线器",
    "vacuum cleaner": "吸尘器",
    "washer dryer": "洗烘一体机",
    "washing machine": "洗衣机",
    "water pump": "水泵",
    "wireless phone charger": "无线座机充电器",
}


def appliance_name_zh(appliance_type):
    return APPLIANCE_ZH.get(appliance_type, appliance_type)


def classify_device_category(types):
    joined = " ".join(types).lower()
    if "light" in joined:
        return "低耗设备", "low_consumption"
    if any(word in joined for word in ["fridge", "freezer", "router", "modem", "server", "network attached storage"]):
        return "长期运行设备", "long_running"
    if any(word in joined for word in ["washing", "washer", "dish washer", "kettle", "iron", "vacuum", "dryer", "running machine"]):
        return "可调节设备", "shiftable"
    if any(word in joined for word in ["computer", "monitor", "television", "projector", "audio", "games console"]):
        return "可管理设备", "manageable"
    return "间歇运行设备", "intermittent"


def load_appliance_meter_map(file_path="对应电器.txt"):
    mapping = {}
    if not os.path.exists(file_path):
        return mapping

    current_house = None
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            house_match = re.search(r"={2,}.*?(\d+).*?={2,}", line)
            if house_match:
                current_house = int(house_match.group(1))
                mapping.setdefault(current_house, [])
                continue
            meter_match = re.search(r":\s*(\d+)\D+.*?Appliance", line)
            if current_house is None or not meter_match:
                continue
            meter = int(meter_match.group(1))
            types = re.findall(r"type='([^']+)'", line)
            if not types:
                continue
            category, category_code = classify_device_category(types)
            mapping[current_house].append({
                "code": "_".join(types[0].lower().split()),
                "name": "、".join(appliance_name_zh(t) for t in types),
                "types": types,
                "meter": meter,
                "category": category,
                "category_code": category_code,
            })
    return mapping


DEVICE_METER_MAP = load_appliance_meter_map()


def normalize_power_frame(df):
    if isinstance(df, pd.Series):
        s = df
    else:
        if isinstance(df.columns, pd.MultiIndex) and ("power", "active") in df.columns:
            col = ("power", "active")
        elif isinstance(df.columns, pd.MultiIndex) and ("power", "apparent") in df.columns:
            col = ("power", "apparent")
        elif not isinstance(df.columns, pd.MultiIndex) and "power" in df.columns:
            col = "power"
        else:
            col = df.columns[0]
        s = df[col]
    if getattr(s.index, "tz", None) is not None:
        s.index = s.index.tz_localize(None)
    return pd.to_numeric(s, errors="coerce").resample("15T").mean().dropna()


def load_meter_series(house, meter):
    key = f"/building{house}/elec/meter{meter}"
    with pd.HDFStore("ukdale.h5", "r") as store:
        if key not in store:
            raise KeyError(key)
        s = normalize_power_frame(store[key])
    return (s / 1000.0 * SCALE_FACTOR).sort_index()


def load_appliance_data():
    data = {}
    source_catalog = DEVICE_METER_MAP.get(1) or DEVICE_METER_CATALOG
    for meta in source_catalog:
        if DEVICE_METER_MAP.get(1) and int(meta["meter"]) not in {2, 5, 6, 7, 8, 10, 12, 13}:
            continue
        try:
            data[meta["code"]] = load_meter_series(1, meta["meter"])
            print(f"Loaded appliance meter: {meta['name']} meter{meta['meter']}")
        except Exception as e:
            print(f"Appliance meter load failed ({meta['code']}):", e)
    return data


def load_building_totals():
    data = {}
    for house in (1, 2, 3, 4, 5):
        try:
            data[house] = load_meter_series(house, 1)
        except Exception as e:
            print(f"Building {house} total load failed:", e)
    if not data:
        data[1] = series
    return data


APPLIANCE_DATA = load_appliance_data() if os.path.exists("ukdale.h5") else {}
BUILDING_TOTALS = load_building_totals() if os.path.exists("ukdale.h5") else {1: series}


def collect_h5_stats():
    stats = {
        "dataset": "UK-DALE",
        "collection_time": "2012-2015",
        "user_count": 5,
        "meter_count": 0,
        "data_points": int(sum(len(s) for s in BUILDING_TOTALS.values())),
        "building_count": len(BUILDING_TOTALS),
    }
    if not os.path.exists("ukdale.h5"):
        return stats

    try:
        with pd.HDFStore("ukdale.h5", "r") as store:
            meter_keys = [
                key for key in store.keys()
                if re.fullmatch(r"/building\d+/elec/meter\d+", key)
            ]
            stats["meter_count"] = len(meter_keys)
            total_rows = 0
            for key in meter_keys:
                try:
                    total_rows += int(store.get_storer(key).nrows or 0)
                except Exception:
                    pass
            stats["data_points"] = total_rows
    except Exception as e:
        print("HDF5 stats failed:", e)
    return stats


H5_STATS = collect_h5_stats()
ADMIN_APPLIANCE_SHARE_CACHE = {}

print(f"UK-DALE真实负荷 - 功率范围: {series.min():.2f} ~ {series.max():.2f} kW, 均值: {series.mean():.2f} kW")
print(f"数据集时间范围: {series.index.min()} ~ {series.index.max()}")
print(f"数据集当前时间: {DATASET_CURRENT_TIME}")

try:
    forecaster = LoadForecast(series)
    lr_pred, lr_true = forecaster.linear_regression_forecast(lookback=6, test_days=2)
    lr_metrics = LoadForecast.evaluate(lr_true, lr_pred, "线性回归(放大后)")

    ma_pred, ma_true = forecaster.moving_average_forecast(window=6, test_days=2)
    ma_metrics = LoadForecast.evaluate(ma_true, ma_pred, "移动平均(放大后)")

    FORECAST_ERRORS = {
        "lr_mae": round(float(lr_metrics["MAE"]), 2),
        "lr_rmse": round(float(lr_metrics["RMSE"]), 2),
        "ma_mae": round(float(ma_metrics["MAE"]), 2),
        "ma_rmse": round(float(ma_metrics["RMSE"]), 2),
    }
    if APPLIANCE_DATA:
        feature_frame = pd.DataFrame(APPLIANCE_DATA).reindex(series.index).interpolate().fillna(0)
        ens_pred, ens_true = forecaster.ensemble_feature_forecast(feature_frame, test_days=2, lookback=4)
        ens_metrics = LoadForecast.evaluate(ens_true, ens_pred, "电器特征集成模型")
        FORECAST_ERRORS.update({
            "ensemble_mae": round(float(ens_metrics["MAE"]), 2),
            "ensemble_rmse": round(float(ens_metrics["RMSE"]), 2),
        })
except Exception as e:
    print("预测误差计算失败:", e)
    FORECAST_ERRORS = {
        "lr_mae": 0,
        "lr_rmse": 0,
        "ma_mae": 0,
        "ma_rmse": 0,
        "ensemble_mae": 0,
        "ensemble_rmse": 0,
    }


def get_last_n_points(n=HISTORY_POINTS):
    available = series[series.index <= DATASET_CURRENT_TIME].dropna()

    if len(available) < n:
        return available

    return available.tail(n)


def get_building_series(building):
    return BUILDING_TOTALS.get(int(building), series)


def get_building_last_n_points(building, n=HISTORY_POINTS):
    building_series = get_building_series(building).dropna().sort_index()
    if len(building_series) < n:
        return building_series
    return building_series.tail(n)


def get_history_points():
    hist = get_last_n_points(HISTORY_POINTS).dropna()

    times = [t.strftime("%Y-%m-%d %H:%M") for t in hist.index]
    values = [round(float(v), 2) for v in hist.values]

    return times, values


def simulate_dr_from_series(load_series):
    load_series = load_series.dropna()

    simulator = DemandResponseSimulator(load_series)
    day_start = load_series.index[0].normalize()

    peak_start_target = day_start.replace(hour=18, minute=0)
    peak_end_target = day_start.replace(hour=22, minute=0)

    peak_start = (
        load_series.index[load_series.index >= peak_start_target][0]
        if any(load_series.index >= peak_start_target)
        else load_series.index[0]
    )

    peak_end = (
        load_series.index[load_series.index <= peak_end_target][-1]
        if any(load_series.index <= peak_end_target)
        else load_series.index[-1]
    )

    peak_res = simulator.peak_shaving(
        peak_start,
        peak_end,
        target_reduction_rate=0.15,
        incentive_rate=0.6,
    )

    valley_start_target = day_start.replace(hour=12, minute=0)
    valley_end_target = day_start.replace(hour=14, minute=0)

    valley_start = (
        load_series.index[load_series.index >= valley_start_target][0]
        if any(load_series.index >= valley_start_target)
        else load_series.index[0]
    )

    valley_end = (
        load_series.index[load_series.index <= valley_end_target][-1]
        if any(load_series.index <= valley_end_target)
        else load_series.index[-1]
    )

    valley_res = simulator.valley_filling(
        valley_start,
        valley_end,
        target_increase_rate=0.1,
        incentive_rate=0.3,
    )

    return {
        "peak_reduction": round(float(peak_res["reduction"]), 2),
        "peak_completion": round(float(peak_res["completion_rate"]) * 100, 1),
        "peak_profit": round(float(peak_res["profit"]), 2),
        "valley_increase": round(float(valley_res["increase"]), 2),
        "valley_completion": round(float(valley_res["completion_rate"]) * 100, 1),
        "valley_profit": round(float(valley_res["profit"]), 2),
    }


@app.route("/api/dataset/time", methods=["GET"])
def dataset_time():
    return jsonify({
        "current_time": DATASET_CURRENT_TIME.strftime("%Y-%m-%d %H:%M:%S"),
        "start_time": series.index.min().strftime("%Y-%m-%d %H:%M:%S"),
        "end_time": series.index.max().strftime("%Y-%m-%d %H:%M:%S"),
    })


@app.route("/api/load/history", methods=["GET"])
def load_history():
    times, values = get_history_points()

    return jsonify({
        "times": times,
        "values": values,
        "unit": "kW",
        "dataset_time": DATASET_CURRENT_TIME.strftime("%Y-%m-%d %H:%M:%S"),
    })


@app.route("/api/load/latest", methods=["GET"])
def load_latest():
    latest = get_last_n_points(1).dropna()

    if len(latest) == 0:
        return jsonify({
            "time": DATASET_CURRENT_TIME.strftime("%Y-%m-%d %H:%M"),
            "value": 0.0,
            "unit": "kW",
        })

    return jsonify({
        "time": latest.index[0].strftime("%Y-%m-%d %H:%M"),
        "value": round(float(latest.iloc[0]), 2),
        "unit": "kW",
    })


@app.route("/api/load/history_by_date", methods=["GET"])
def load_history_by_date():
    date = request.args.get("date")

    if not date:
        return jsonify({"error": "缺少 date 参数，例如 ?date=2015-01-04"}), 400

    try:
        day = pd.to_datetime(date)
    except Exception:
        return jsonify({"error": "日期格式错误，请使用 YYYY-MM-DD"}), 400

    building_series = get_building_series(user.get("building", 1))
    day_data = building_series[
        (building_series.index >= day) &
        (building_series.index < day + pd.Timedelta(days=1))
    ].dropna()

    if len(day_data) == 0:
        return jsonify({"error": "该日期没有数据"}), 404

    times = [t.strftime("%Y-%m-%d %H:%M") for t in day_data.index]
    values = [round(float(v), 2) for v in day_data.values]

    return jsonify({
        "date": date,
        "times": times,
        "values": values,
        "unit": "kW",
    })


@app.route("/api/forecast/errors", methods=["GET"])
def forecast_errors():
    return jsonify(FORECAST_ERRORS)


def appliance_payload_points(appliance_data, max_points=HISTORY_POINTS):
    aligned = pd.DataFrame(appliance_data).sort_index()
    aligned = aligned[aligned.index <= DATASET_CURRENT_TIME].tail(max_points).fillna(0)
    times = [t.strftime("%Y-%m-%d %H:%M") for t in aligned.index]
    name_lookup = {
        meta["code"]: meta["name"]
        for meta in (DEVICE_METER_MAP.get(1) or DEVICE_METER_CATALOG)
    }
    series_map = {}
    for code, values in aligned.items():
        name = name_lookup.get(code, APPLIANCE_METERS.get(code, {}).get("name", code))
        series_map[name] = [round(float(v), 3) for v in values.values]
    return times, series_map


@app.route("/api/appliance/share", methods=["GET"])
def appliance_share():
    if not APPLIANCE_DATA:
        return jsonify({"labels": [], "values": [], "percentages": [], "unit": "kW"})

    mode = request.args.get("mode", "current")
    values = {}
    if mode == "yesterday":
        day = (DATASET_CURRENT_TIME - pd.Timedelta(days=1)).normalize()
        for code, s in APPLIANCE_DATA.items():
            day_s = s[(s.index >= day) & (s.index < day + pd.Timedelta(days=1))]
            values[code] = float(day_s.mean()) if len(day_s) else 0.0
    else:
        for code, s in APPLIANCE_DATA.items():
            usable = s[s.index <= DATASET_CURRENT_TIME].dropna()
            values[code] = float(usable.iloc[-1]) if len(usable) else 0.0

    total = sum(max(v, 0) for v in values.values())
    name_lookup = {
        meta["code"]: meta["name"]
        for meta in (DEVICE_METER_MAP.get(1) or DEVICE_METER_CATALOG)
    }
    labels = [name_lookup.get(c, APPLIANCE_METERS.get(c, {}).get("name", c)) for c in values.keys()]
    raw_values = [round(max(v, 0), 3) for v in values.values()]
    percentages = [round(v / total * 100, 1) if total else 0 for v in raw_values]
    return jsonify({
        "labels": labels,
        "values": raw_values,
        "percentages": percentages,
        "mode": mode,
        "unit": "kW",
        "time": DATASET_CURRENT_TIME.strftime("%Y-%m-%d %H:%M"),
    })


def day_energy_kwh(power_series, day):
    if power_series is None or len(power_series) == 0:
        return 0.0, 0
    day_data = power_series[
        (power_series.index >= day) &
        (power_series.index < day + pd.Timedelta(days=1))
    ].dropna()
    if len(day_data) == 0:
        return 0.0, 0
    # 15-minute mean power in kW -> kWh.
    return float(day_data.sum() * 0.25), int(len(day_data))


def load_meter_day_series(house, meter, day):
    key = f"/building{int(house)}/elec/meter{int(meter)}"
    start = pd.Timestamp(day)
    end = start + pd.Timedelta(days=1)
    with pd.HDFStore("ukdale.h5", "r") as store:
        if key not in store:
            return pd.Series(dtype=float)
        try:
            df = store.select(key, where=[
                f"index >= Timestamp('{start.isoformat()}')",
                f"index < Timestamp('{end.isoformat()}')",
            ])
        except Exception:
            df = store[key]
            if getattr(df.index, "tz", None) is not None:
                df.index = df.index.tz_localize(None)
            df = df[(df.index >= start) & (df.index < end)]
    if len(df) == 0:
        return pd.Series(dtype=float)
    return normalize_power_frame(df) / 1000.0


@app.route("/api/admin/appliance_share_by_date", methods=["GET"])
def admin_appliance_share_by_date():
    date = request.args.get("date")
    if not date:
        date = DATASET_CURRENT_TIME.strftime("%Y-%m-%d")
    try:
        day = pd.to_datetime(date).normalize()
    except Exception:
        return jsonify({"error": "日期格式错误，请使用 YYYY-MM-DD"}), 400
    cache_key = day.strftime("%Y-%m-%d")
    if cache_key in ADMIN_APPLIANCE_SHARE_CACHE:
        return jsonify(ADMIN_APPLIANCE_SHARE_CACHE[cache_key])

    totals = {}
    point_counts = {}
    for building in range(1, 6):
        catalog = DEVICE_METER_MAP.get(building, [])
        for meta in catalog[:12]:
            try:
                device_series = load_meter_day_series(building, meta["meter"], day)
            except Exception:
                continue
            energy, points = day_energy_kwh(device_series, day)
            if energy <= 0:
                continue
            label = meta["name"]
            totals[label] = totals.get(label, 0.0) + energy
            point_counts[label] = point_counts.get(label, 0) + points

    ranked = sorted(totals.items(), key=lambda item: item[1], reverse=True)[:6]
    values = [round(v, 3) for _, v in ranked]
    labels = [k for k, _ in ranked]
    total = sum(values)
    result = {
        "date": day.strftime("%Y-%m-%d"),
        "labels": labels,
        "values": values,
        "percentages": [round(v / total * 100, 1) if total else 0 for v in values],
        "points": [point_counts.get(label, 0) for label in labels],
        "unit": "kWh",
        "source": "ukdale.h5 building1-5 appliance submeters",
    }
    ADMIN_APPLIANCE_SHARE_CACHE[cache_key] = result
    return jsonify(result)


@app.route("/api/appliance/history", methods=["GET"])
def appliance_history():
    if not APPLIANCE_DATA:
        return jsonify({"times": [], "series": {}, "unit": "kW"})

    times, series_map = appliance_payload_points(APPLIANCE_DATA)
    return jsonify({
        "times": times,
        "series": series_map,
        "unit": "kW",
        "dataset_time": DATASET_CURRENT_TIME.strftime("%Y-%m-%d %H:%M:%S"),
    })


@app.route("/api/buildings/compare", methods=["GET"])
def buildings_compare():
    payload = {}
    for house, s in BUILDING_TOTALS.items():
        hist = s.dropna().sort_index().tail(HISTORY_POINTS)
        payload[f"building{house}"] = {
            "name": f"building{house}",
            "times": [t.strftime("%Y-%m-%d %H:%M") for t in hist.index],
            "values": [round(float(v), 2) for v in hist.values],
        }
    return jsonify({"buildings": payload, "unit": "kW"})


@app.route("/api/admin/building_load_by_date", methods=["GET"])
def admin_building_load_by_date():
    date = request.args.get("date")

    if not date:
        return jsonify({"error": "缺少 date 参数，例如 ?date=2014-05-21"}), 400

    try:
        day = pd.to_datetime(date).normalize()
    except Exception:
        return jsonify({"error": "日期格式错误，请使用 YYYY-MM-DD"}), 400

    payload = {}
    stats = []
    for house in sorted(BUILDING_TOTALS):
        s = BUILDING_TOTALS[house].dropna().sort_index()
        day_data = s[(s.index >= day) & (s.index < day + pd.Timedelta(days=1))].dropna()
        if len(day_data) == 0:
            payload[f"building{house}"] = {
                "name": f"building{house}",
                "times": [],
                "values": [],
            }
            continue

        payload[f"building{house}"] = {
            "name": f"building{house}",
            "times": [t.strftime("%Y-%m-%d %H:%M") for t in day_data.index],
            "values": [round(float(v), 2) for v in day_data.values],
        }
        stats.append({
            "building": f"building{house}",
            "user": f"user{house:03d}",
            "avg_power_w": round(float(day_data.mean() * 1000), 1),
            "max_power_w": round(float(day_data.max() * 1000), 1),
            "min_power_w": round(float(day_data.min() * 1000), 1),
            "points": int(len(day_data)),
            "start_time": day_data.index.min().strftime("%Y-%m-%d %H:%M"),
            "end_time": day_data.index.max().strftime("%Y-%m-%d %H:%M"),
        })

    return jsonify({
        "date": day.strftime("%Y-%m-%d"),
        "buildings": payload,
        "stats": stats,
        "peak_rank": sorted(stats, key=lambda item: item["max_power_w"], reverse=True),
        "unit": "kW",
        "source": "ukdale.h5 building1-5 meter1",
    })


@app.route("/api/dr/appliance_schedule", methods=["POST"])
def appliance_schedule():
    hist = get_last_n_points(HISTORY_POINTS).dropna()
    flexible = APPLIANCE_DATA.get("washing_machine")
    if flexible is None:
        flexible = APPLIANCE_DATA.get("dishwasher")
    if len(hist) < 24 or flexible is None:
        return jsonify({"error": "数据不足"}), 400

    simulator = DemandResponseSimulator(hist)
    result = simulator.shiftable_load_schedule(flexible, peak_hours=(18, 22), valley_hours=(0, 6), incentive_rate=0.8)
    return jsonify({
        "device": "洗衣机/洗碗机",
        "shift_energy": round(float(result["shift_energy"]), 2),
        "peak_reduction": round(float(result["peak_reduction"]), 2),
        "compensation": round(float(result["compensation"]), 2),
    })


@app.route("/api/dr/simulate", methods=["POST"])
def dr_simulate():
    hist = get_last_n_points(HISTORY_POINTS)

    if len(hist) < 24:
        return jsonify({"error": "数据量不足"}), 400

    result = simulate_dr_from_series(hist)
    result.update({
        "evaluation_type": "simulation",
        "basis": "基于 ukdale.h5 的 building1 meter1 最近 96 个 15 分钟历史负荷点进行需求响应仿真。",
        "peak_policy": "削峰时段 18:00-22:00，目标负荷降低 15%，激励系数 0.6 元/kWh。",
        "valley_policy": "填谷时段 12:00-14:00，目标负荷增加 10%，激励系数 0.3 元/kWh。",
        "calculation": "电量按 15 分钟平均功率积分计算：kWh = kW × 0.25h。",
        "note": "UK-DALE 不包含真实需求响应事件和补偿记录，本结果为理论仿真效果。",
    })
    return jsonify(result)


ADMIN_CREDENTIALS = {
    "username": "admin",
    "password": "123456",
}


def build_user_load_stats():
    rows = []
    for building in sorted(BUILDING_TOTALS):
        s = BUILDING_TOTALS[building].dropna()
        if len(s) == 0:
            continue
        rows.append({
            "building": f"building{building}",
            "user": f"user{building:03d}",
            "avg_power_w": round(float(s.mean() * 1000), 1),
            "max_power_w": round(float(s.max() * 1000), 1),
            "min_power_w": round(float(s.min() * 1000), 1),
            "points": int(len(s)),
            "start_time": s.index.min().strftime("%Y-%m-%d %H:%M"),
            "end_time": s.index.max().strftime("%Y-%m-%d %H:%M"),
        })
    return rows


@app.route("/api/admin/overview", methods=["GET"])
def admin_overview():
    stats = dict(H5_STATS)
    stats["data_points_wan"] = round(stats["data_points"] / 10000, 1)
    stats["start_time"] = min(s.index.min() for s in BUILDING_TOTALS.values()).strftime("%Y-%m-%d %H:%M")
    stats["end_time"] = max(s.index.max() for s in BUILDING_TOTALS.values()).strftime("%Y-%m-%d %H:%M")
    return jsonify(stats)


@app.route("/api/admin/user_stats", methods=["GET"])
def admin_user_stats():
    users = build_user_load_stats()
    return jsonify({
        "users": users,
        "peak_rank": sorted(users, key=lambda item: item["max_power_w"], reverse=True),
        "avg_rank": sorted(users, key=lambda item: item["avg_power_w"], reverse=True),
        "unit": "W",
    })


@app.route("/api/admin/login", methods=["POST"])
def admin_login():
    data = request.json or {}

    if (
        data.get("username") == ADMIN_CREDENTIALS["username"] and
        data.get("password") == ADMIN_CREDENTIALS["password"]
    ):
        return jsonify({
            "success": True,
            "role": "admin",
        })

    return jsonify({
        "success": False,
        "message": "账号或密码错误",
    }), 401


USERS_DB = {
    "user001": {
        "password": "123456",
        "user_id": "U10023",
        "name": "张明",
        "household": "锦绣花园12-304",
        "building": 1,
        "appliance_codes": ["fridge", "washing_machine", "dishwasher", "kettle"],
        "base_ratio": 0.018,
        "cumulative_reward": 328.5,
        "events_participated": [
            {
                "id": "DR-001",
                "type": "削峰",
                "date": "2015-01-03",
                "reduction": 12.5,
                "reward": 23.5,
            },
            {
                "id": "DR-002",
                "type": "填谷",
                "date": "2015-01-04",
                "increase": 8.2,
                "reward": 14.3,
            },
            {
                "id": "DR-003",
                "type": "削峰",
                "date": "2015-01-05",
                "reduction": 15.3,
                "reward": 28.7,
            },
        ],
    },
    "user002": {
        "password": "123456",
        "user_id": "U10088",
        "name": "李芳",
        "household": "阳光苑5-202",
        "building": 1,
        "appliance_codes": ["fridge", "air_conditioner", "washing_machine"],
        "base_ratio": 0.024,
        "cumulative_reward": 512.7,
        "events_participated": [
            {
                "id": "DR-001",
                "type": "削峰",
                "date": "2015-01-03",
                "reduction": 18.2,
                "reward": 34.8,
            },
            {
                "id": "DR-004",
                "type": "紧急响应",
                "date": "2015-01-04",
                "reduction": 9.5,
                "reward": 22.1,
            },
        ],
    },
}
USERS_DB.update({
    "user001": {
        "password": "123456",
        "user_id": "U10023",
        "name": "张明",
        "household": "building1",
        "building": 1,
        "appliance_codes": ["fridge", "washing_machine", "dishwasher", "kettle"],
        "base_ratio": 1.0,
        "cumulative_reward": 328.5,
        "events_participated": [
            {"id": "DR-001", "type": "削峰", "date": "2015-01-03", "reduction": 12.5, "reward": 23.5},
            {"id": "DR-002", "type": "填谷", "date": "2015-01-04", "increase": 8.2, "reward": 14.3},
        ],
    },
    "user002": {
        "password": "123456",
        "user_id": "U10088",
        "name": "李芳",
        "household": "building2",
        "building": 2,
        "appliance_codes": ["fridge", "air_conditioner", "washing_machine"],
        "base_ratio": 1.0,
        "cumulative_reward": 512.7,
        "events_participated": [
            {"id": "DR-001", "type": "削峰", "date": "2015-01-03", "reduction": 18.2, "reward": 34.8},
        ],
    },
    "user003": {
        "password": "123456",
        "user_id": "U10089",
        "name": "王强",
        "household": "building3",
        "building": 3,
        "appliance_codes": ["fridge", "washing_machine"],
        "base_ratio": 1.0,
        "cumulative_reward": 286.4,
        "events_participated": [
            {"id": "DR-002", "type": "填谷", "date": "2015-01-04", "increase": 6.1, "reward": 11.2},
        ],
    },
    "user004": {
        "password": "123456",
        "user_id": "U10090",
        "name": "赵敏",
        "household": "building4",
        "building": 4,
        "appliance_codes": ["fridge", "air_conditioner"],
        "base_ratio": 1.0,
        "cumulative_reward": 421.8,
        "events_participated": [
            {"id": "DR-003", "type": "削峰", "date": "2015-01-05", "reduction": 7.8, "reward": 17.6},
        ],
    },
    "user005": {
        "password": "123456",
        "user_id": "U10091",
        "name": "陈磊",
        "household": "building5",
        "building": 5,
        "appliance_codes": ["fridge", "dishwasher", "kettle"],
        "base_ratio": 1.0,
        "cumulative_reward": 367.2,
        "events_participated": [
            {"id": "DR-004", "type": "紧急响应", "date": "2015-01-04", "reduction": 5.5, "reward": 15.9},
        ],
    },
})

for _user in USERS_DB.values():
    _user["base_ratio"] = 1.0
    _user["cumulative_reward"] = 0.0
    _user["events_participated"] = []


def get_user_from_username(username):
    return USERS_DB.get(username)


def find_user_by_id(user_id):
    return next((u for u in USERS_DB.values() if u["user_id"] == user_id), None)


def get_user_or_404(user_id):
    user = find_user_by_id(user_id)
    if not user:
        return None
    return user


def load_device_series_for_building(building):
    devices = []
    for meta in (DEVICE_METER_MAP.get(int(building)) or DEVICE_METER_CATALOG):
        if len(devices) >= 12:
            break
        try:
            device_series = load_meter_series(int(building), int(meta["meter"]))
            devices.append({**meta, "series": device_series})
        except Exception:
            continue
    return devices


def get_meter_row_count(building, meter):
    key = f"/building{int(building)}/elec/meter{int(meter)}"
    try:
        with pd.HDFStore("ukdale.h5", "r") as store:
            if key not in store:
                return 0
            storer = store.get_storer(key)
            return int(storer.nrows or 0)
    except Exception:
        return 0


def list_device_metadata_for_building(building):
    devices = []
    for meta in (DEVICE_METER_MAP.get(int(building)) or DEVICE_METER_CATALOG):
        row_count = get_meter_row_count(building, meta["meter"])
        if row_count <= 0:
            continue
        devices.append({
            "name": meta["name"],
            "code": meta["code"],
            "meter": f"meter{meta['meter']}",
            "category_code": meta["category_code"],
            "category": meta["category"],
            "points": row_count,
        })
    return devices


def classify_user_type(load_series):
    hourly = load_series.groupby(load_series.index.hour).mean()
    if len(hourly) == 0:
        return "暂无数据"
    peak_hour = int(hourly.idxmax())
    if 18 <= peak_hour <= 22:
        return "晚高峰型"
    if 6 <= peak_hour <= 9:
        return "早高峰型"
    if 10 <= peak_hour <= 16:
        return "日间用电型"
    return "夜间用电型"


def classify_user_type_code(load_series):
    hourly = load_series.groupby(load_series.index.hour).mean()
    if len(hourly) == 0:
        return "unknown"
    peak_hour = int(hourly.idxmax())
    if 18 <= peak_hour <= 22:
        return "evening_peak"
    if 6 <= peak_hour <= 9:
        return "morning_peak"
    if 10 <= peak_hour <= 16:
        return "daytime"
    return "night"


def build_peak_period(load_series):
    hourly = load_series.groupby(load_series.index.hour).mean()
    if len(hourly) == 0:
        return {"start": "--:--", "end": "--:--", "peak_hour": None}
    peak_hour = int(hourly.idxmax())
    start = max(0, peak_hour - 1)
    end = min(23, peak_hour + 2)
    return {
        "start": f"{start:02d}:00",
        "end": f"{end:02d}:00",
        "peak_hour": peak_hour,
    }


def first_full_or_available_date(load_series):
    if len(load_series) == 0:
        return None
    counts = load_series.groupby(load_series.index.normalize()).size()
    full_days = counts[counts >= 90]
    if len(full_days) > 0:
        return full_days.index[0].strftime("%Y-%m-%d")
    return load_series.index.min().strftime("%Y-%m-%d")


@app.route("/api/user/profile_report", methods=["GET"])
def user_profile_report():
    user = get_user_or_404(request.args.get("user_id"))
    if not user:
        return jsonify({"error": "用户不存在"}), 404

    building = int(user.get("building", 1))
    load_series = get_building_series(building).dropna().sort_index()
    if len(load_series) == 0:
        return jsonify({"error": "该用户无 UK-DALE 负荷数据"}), 404

    return jsonify({
        "user_id": user["user_id"],
        "username": f"user{building:03d}",
        "user": f"building{building}",
        "building": building,
        "data_time": f"{load_series.index.min().strftime('%Y.%m')} - {load_series.index.max().strftime('%Y.%m')}",
        "start_time": load_series.index.min().strftime("%Y-%m-%d %H:%M"),
        "end_time": load_series.index.max().strftime("%Y-%m-%d %H:%M"),
        "start_date": load_series.index.min().strftime("%Y-%m-%d"),
        "end_date": load_series.index.max().strftime("%Y-%m-%d"),
        "recommended_date": first_full_or_available_date(load_series),
        "avg_power_w": round(float(load_series.mean() * 1000), 1),
        "max_power_w": round(float(load_series.max() * 1000), 1),
        "min_power_w": round(float(load_series.min() * 1000), 1),
        "points": int(len(load_series)),
        "user_type_code": classify_user_type_code(load_series),
        "user_type": classify_user_type(load_series),
    })


@app.route("/api/user/device_analysis", methods=["GET"])
def user_device_analysis():
    user = get_user_or_404(request.args.get("user_id"))
    if not user:
        return jsonify({"error": "用户不存在"}), 404

    building = int(user.get("building", 1))
    devices = list_device_metadata_for_building(building)

    return jsonify({
        "building": building,
        "devices": devices,
        "note": "仅展示 ukdale.h5 中该 building 实际存在的子电表；设备名称来自 对应电器.txt。",
    })


@app.route("/api/user/saving_advice", methods=["GET"])
def user_saving_advice():
    user = get_user_or_404(request.args.get("user_id"))
    if not user:
        return jsonify({"error": "用户不存在"}), 404

    building = int(user.get("building", 1))
    load_series = get_building_series(building).dropna().sort_index()
    peak = build_peak_period(load_series)
    user_type = classify_user_type(load_series)
    suggestion = "将洗衣机、洗碗机等可调节设备安排到低谷时段运行。"
    if peak["peak_hour"] is not None and 18 <= peak["peak_hour"] <= 22:
        suggestion = "洗衣时间调整到23:00以后，避开晚高峰。"
    elif peak["peak_hour"] is not None and 6 <= peak["peak_hour"] <= 9:
        suggestion = "早餐前后的集中用电可分散到10:00以后。"

    return jsonify({
        "building": building,
        "user_type_code": classify_user_type_code(load_series),
        "user_type": user_type,
        "peak_period": f"{peak['start']}-{peak['end']}",
        "suggestion_code": "shift_washing_after_23" if peak["peak_hour"] is not None and 18 <= peak["peak_hour"] <= 22 else "stagger_usage",
        "suggestion": suggestion,
        "expected_reduction": "预计降低峰值15%",
        "basis": "基于 UK-DALE meter1 历史小时均值计算。",
    })


@app.route("/api/user/response_records", methods=["GET"])
def user_response_records():
    user = get_user_or_404(request.args.get("user_id"))
    if not user:
        return jsonify({"error": "用户不存在"}), 404
    return jsonify({
        "records": [],
        "note": "UK-DALE 是历史用电数据集，不包含真实需求响应事件记录；本系统不展示模拟参与记录。",
    })


@app.route("/api/user/login", methods=["POST"])
def user_login():
    data = request.json or {}
    user = get_user_from_username(data.get("username"))

    if user and user["password"] == data.get("password"):
        return jsonify({
            "success": True,
            "user_id": user["user_id"],
            "name": user["name"],
        })

    return jsonify({
        "success": False,
        "message": "账号或密码错误",
    }), 401


@app.route("/api/user/info", methods=["GET"])
def user_info():
    user_id = request.args.get("user_id")
    user = find_user_by_id(user_id)

    if not user:
        return jsonify({"error": "用户不存在"}), 404

    return jsonify({
        "user_id": user["user_id"],
        "name": user["name"],
        "household": user["household"],
        "building": int(user.get("building", 1)),
        "data_source": f"ukdale.h5:/building{int(user.get('building', 1))}/elec/meter1",
    })


@app.route("/api/user/load/history", methods=["GET"])
def user_load_history():
    user_id = request.args.get("user_id")
    user = find_user_by_id(user_id)

    if not user:
        return jsonify({"error": "用户不存在"}), 404

    hist = get_building_last_n_points(user.get("building", 1), HISTORY_POINTS).dropna()

    if len(hist) < 24:
        return jsonify({"error": "数据不足"}), 400

    times = [t.strftime("%Y-%m-%d %H:%M") for t in hist.index]
    values = [round(float(v), 2) for v in hist.values]

    return jsonify({
        "times": times,
        "values": values,
        "unit": "kW",
        "building": int(user.get("building", 1)),
        "dataset_time": hist.index.max().strftime("%Y-%m-%d %H:%M:%S"),
    })


@app.route("/api/user/load/history_by_date", methods=["GET"])
def user_load_history_by_date():
    user_id = request.args.get("user_id")
    date = request.args.get("date")

    user = find_user_by_id(user_id)

    if not user:
        return jsonify({"error": "用户不存在"}), 404

    if not date:
        return jsonify({"error": "缺少 date 参数，例如 ?date=2015-01-04"}), 400

    try:
        day = pd.to_datetime(date)
    except Exception:
        return jsonify({"error": "日期格式错误，请使用 YYYY-MM-DD"}), 400

    building_series = get_building_series(user.get("building", 1))
    day_data = building_series[
        (building_series.index >= day) &
        (building_series.index < day + pd.Timedelta(days=1))
    ].dropna()

    if len(day_data) == 0:
        return jsonify({"error": "该日期没有数据"}), 404

    times = [t.strftime("%Y-%m-%d %H:%M") for t in day_data.index]
    values = [round(float(v), 2) for v in day_data.values]

    return jsonify({
        "date": date,
        "times": times,
        "values": values,
        "unit": "kW",
        "building": int(user.get("building", 1)),
    })


@app.route("/api/user/appliance/history", methods=["GET"])
def user_appliance_history():
    user_id = request.args.get("user_id")
    user = find_user_by_id(user_id)

    if not user:
        return jsonify({"error": "用户不存在"}), 404
    if not APPLIANCE_DATA:
        return jsonify({"times": [], "series": {}, "unit": "kW"})

    codes = user.get("appliance_codes") or list(APPLIANCE_DATA.keys())
    selected = {code: APPLIANCE_DATA[code] for code in codes if code in APPLIANCE_DATA}
    times, series_map = appliance_payload_points(selected)
    return jsonify({
        "building": user.get("building", 1),
        "times": times,
        "series": series_map,
        "unit": "kW",
        "dataset_time": DATASET_CURRENT_TIME.strftime("%Y-%m-%d %H:%M:%S"),
    })


@app.route("/api/user/events", methods=["GET"])
def user_events():
    user_id = request.args.get("user_id")
    user = find_user_by_id(user_id)

    if not user:
        return jsonify({"error": "用户不存在"}), 404

    return jsonify({
        "events": [],
        "note": "UK-DALE 是历史用电数据集，不包含真实需求响应事件记录；本系统不返回模拟事件。",
    })


@app.route("/")
def login_page():
    return send_from_directory(".", "login.html")


@app.route("/admin")
def admin_dashboard():
    return send_from_directory(".", "index.html")


@app.route("/user")
def user_dashboard():
    return send_from_directory(".", "user.html")


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True,
    )
