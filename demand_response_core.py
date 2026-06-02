# -*- coding: utf-8 -*-
"""
智能电网用户侧需求响应管理系统 - 数据分析与处理核心模块
直接读取 HDF5 文件 (ukdale.h5)，无需 nilmtk 加载器
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.ensemble import GradientBoostingRegressor
from datetime import timedelta
import warnings
import os

warnings.filterwarnings('ignore')


# ====================== 1. 数据预处理模块 ======================
class DataPreprocessor:
    @staticmethod
    def load_real_data_hdf5(file_path='ukdale.h5', house=1):
        """
        直接使用 pandas 读取 HDF5 文件中的 UK-DALE 数据
        不依赖 nilmtk，适用于 ukdale.h5 的标准格式
        """
        print(f"正在从 {file_path} 直接读取第 {house} 号家庭的数据...")
        try:
            with pd.HDFStore(file_path, 'r') as store:
                possible_keys = [
                    f'/building{house}/elec/meter1',
                    f'/building{house}/elec/mains',
                    f'/ukdale/building{house}/elec/meter1',
                    f'/building{house}/elec'
                ]
                df = None
                for key in possible_keys:
                    if key in store:
                        df = store[key]
                        print(f"使用路径: {key}")
                        break

                if df is None:
                    for key in store.keys():
                        if f'building{house}' in key and ('mains' in key or 'meter1' in key):
                            df = store[key]
                            print(f"自动找到路径: {key}")
                            break

                if df is None:
                    raise ValueError(f"未找到第 {house} 号家庭的主电表数据")

            # 统一转为 DataFrame 并提取功率列
            if isinstance(df, pd.Series):
                df = df.to_frame(name='power')
            elif isinstance(df, pd.DataFrame):
                if 'power' not in df.columns:
                    df = df.iloc[:, [0]].copy()
                    df.columns = ['power']

            # 去除时区信息
            if df.index.tz is not None:
                df.index = df.index.tz_localize(None)

            # 重采样为15分钟
            df = df.resample('15T').mean()
            df.dropna(inplace=True)

            print(f"真实数据加载完成，共 {len(df)} 个点，时间范围：{df.index[0]} ~ {df.index[-1]}")
            return df

        except Exception as e:
            print(f"加载真实数据失败：{e}")
            print("将使用模拟数据作为替代。")
            return DataPreprocessor.generate_sample_data()

    @staticmethod
    def generate_sample_data():
        """生成模拟的家庭用电数据（7天，15分钟粒度）"""
        print("正在生成模拟家庭用电数据...")
        dates = pd.date_range(start='2024-01-01', end='2024-01-08', freq='15T', inclusive='left')
        np.random.seed(42)
        hour_factor = 1 + 0.5 * np.sin(np.linspace(0, 2 * np.pi, len(dates)) * 2)
        base_load = 2.5 * hour_factor
        noise = np.random.normal(0, 0.3, len(dates))
        power = np.abs(base_load + noise)
        df = pd.DataFrame({'power': power}, index=dates)
        print(f"模拟数据生成完成，共 {len(df)} 个点")
        return df

    @staticmethod
    def clean_data(df, value_col='power'):
        """数据清洗：去重、缺失值填充、异常值剔除（3σ原则）"""
        df = df[~df.index.duplicated(keep='first')]
        df[value_col] = df[value_col].fillna(df[value_col].mean())
        mean, std = df[value_col].mean(), df[value_col].std()
        lower, upper = mean - 3 * std, mean + 3 * std
        df[value_col] = np.clip(df[value_col].values, lower, upper)
        return df

    @staticmethod
    def resample_data(df, freq='15T', value_col='power'):
        """重采样到固定频率，返回 Series"""
        return df[value_col].resample(freq).mean().dropna()


# ====================== 2. 负荷预测模块 ======================
class LoadForecast:
    def __init__(self, data_series):
        # 确保 self.data 是 Series（如果是单列 DataFrame 则转换）
        if isinstance(data_series, pd.DataFrame):
            if data_series.shape[1] == 1:
                self.data = data_series.iloc[:, 0]
            else:
                raise ValueError("DataFrame 必须只有一列才能转换为 Series")
        else:
            self.data = data_series
        self.train = None
        self.test = None

    def train_test_split(self, test_days=2):
        split_date = self.data.index[-1] - timedelta(days=test_days)
        self.train = self.data[self.data.index < split_date]
        self.test = self.data[self.data.index >= split_date]
        return self.train, self.test

    def linear_regression_forecast(self, lookback=6, test_days=2):
        self.train_test_split(test_days)
        df = self.data.to_frame(name='load')
        df['hour'] = df.index.hour
        df['weekday'] = df.index.weekday
        for lag in range(1, lookback + 1):
            df[f'lag_{lag}'] = df['load'].shift(lag)
        df.dropna(inplace=True)

        train_df = df.loc[self.train.index[lookback:]]
        X_train = train_df.drop('load', axis=1)
        y_train = train_df['load']

        test_df = df.loc[self.test.index]
        X_test = test_df.drop('load', axis=1)
        y_test = test_df['load']

        model = LinearRegression()
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        return pd.Series(y_pred, index=y_test.index), y_test

    def moving_average_forecast(self, window=6, test_days=2):
        self.train_test_split(test_days)
        predictions = []
        history = list(self.train.values[-window:])
        for t in range(len(self.test)):
            pred = np.mean(history[-window:])
            predictions.append(pred)
            history.append(self.test.iloc[t])
        return pd.Series(predictions, index=self.test.index), self.test

    def ensemble_feature_forecast(self, feature_frame, test_days=2, lookback=4):
        """Predict total load using appliance-level load as extra features."""
        df = pd.DataFrame({"load": self.data}).join(feature_frame, how="inner")
        df["hour"] = df.index.hour
        df["weekday"] = df.index.weekday
        for lag in range(1, lookback + 1):
            df[f"total_lag_{lag}"] = df["load"].shift(lag)
        df = df.dropna()

        if len(df) < 48:
            raise ValueError("Not enough aligned appliance data for ensemble forecast")

        split_date = df.index[-1] - timedelta(days=test_days)
        train_df = df[df.index < split_date]
        test_df = df[df.index >= split_date]
        if train_df.empty or test_df.empty:
            raise ValueError("Train/test split produced empty data")

        X_train = train_df.drop("load", axis=1)
        y_train = train_df["load"]
        X_test = test_df.drop("load", axis=1)
        y_test = test_df["load"]

        model = GradientBoostingRegressor(random_state=42)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        return pd.Series(y_pred, index=y_test.index), y_test

    def xgboost_forecast(self, feature_frame=None, test_days=2, lookback=4):
        """XGBoost forecast with a GradientBoosting fallback when xgboost is absent."""
        df = pd.DataFrame({"load": self.data})
        if feature_frame is not None:
            df = df.join(feature_frame, how="inner")
        df["hour"] = df.index.hour
        df["weekday"] = df.index.weekday
        for lag in range(1, lookback + 1):
            df[f"lag_{lag}"] = df["load"].shift(lag)
        df = df.dropna()

        split_date = df.index[-1] - timedelta(days=test_days)
        train_df = df[df.index < split_date]
        test_df = df[df.index >= split_date]
        X_train = train_df.drop("load", axis=1)
        y_train = train_df["load"]
        X_test = test_df.drop("load", axis=1)
        y_test = test_df["load"]

        try:
            from xgboost import XGBRegressor
            model = XGBRegressor(
                n_estimators=120,
                max_depth=3,
                learning_rate=0.08,
                subsample=0.9,
                random_state=42,
                objective="reg:squarederror",
            )
        except Exception:
            model = GradientBoostingRegressor(random_state=42)

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        return pd.Series(y_pred, index=y_test.index), y_test

    @staticmethod
    def evaluate(y_true, y_pred, model_name='Model'):
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        print(f"{model_name} 评估结果：MAE = {mae:.4f} kW, RMSE = {rmse:.4f} kW")
        return {'MAE': mae, 'RMSE': rmse}


# ====================== 3. 需求响应仿真模块 ======================
class DemandResponseSimulator:
    def __init__(self, load_series, baseline_load=None):
        self.load = load_series
        self.baseline = baseline_load if baseline_load is not None else load_series.copy()

    @staticmethod
    def _interval_hours(series):
        if len(series.index) >= 2:
            interval = series.index.to_series().diff().dropna().median()
            if pd.notna(interval) and interval.total_seconds() > 0:
                return interval.total_seconds() / 3600
        return 0.25

    def peak_shaving(self, start_time, end_time, target_reduction_rate=0.1, incentive_rate=0.5):
        mask = (self.load.index >= start_time) & (self.load.index <= end_time)
        baseline_period = self.baseline[mask]
        target_load = baseline_period * (1 - target_reduction_rate)
        actual_load = target_load
        interval_hours = self._interval_hours(baseline_period)
        baseline_energy = baseline_period.sum() * interval_hours
        actual_energy = actual_load.sum() * interval_hours
        reduction = baseline_energy - actual_energy
        target_reduction = baseline_energy * target_reduction_rate
        completion_rate = reduction / target_reduction if target_reduction > 0 else 0
        profit = reduction * incentive_rate

        print(f"\n削峰任务 [{start_time.strftime('%H:%M')} 至 {end_time.strftime('%H:%M')}]")
        print(f"  基线总负荷: {baseline_period.sum():.2f} kWh")
        print(f"  实际总负荷: {actual_load.sum():.2f} kWh")
        print(f"  负荷削减量: {reduction:.2f} kWh")
        print(f"  目标削减量: {target_reduction:.2f} kWh")
        print(f"  响应完成率: {completion_rate:.2%}")
        print(f"  用户收益: {profit:.2f} 元")
        return {
            'baseline_energy': baseline_energy,
            'actual_energy': actual_energy,
            'target_reduction': target_reduction,
            'reduction': reduction,
            'completion_rate': completion_rate,
            'profit': profit,
        }

    def valley_filling(self, start_time, end_time, target_increase_rate=0.1, incentive_rate=0.3):
        mask = (self.load.index >= start_time) & (self.load.index <= end_time)
        baseline_period = self.baseline[mask]
        target_load = baseline_period * (1 + target_increase_rate)
        actual_load = target_load
        interval_hours = self._interval_hours(baseline_period)
        baseline_energy = baseline_period.sum() * interval_hours
        actual_energy = actual_load.sum() * interval_hours
        increase = actual_energy - baseline_energy
        target_increase = baseline_energy * target_increase_rate
        completion_rate = increase / target_increase if target_increase > 0 else 0
        profit = increase * incentive_rate

        print(f"\n填谷任务 [{start_time.strftime('%H:%M')} 至 {end_time.strftime('%H:%M')}]")
        print(f"  基线总负荷: {baseline_period.sum():.2f} kWh")
        print(f"  实际总负荷: {actual_load.sum():.2f} kWh")
        print(f"  负荷增加量: {increase:.2f} kWh")
        print(f"  目标增加量: {target_increase:.2f} kWh")
        print(f"  响应完成率: {completion_rate:.2%}")
        print(f"  用户收益: {profit:.2f} 元")
        return {
            'baseline_energy': baseline_energy,
            'actual_energy': actual_energy,
            'target_increase': target_increase,
            'increase': increase,
            'completion_rate': completion_rate,
            'profit': profit,
        }

    def shiftable_load_schedule(
        self,
        appliance_series,
        peak_hours=(18, 22),
        valley_hours=(0, 6),
        incentive_rate=0.8,
    ):
        """Shift flexible appliance energy from peak hours to valley hours."""
        load = self.load.copy().dropna()
        appliance = appliance_series.reindex(load.index).fillna(0)
        adjusted = load.copy()

        peak_mask = (load.index.hour >= peak_hours[0]) & (load.index.hour < peak_hours[1])
        valley_mask = (load.index.hour >= valley_hours[0]) & (load.index.hour < valley_hours[1])
        interval_hours = self._interval_hours(load)
        shift_energy = float(appliance[peak_mask].sum() * interval_hours)

        if shift_energy <= 0 or valley_mask.sum() == 0:
            return {
                "shift_energy": 0.0,
                "peak_reduction": 0.0,
                "compensation": 0.0,
                "adjusted_load": adjusted,
            }

        adjusted.loc[peak_mask] = adjusted.loc[peak_mask] - appliance.loc[peak_mask]
        adjusted.loc[valley_mask] = adjusted.loc[valley_mask] + shift_energy / interval_hours / valley_mask.sum()
        peak_reduction = float((load[peak_mask].sum() - adjusted[peak_mask].sum()) * interval_hours)

        return {
            "shift_energy": shift_energy,
            "peak_reduction": peak_reduction,
            "compensation": shift_energy * incentive_rate,
            "adjusted_load": adjusted,
        }


# ====================== 4. 主程序 ======================
if __name__ == "__main__":
    print("========== 基于物联网智能电网 数据分析与处理实验 ==========\n")

    preprocessor = DataPreprocessor()

    if os.path.exists('ukdale.h5'):
        df_raw = preprocessor.load_real_data_hdf5('ukdale.h5', house=1)
    else:
        print("未找到 ukdale.h5 文件，使用模拟数据。")
        df_raw = preprocessor.generate_sample_data()

    df_clean = preprocessor.clean_data(df_raw)
    series = preprocessor.resample_data(df_clean, freq='15T')

    if len(series) < 96:
        print("数据量不足，自动扩展为模拟数据...")
        series = preprocessor.generate_sample_data()['power']

    forecaster = LoadForecast(series)
    print("\n--- 线性回归预测 ---")
    lr_pred, lr_true = forecaster.linear_regression_forecast(lookback=6, test_days=2)
    forecaster.evaluate(lr_true, lr_pred, "线性回归")

    print("\n--- 移动平均预测 ---")
    ma_pred, ma_true = forecaster.moving_average_forecast(window=6, test_days=2)
    forecaster.evaluate(ma_true, ma_pred, "移动平均(窗口=6)")

    last_day_load = lr_true.last('1D')
    if len(last_day_load) == 0:
        last_day_load = series.last('1D')

    simulator = DemandResponseSimulator(last_day_load)

    peak_start = last_day_load.index[0].replace(hour=18, minute=0)
    peak_end = last_day_load.index[0].replace(hour=22, minute=0)
    peak_start = last_day_load.index[last_day_load.index >= peak_start][0]
    peak_end = last_day_load.index[last_day_load.index <= peak_end][-1]
    simulator.peak_shaving(peak_start, peak_end, target_reduction_rate=0.15, incentive_rate=0.6)

    valley_start = last_day_load.index[0].replace(hour=12, minute=0)
    valley_end = last_day_load.index[0].replace(hour=14, minute=0)
    valley_start = last_day_load.index[last_day_load.index >= valley_start][0]
    valley_end = last_day_load.index[last_day_load.index <= valley_end][-1]
    simulator.valley_filling(valley_start, valley_end, target_increase_rate=0.1, incentive_rate=0.3)

    print("\n========== 实验核心功能运行完毕 ==========")
