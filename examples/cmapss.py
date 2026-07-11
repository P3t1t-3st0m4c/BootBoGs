from __future__ import annotations

import pathlib
import tempfile
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from bootbogs import TSPreprocessing as _BaseTSPreprocessing, BootBoGsError

class UnseenConditionError(BootBoGsError):
    def __init__(self, unseen):
        self.unseen = list(unseen)
        super().__init__(
            "Operating conditions present at transform time but absent from the fit set "
            f"(scaler cannot transform them): {self.unseen[:5]}"
        )

CMAPSS_URL = "https://phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip"
FD_ALL = ("FD001", "FD002", "FD003", "FD004")

def download_cmapss(dest_dir, url=CMAPSS_URL, force=False):
    dest = pathlib.Path(dest_dir).expanduser()
    dest.mkdir(parents=True, exist_ok=True)
    expected = [dest / f"{kind}_{fd}.txt" for fd in FD_ALL for kind in ("train", "test", "RUL")]
    if not force and all(p.is_file() for p in expected):
        return dest

    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        outer = tmp / "cmapss.zip"
        urllib.request.urlretrieve(url, outer)
        with zipfile.ZipFile(outer) as z:
            z.extractall(tmp)
        inner = next(tmp.rglob("CMAPSSData.zip"), None)
        if inner is None:
            raise FileNotFoundError("CMAPSSData.zip not found in the downloaded archive.")
        with zipfile.ZipFile(inner) as z:
            z.extractall(dest)
    return dest

def prepare_data(fd, dir_path):
    data_dir = pathlib.Path(dir_path)
    index_names = ['Unit', 'Cycle']
    setting_names = ['Altitude', 'Mach', 'TRA']
    sensor_names = ['T20', 'T24', 'T30', 'T50', 'P20', 'P15', 'P30', 'Nf', 'Nc', 'epr',
                    'Ps30', 'phi', 'NRf', 'NRc', 'BPR', 'farB', 'htBleed', 'Nf_dmd',
                    'PCNfR_dmd', 'W31', 'W32']
    col_names = index_names + setting_names + sensor_names

    train_path = data_dir / f"train_{fd}.txt"
    test_path = data_dir / f"test_{fd}.txt"
    rul_path = data_dir / f"RUL_{fd}.txt"

    for p in [train_path, test_path, rul_path]:
        if not p.is_file():
            raise FileNotFoundError(f"Missing file: {p}")

    df_train = pd.read_csv(train_path, names=col_names, on_bad_lines='warn', sep=r'\s+')
    df_test = pd.read_csv(test_path, names=col_names, on_bad_lines='warn', sep=r'\s+')
    y_test = pd.read_csv(rul_path, names=["RUL"], on_bad_lines='warn', sep=r'\s+')

    rul_train = df_train.groupby('Unit')['Cycle'].max().reset_index()
    rul_train.columns = ['Unit', 'max']
    df_train = df_train.merge(rul_train, on='Unit', how='left')
    df_train['RUL'] = df_train['max'] - df_train['Cycle']
    df_train.drop('max', axis=1, inplace=True)

    return df_train, df_test, y_test

def add_operating_condition(df):
    df = df.copy()
    df['Altitude'] = df['Altitude'].round()
    df['Mach'] = df['Mach'].round(2)
    df['TRA'] = df['TRA'].round()
    df['op_cond'] = (df['Altitude'].astype(str) + '_'
                     + df['Mach'].astype(str) + '_'
                     + df['TRA'].astype(str))
    return df

def fit_condition_scalers(df_train, sensor_names):
    scalers = {}
    for cond, g in df_train.groupby('op_cond'):
        sc = MinMaxScaler(feature_range=(-1, 1))
        sc.fit(g[sensor_names])
        scalers[cond] = sc
    return scalers

def transform_with_condition_scalers(df, sensor_names, scalers):
    df_out = df.copy()
    df_out[sensor_names] = df_out[sensor_names].astype('float64')
    for cond, sc in scalers.items():
        idx = df_out['op_cond'] == cond
        if idx.any():
            df_out.loc[idx, sensor_names] = sc.transform(df_out.loc[idx, sensor_names])

    unseen = set(df_out['op_cond'].unique()) - set(scalers.keys())
    if unseen:
        raise UnseenConditionError(unseen)
    return df_out

def exponential_smoothing(df, sensors, n_samples=0, alpha=0.3, unit_col="Unit", time_col="Cycle"):
    df_out = df.copy()
    if unit_col not in df_out.columns:
        raise ValueError(f"Column '{unit_col}' not found in dataframe")
    if time_col in df_out.columns:
        df_out = df_out.sort_values([unit_col, time_col])
    else:
        df_out = df_out.sort_values([unit_col])

    sensor_cols = [s for s in sensors if s in df_out.columns]
    if len(sensor_cols) == 0:
        raise ValueError("No sensor columns found in dataframe for smoothing.")

    smoothed = (
        df_out.groupby(unit_col, group_keys=False)[sensor_cols]
              .apply(lambda x: x.ewm(alpha=alpha, adjust=False).mean())
    )
    df_out[sensor_cols] = smoothed

    if n_samples and n_samples > 0:
        df_out = df_out[df_out.groupby(unit_col).cumcount() >= n_samples].copy()

    return df_out

def scale_smooth(fit_df, dfs, sensor_cols, alpha):
    scalers = fit_condition_scalers(fit_df, sensor_cols)
    out = []
    for d in dfs:
        d = transform_with_condition_scalers(d, sensor_cols, scalers)
        d = exponential_smoothing(d, sensor_cols, 0, alpha)
        out.append(d)
    return out

def rul_piecewise_fct(df, rul):
    df = df.copy()
    df['RUL'] = df['RUL'].clip(upper=rul)
    return df

def split_by_unit(df_train, unit_col="Unit", val_ratio=0.2, seed=42):
    rng = np.random.default_rng(seed)
    units = df_train[unit_col].unique()
    rng.shuffle(units)
    n_val = max(1, int(len(units) * val_ratio))
    val_units = set(units[:n_val])
    train_units = set(units[n_val:])
    train_in = df_train[df_train[unit_col].isin(train_units)].copy()
    val_in = df_train[df_train[unit_col].isin(val_units)].copy()
    return train_in, val_in

def make_windows(df, sequence_length, feature_cols, unit_col="Unit", time_col="Cycle"):
    df = df.sort_values([unit_col, time_col])
    X = []
    for u, g in df.groupby(unit_col):
        data = g[feature_cols].to_numpy(dtype=np.float32)
        n = len(data)
        if n < sequence_length:
            continue
        for i in range(n - sequence_length + 1):
            X.append(data[i:i + sequence_length])
    return np.stack(X) if X else np.empty((0, sequence_length, len(feature_cols)), dtype=np.float32)


def make_labels(df, sequence_length, label_col="RUL", unit_col="Unit", time_col="Cycle"):
    df = df.sort_values([unit_col, time_col])
    y = []
    for u, g in df.groupby(unit_col):
        labels = g[label_col].to_numpy(dtype=np.float32)
        n = len(labels)
        if n < sequence_length:
            continue
        y.extend(labels[sequence_length - 1:])
    return np.array(y, dtype=np.float32).reshape(-1, 1)


def make_last_windows_test(df_test, sequence_length, feature_cols, y_test_df,
                           unit_col="Unit", time_col="Cycle", mask_value=0.0):
    df_test = df_test.sort_values([unit_col, time_col])
    rul_map = {i + 1: float(r) for i, r in enumerate(y_test_df["RUL"].to_numpy())}

    X_list, y_list = [], []
    for u, g in df_test.groupby(unit_col):
        data = g[feature_cols].to_numpy(dtype=np.float32)
        if len(data) < sequence_length:
            pad = np.full((sequence_length, len(feature_cols)), mask_value, dtype=np.float32)
            pad[-len(data):, :] = data
            x = pad
        else:
            x = data[-sequence_length:, :]
        X_list.append(x)
        y_list.append(rul_map[u])

    X = np.stack(X_list, axis=0) if X_list else np.empty((0, sequence_length, len(feature_cols)), dtype=np.float32)
    y = np.array(y_list, dtype=np.float32).reshape(-1, 1)
    return X, y


def clip_predictions_np(y_pred, rul_cap=None):
    y_pred = np.asarray(y_pred).reshape(-1)
    if rul_cap is None:
        return np.clip(y_pred, 0.0, np.inf)
    return np.clip(y_pred, 0.0, float(rul_cap))

def get_data(path, fd, sensor_names, alpha, piecewise_rul, sequence_length):
    df_train, df_test, y_test = prepare_data(fd, path)
    print(f"Data loaded: train={df_train.shape}, test={df_test.shape}, y_test={y_test.shape}")
    df_train = rul_piecewise_fct(df_train, piecewise_rul)
    df_train, df_val = split_by_unit(df_train, val_ratio=0.2, seed=42)
    return {
        "train": add_operating_condition(df_train),
        "val": add_operating_condition(df_val),
        "test": add_operating_condition(df_test),
        "y": y_test,
    }

def cmapss_transform(sensor_cols, alpha=0.3):
    cols = list(sensor_cols)

    def _transform(fit_df: pd.DataFrame, dfs):
        present = [c for c in cols if c in fit_df.columns]
        return scale_smooth(fit_df, dfs, present, alpha)

    return _transform

class TSPreprocessing(_BaseTSPreprocessing):
    def __init__(self, sensor_cols, *, unit_col="Unit", time_col="Cycle",
                 rul_col="RUL", seq_len=35, alpha=0.3):
        cols = list(sensor_cols)
        super().__init__(cols, rul_col, unit_col=unit_col, time_col=time_col,
                         seq_len=seq_len, transform=cmapss_transform(cols, alpha))
