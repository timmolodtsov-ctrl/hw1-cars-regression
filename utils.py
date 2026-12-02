import pickle

import numpy as np
import pandas as pd

UNIT_COLS = ['mileage', 'engine', 'max_power']
RAW_FEATURES = ['year', 'km_driven', 'fuel', 'seller_type', 'transmission',
                'owner', 'mileage', 'engine', 'max_power', 'seats']


def load_artifact(path='model.pickle'):
    with open(path, 'rb') as f:
        return pickle.load(f)


def to_float(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype('string').str.extract(r'(\d+\.?\d*)', expand=False), errors='coerce')


def prepare_features(df: pd.DataFrame, art: dict) -> pd.DataFrame:
    missing = [c for c in RAW_FEATURES if c not in df.columns]
    if missing:
        raise ValueError('В файле нет обязательных столбцов: ' + ', '.join(missing))
    df = df[RAW_FEATURES].copy()
    for c in UNIT_COLS:
        df[c] = to_float(df[c])
    for c in ['year', 'km_driven']:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    for c, med in art['medians'].items():
        df[c] = pd.to_numeric(df[c], errors='coerce').fillna(med)
    if df[['year', 'km_driven']].isna().any().any():
        raise ValueError('В столбцах year и km_driven есть пустые или нечисловые значения.')
    df['engine'] = df['engine'].round().astype(int)
    df['seats'] = df['seats'].round().astype(int)
    return df[art['num_cols'] + art['cat_cols']]


def predict(df: pd.DataFrame, art: dict) -> np.ndarray:
    X = prepare_features(df, art)
    num = art['scaler'].transform(X[art['num_cols']])
    cat = art['ohe'].transform(X[art['cat_cols']])
    X_full = pd.DataFrame(np.hstack([num, cat]), columns=art['feature_names'], index=X.index)
    return art['model'].predict(X_full)


def load_clean_train(path, art) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.drop_duplicates(subset=[c for c in df.columns if c != 'selling_price'], keep='first').reset_index(drop=True)
    feats = prepare_features(df, art)
    out = feats.copy()
    out.insert(0, 'name', df['name'])
    out['selling_price'] = df['selling_price']
    return out
