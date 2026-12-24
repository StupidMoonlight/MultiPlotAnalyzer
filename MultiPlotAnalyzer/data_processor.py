import os
import pandas as pd
import numpy as np


def _detect_txt_delimiter(filepath):
    with open(filepath, 'r', encoding='gbk', errors='ignore') as f:
        first_line = f.readline()

    if '\t' in first_line:
        return '\t'
    return None


def _read_txt(filepath):
    delimiter = _detect_txt_delimiter(filepath)
    if delimiter is not None:
        df = pd.read_csv(filepath, sep=delimiter, encoding='gbk', engine='python')
    else:
        df = pd.read_csv(filepath, sep=r'\s+', encoding='gbk', engine='python')
    return df


def _read_csv(filepath):
    try:
        return pd.read_csv(filepath, encoding='utf-8-sig')
    except UnicodeDecodeError:
        return pd.read_csv(filepath, encoding='gbk', encoding_errors='ignore')


def _is_numeric_row(series):
    numeric = pd.to_numeric(series, errors='coerce')
    return numeric.notna().sum() >= max(1, int(len(series) * 0.5))


def _read_excel(filepath):
    raw = pd.read_excel(filepath, header=None)

    # 自动识别表头结构：
    # 旧格式（处理后.xlsx）：第0行=代码名，第1行=中文名，第2行=单位，第3行起为数据
    # 新格式（普通数据.xlsx）：第0行=名称（首行即名称），第1行起为数据
    if _is_numeric_row(raw.iloc[1]):
        columns = [str(c) if not pd.isna(c) else f'未命名{i}' for i, c in enumerate(raw.iloc[0].tolist())]
        df = raw.iloc[1:].reset_index(drop=True)
        df.columns = columns
    else:
        code_names = raw.iloc[0].tolist()
        chinese_names = raw.iloc[1].tolist()

        columns = pd.MultiIndex.from_arrays([chinese_names, code_names])

        df = raw.iloc[3:].reset_index(drop=True)
        df.columns = columns

    for col in df.columns:
        try:
            df[col] = pd.to_numeric(df[col])
        except (ValueError, TypeError):
            pass

    return df


def _move_column_to_front(df, column_name):
    cols = list(df.columns)
    if column_name in cols:
        cols.insert(0, cols.pop(cols.index(column_name)))
        df = df[cols]
    return df


def load_data(filepath, time_column=None):
    _, ext = os.path.splitext(filepath)
    ext = ext.lower()

    if ext == '.txt':
        df = _read_txt(filepath)
    elif ext == '.csv':
        df = _read_csv(filepath)
    elif ext in ('.xlsx', '.xls'):
        df = _read_excel(filepath)
    else:
        raise ValueError(f'不支持的文件格式: {ext}')

    for col in df.columns:
        try:
            df[col] = pd.to_numeric(df[col])
        except (ValueError, TypeError):
            pass

    if time_column is not None:
        df = remove_duplicate_time(df, time_column)

    return df


def remove_duplicate_time(df, time_column):
    if time_column not in df.columns:
        raise KeyError(f'时间列 "{time_column}" 不存在，可用列: {list(df.columns)}')

    time_values = df[time_column].to_numpy()
    mask = np.ones(len(time_values), dtype=bool)
    mask[1:] = time_values[1:] != time_values[:-1]

    return df.loc[mask].reset_index(drop=True)