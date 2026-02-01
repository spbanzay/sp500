import pandas as pd
import numpy as np

def memory_reducer(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)

    for col in df.columns:
        col_type = df[col].dtype

        if col_type == object:
            continue

        col_min = df[col].min()
        col_max = df[col].max()

        if pd.api.types.is_integer_dtype(col_type):
            if col_min >= np.iinfo(np.int8).min and col_max <= np.iinfo(np.int8).max:
                df[col] = df[col].astype(np.int8)
            elif col_min >= np.iinfo(np.int16).min and col_max <= np.iinfo(np.int16).max:
                df[col] = df[col].astype(np.int16)
            elif col_min >= np.iinfo(np.int32).min and col_max <= np.iinfo(np.int32).max:
                df[col] = df[col].astype(np.int32)
            else:
                df[col] = df[col].astype(np.int64)

        elif pd.api.types.is_float_dtype(col_type):
            df[col] = df[col].astype(np.float32)
    return df
