import numpy as np
import pandas as pd
import os
import time
import multiprocessing
import gc
from concurrent.futures import ProcessPoolExecutor
from data_provider.uea import subsample, Normalizer
from sktime.datasets import load_from_tsfile_to_dataframe
from LORR.ORE.EncodeORE import EncodeORE
from LORR.ORE.tree_regu_ore import Tree, tree_regulation

model_id = 'Strawberry'
ORIGINAL_DIM_MAP = {
    'Heartbeat': 61,
    'SelfRegulationSCP1': 6,
    'UWaveGestureLibrary': 3,
    'Chinatown': 1,
    'Cricket': 6,
    'PenDigits': 2,
    'RacketSports': 6,
    'Strawberry': 1,
}
ORIGINAL_DIM = ORIGINAL_DIM_MAP.get(model_id, 1)


def column_encryption_worker(col_data, tree_instance, ore_instance, is_train=True):
    try:
        encORE_strings = ore_instance.encode_encryption_ORE(col_data.tolist())

        col_result = tree_regulation(tree_instance, encORE_strings, 0, 10 ** 10)

        if is_train:
            return tree_instance, col_result
        else:
            del tree_instance
            del encORE_strings
            return None, col_result
    except Exception as e:
        return e, None


def process_to_3d_numpy(df):
    num_samples, num_dims = df.shape
    lengths = df.iloc[:, 0].apply(len).values
    max_seq_len = lengths.max()
    data_3d = np.full((num_samples, max_seq_len, num_dims), np.nan)
    for dim_i in range(num_dims):
        col_series = df.iloc[:, dim_i].values
        for sample_i, series in enumerate(col_series):
            data_3d[sample_i, :len(series), dim_i] = series
    return data_3d, max_seq_len


def encrypt_ts_combined(train_ts_path, test_ts_path, train_output_path, test_output_path, opeTreeList, oreList,
                        normalizer, limit_size=None):
    df_train, labels_train = load_from_tsfile_to_dataframe(train_ts_path, return_separate_X_and_y=True,
                                                           replace_missing_vals_with='NaN')
    labels_train_series = pd.Series(labels_train, dtype="category")
    labels_train_codes = labels_train_series.cat.codes.values
    df_test, labels_test = load_from_tsfile_to_dataframe(test_ts_path, return_separate_X_and_y=True,
                                                         replace_missing_vals_with='NaN')
    labels_test_series = pd.Series(labels_test, dtype="category")
    labels_test_codes = labels_test_series.cat.codes.values
    df = pd.concat([df_train, df_test], ignore_index=True)
    labels_series = pd.Series(np.concatenate([labels_train, labels_test]), dtype="category")
    labels_codes = np.concatenate([labels_train_codes, labels_test_codes])
    labels_codes = labels_series.cat.codes.values

    train_size = len(df_train)
    if df.applymap(len).values.var() > 0:
        df = df.applymap(subsample)

    if limit_size:
        df_train_limited = df.iloc[:int(limit_size)]
        labels_codes_train_limited = labels_codes[:int(limit_size)]
        df = pd.concat([df_train_limited, df.iloc[train_size:]], ignore_index=True)
        labels_codes = np.concatenate([labels_codes_train_limited, labels_codes[train_size:]])
        train_size = int(limit_size)
        labels_series = pd.Series(labels_series.cat.categories[labels_codes], dtype="category")

    data_3d, seq_len = process_to_3d_numpy(df)
    num_samples, _, num_feats = data_3d.shape

    if np.isnan(data_3d).any():
        for i in range(num_samples):
            sample_df = pd.DataFrame(data_3d[i])
            data_3d[i] = sample_df.interpolate(method='linear', limit_direction='both').fillna(0).values

    fft_amps = np.abs(np.fft.fft(data_3d, axis=1))
    extended_3d = np.concatenate([data_3d, fft_amps], axis=2)
    final_dim = 2 * num_feats
    extended_flat = extended_3d.reshape(-1, final_dim)
    feature_df = pd.DataFrame(extended_flat)
    feature_df = normalizer.normalize(feature_df)
    del data_3d, fft_amps, extended_3d, extended_flat
    gc.collect()
    workers = min(multiprocessing.cpu_count(), final_dim)
    updated_trees = [None] * final_dim
    encrypted_columns = [None] * final_dim
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(column_encryption_worker, feature_df.iloc[:, i].values,
                            opeTreeList[i], oreList[i], is_train=True): i
            for i in range(final_dim)
        }
        for future in futures:
            idx = futures[future]
            res_tree, res_data = future.result()
            if isinstance(res_tree, Exception):
                raise res_tree
            encrypted_columns[idx] = res_data
            updated_trees[idx] = res_tree
            gc.collect()
    encrypted_3d = np.array(encrypted_columns).T.reshape(num_samples, seq_len, final_dim)
    encrypted_train_3d = encrypted_3d[:train_size]
    encrypted_test_3d = encrypted_3d[train_size:]
    labels_train_codes = labels_codes[:train_size]
    labels_test_codes = labels_codes[train_size:]
    os.makedirs(os.path.dirname(train_output_path), exist_ok=True)
    with open(train_output_path, "w", encoding="utf-8") as f:
        header = [
            f"@problemName {model_id}", "@timeStamps false", "@missing false",
            "@univariate false", f"@dimensions {final_dim}", "@equalLength true",
            f"@seriesLength {seq_len}", "@classLabel true " + " ".join(map(str, labels_series.cat.categories)),
            "@data"
        ]
        f.write("\n".join(header) + "\n")

        for i in range(train_size):
            sample_mat = encrypted_train_3d[i].T
            dim_strs = [",".join(map(str, row)) for row in sample_mat]
            f.write(":".join(dim_strs) + f":{labels_train_codes[i]}\n")
    os.makedirs(os.path.dirname(test_output_path), exist_ok=True)
    with open(test_output_path, "w", encoding="utf-8") as f:
        header = [
            f"@problemName {model_id}", "@timeStamps false", "@missing false",
            "@univariate false", f"@dimensions {final_dim}", "@equalLength true",
            f"@seriesLength {seq_len}", "@classLabel true " + " ".join(map(str, labels_series.cat.categories)),
            "@data"
        ]
        f.write("\n".join(header) + "\n")

        test_size = num_samples - train_size
        for i in range(test_size):
            sample_mat = encrypted_test_3d[i].T
            dim_strs = [",".join(map(str, row)) for row in sample_mat]
            f.write(":".join(dim_strs) + f":{labels_test_codes[i]}\n")
    del encrypted_columns, encrypted_3d, encrypted_train_3d, encrypted_test_3d
    gc.collect()
    return updated_trees


if __name__ == "__main__":
    FINAL_DIM = ORIGINAL_DIM * 2
    opeTreeList = [Tree() for _ in range(FINAL_DIM)]
    oreList = [EncodeORE(k=10, l1=30, l2=10) for _ in range(FINAL_DIM)]
    normalizer = Normalizer(norm_type="standardization")
    total_start = time.time()
    try:
        opeTreeList = encrypt_ts_combined(
            train_ts_path=f"",
            test_ts_path=f"",
            train_output_path=f"",
            test_output_path=f"",
            opeTreeList=opeTreeList,
            oreList=oreList,
            normalizer=normalizer,
        )
    finally:
        del opeTreeList
        del oreList
        gc.collect()
