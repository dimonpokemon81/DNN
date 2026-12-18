# ##################################################################### #
#                                                                       #
#  DNN_D - 'D'ynamic 'N'eural 'N'etwork 'D'ata sets                     #
#                                                                       #
#  @author: Pisekov Dmitriy                                             #
#           dimonpokemon81 (github)                                     #
#           pisekovdmitriy@gmail.com                                    #
#                                                                       #
# ##################################################################### #

import os
import ssl
from ucimlrepo import fetch_ucirepo   # (pip or pip3) install ucimlrepo
import numpy as np


def fetchUCIDataSet(id, name="sample", path="", frc=False,
                    size=None, norm=True, oneHot=True,
                    shuffle=True, seed=None):
    """

    `id`      -> Dataset ID for UCI ML Repository \n
    `frc`     -> force to fetch fresh data \n
    `size`    -> None (full dataset) or int (slice first `size` samples after optional shuffle) \n
    `norm`    -> Input scaling mode: \n
                   True / 'global' -> global max scaling to [0, 1] (`X / X.max()`) \n
                   'col'           -> per-feature min-max scaling to [0, 1] \n
                   'mapminmax'     -> MATLAB `mapminmax` per-feature scaling to [-1, 1] \n
                   False / None    -> no normalization (raw values) \n
    `oneHot`  -> convert integer targets to one-hot vectors \n
    `shuffle` -> randomly shuffle samples before slicing `size` (default: True) \n
    `seed`    -> optional random seed for reproducible shuffling when `shuffle=True` \n

    Note:
    When `oneHot=True`, the network output layer must have `num_cls` neurons
    (matching `T-size` printed on load).

    ---

    id=53  (Q = 150, num_cls (T-size) = 3, X-size = 4 -> sepal & petal measurements)
    Iris Flowers
    https://archive.ics.uci.edu/dataset/53

    id=59  (Q = 20000, num_cls (T-size) = 26, X-size = 16 -> 16 statistical features, 
    not pixels)
    Letter Recognition
    https://archive.ics.uci.edu/dataset/59

    id=80  (Q= 5620,num_cls (T-size) = 10, X-size = 64 -> 8x8 pixel bitmap)
    Optical Recognition of Handwritten Digits
    https://archive.ics.uci.edu/dataset/80

    id=109 (Q = 178, num_cls (T-size) = 3, X-size = 13 -> chemical analysis
    measurements)
    Wine
    https://archive.ics.uci.edu/dataset/109

    id=602 (Q = 13611, num_cls (T-size) = 7, X-size = 16 -> geometric bean
    shape features)
    Dry Bean
    https://archive.ics.uci.edu/dataset/602

    """

    SCRIPT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "DATASETS") if path == "" else path

    X_FILE = os.path.join(SCRIPT_DIR, f"{name}_features.csv")
    T_FILE = os.path.join(SCRIPT_DIR, f"{name}_targets.csv")
    C_FILE = os.path.join(SCRIPT_DIR, f"{name}_classes.txt")
    class_names = None

    need_fetch = frc or not (os.path.exists(X_FILE) and os.path.exists(T_FILE) and
                            os.path.exists(C_FILE))

    if not need_fetch:
        X = np.loadtxt(X_FILE, delimiter=",")
        T = np.loadtxt(T_FILE, delimiter=",")
        with open(C_FILE, "r", encoding="utf-8") as f:
            class_names = [line.strip()
                           for line in f if line.strip() != ""]
    else:
        print("[ fetchUCIDataSet ] 🌐 Downloading dataset from UCI repository...")
        ssl._create_default_https_context = ssl._create_unverified_context

        dataset = fetch_ucirepo(id=id)
        X = dataset.data.features.to_numpy()
        T = dataset.data.targets.to_numpy()

        # convert string or non-contiguous integer targets to contiguous 
        # 0-based indices
        raw_t = T.flatten()
        if raw_t.dtype.kind in {'U', 'S', 'O'}:
            raw_t = np.array([str(c).strip() for c in raw_t])
        else:
            raw_t = raw_t.astype(int)

        uniq_labels, T_mapped = np.unique(raw_t, return_inverse=True)
        class_names = [str(c) for c in uniq_labels]
        T = T_mapped.reshape(-1, 1)

        # save files locally [ as numpy / text ]
        os.makedirs(SCRIPT_DIR, exist_ok=True)
        np.savetxt(X_FILE, X, delimiter=",")
        np.savetxt(T_FILE, T, delimiter=",", fmt="%d")
        with open(C_FILE, "w", encoding="utf-8") as f:
            f.write("\n".join(class_names) + "\n")

    X = X.astype(np.float64)
    t_flat = T.flatten().astype(int)
    num_cls = len(class_names)

    # normalize inputs (on full dataset before slicing)
    if norm is True or norm == 'global':
        max_val = X.max()
        if max_val > 0:
            X = X / max_val
    elif norm == 'col':
        col_min = X.min(axis=0)
        col_max = X.max(axis=0)
        denom = col_max - col_min
        X = (X - col_min) / np.where(denom == 0, 1, denom)
    elif norm == 'mapminmax':
        col_min = X.min(axis=0)
        col_max = X.max(axis=0)
        denom = col_max - col_min
        X = np.where(denom == 0, 0.0,
                     2.0 * (X - col_min) / np.where(denom == 0, 1, denom) - 1.0)
    elif norm not in (False, None):
        raise ValueError(
            f"[ fetchUCIDataSet ] Invalid 'norm' value: {norm!r}. "
            "Expected True, 'global', 'col', 'mapminmax', or False."
        )

    # optional shuffle before slicing
    if shuffle:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(X))
        X = X[perm]
        t_flat = t_flat[perm]

    # reduce sample size for fast tests/debug
    if size is not None:
        X = X[:size]
        t_flat = t_flat[:size]

    # convert targets to one-hot vectors
    if oneHot:
        m = len(t_flat)
        T = np.zeros((m, num_cls), dtype=np.float64)
        T[np.arange(m), t_flat] = 1.0
    else:
        T = t_flat

    print(f"[ fetchUCIDataSet ] Sample-size: {len(X)}  X-size: {X.shape[1]}" +
          f"  T-size: {T.shape[1] if T.ndim > 1 else 1}")

    return X, T, class_names


def printVectorAsSqMatrix(X, pos, prefix="\n"):
    """
    The vector must be of a size that allows it to be 
    transformed into a square matrix.

    ex: 36->6x6, 64->8x8, ...
    """

    # reshape to matrix
    r = int(np.sqrt(X[pos].size))
    digit_matrix = X[pos].reshape(r, r)
    if prefix != "":
        print(prefix)

    for row in digit_matrix:
        # If the pixel value is dark (> 7), print a block '██'
        # If it is light, print two spaces '  ' (this keeps it proportional)
        line = "".join("██" if pixel > 7 else "  " for pixel in row)
        print(line)
