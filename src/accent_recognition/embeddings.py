"""Read clip embeddings from a file made by scripts/make_embeddings.py

An embedding is a vector from a pretrained speech model. The file holds one vector for each
layer of that model, for each clip. This module picks one layer and, if you want, some of the
accents. It uses only numpy, so the production image can include it
"""
import json

import numpy as np


def load_embeddings(path, layer, accents=None):
    """Return X, y, groups, classes. The same shape as build_dataset gives (without the paths)

    layer    which layer of the speech model to use (0 is the first)
    accents  a list of accent names to keep. None keeps all of them. The labels start at 0 again
    """
    data = np.load(path, allow_pickle=False)
    embeddings = data["embeddings"]
    if not 0 <= layer < embeddings.shape[1]:
        raise ValueError(f"layer must be from 0 to {embeddings.shape[1] - 1}")
    classes = json.loads(str(data["classes"]))
    y, groups = data["y"], data["groups"]

    keep = np.ones(len(y), dtype=bool)
    if accents:
        unknown = [a for a in accents if a not in classes]
        if unknown:
            raise ValueError(f"unknown accents: {unknown}. The file has: {classes}")
        chosen = sorted(accents)
        old_labels = [classes.index(a) for a in chosen]
        keep = np.isin(y, old_labels)
        new_label = {old: new for new, old in enumerate(old_labels)}
        y = np.array([new_label[v] for v in y[keep]], dtype=y.dtype)
        classes = chosen
    else:
        y = y.copy()

    X = embeddings[keep, layer, :].astype(np.float32)
    return X, y, groups[keep], classes