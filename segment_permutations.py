"""Read and write permutation banks with one CSV row per labeled segment."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd


IDENTITY_COLUMNS = ["participant", "run", "label", "segment_start_TR", "segment_end_TR_exclusive"]


def write_permutations(path, metadata, permutations):
    metadata = metadata.reset_index(drop=True)
    participants = metadata.participant.astype(str)
    folds = {participant: fold for fold, participant in enumerate(np.unique(participants), start=1)}
    saved = pd.DataFrame({
        "segment_index": metadata.index,
        "fold": participants.map(folds),
        "participant": metadata.participant,
        "run": metadata.run,
        "permuted_TR_indices": [json.dumps(row.tolist(), separators=(",", ":")) for row in permutations],
    })
    for column in IDENTITY_COLUMNS:
        saved[column] = metadata[column]
    saved["BP"] = "nearest"
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, suffix=".csv.tmp", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            saved.to_csv(handle, index=False)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def read_permutations(path, metadata, n_trs):
    saved = pd.read_csv(path)
    if saved.segment_index.duplicated().any() or set(saved.segment_index) != set(range(len(metadata))):
        raise ValueError(f"Invalid permutation segment indices: {path}")
    saved = saved.set_index("segment_index").loc[np.arange(len(metadata))]
    if (not saved[IDENTITY_COLUMNS].reset_index(drop=True).equals(metadata[IDENTITY_COLUMNS].reset_index(drop=True))
            or not saved.BP.eq("nearest").all()):
        raise ValueError(f"Permutation bank does not match nearest segment identities: {path}")
    indices = np.asarray([json.loads(value) for value in saved.permuted_TR_indices])
    shape = (len(metadata), n_trs)
    if (indices.shape != shape or not np.issubdtype(indices.dtype, np.integer)
            or not np.all(np.sort(indices, axis=-1) == np.arange(n_trs))):
        raise ValueError(f"Invalid saved time permutations: {path}")
    return indices
