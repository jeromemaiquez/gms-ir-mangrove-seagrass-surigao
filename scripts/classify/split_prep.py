import numpy as np
import pandas as pd
import xarray as xr

from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold
from ml_config import AOI, Config


def sample_aoi(
    aoi: AOI,
    feats: xr.DataArray,
    labels: xr.DataArray,
    cfg: Config,
    rng: np.random.Generator
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns (balanced_df, natural_df) for one AOI.
        balanced_df : equal pixels per class (capped) -> training / inner validation
        natural_df  : random labeleld pixels, true class mix -> outer TEST metrics
    Columns: aoi, x, y, label, <features...>
    """

    fs = feats.stack(pixel=('y', 'x'))
    lab = labels.stack(pixel=('y', 'x')).values
    valid = np.isfinite(lab) & fs.notnull().all('band').values
    idx = np.flatnonzero(valid)
    y_all = lab[idx].astype(int)

    keep_bal = np.concatenate[(
        rng.choice(
            idx[y_all == c]),
            size=min(cfg.n_per_class_train, int((y_all == c).sum())
        ),
        for c in (0, 1) if (y_all == c).any()
    )]

    keep_nat = rng.choice(idx, size=min(cfg.n_test_max, idx.size), replace=False)

    def to_df(sel: np.ndarray) -> pd.DataFrame:
        sub = fs.isel(pixel=sel)
        df = pd.DataFrame(
            sub.transpose('pixel', 'band').values,
            columns=[str(b) for b in sub['band'].values]
        )
        df.insert(0, 'label', lab[sel].astype(int))
        df.insert(0, 'y', sub['y'].values)
        df.insert(0, 'x', sub['x'].values)
        df.insert(0, 'aoi', aoi.name)
        return df

    return to_df(keep_bal), to_df(keep_nat)


def assign_blocks(df: pd.DataFrame, block_size: float) -> pd.DataFrame:
    """Add a unique spatial block id (grid cell, per AOI) and AOI-separated planar coords."""
    ...