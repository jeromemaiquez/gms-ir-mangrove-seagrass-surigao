import logging

import numpy as np
import pandas as pd
import xarray as xr

from sklearn.model_selection import StratifiedGroupKFold
from scipy.spatial import KDTree
from ml_config import AOI, Config

logger = logging.getLogger("spatial_validation")

def sample_aoi_deprecated(
    aoi: AOI,
    features: xr.DataArray,
    labels: xr.DataArray,
    config: Config,
    random_generator: np.random.Generator
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns (balanced_df, natural_df) for one AOI.
        balanced_df : equal pixels per class (capped) -> training / inner validation
        natural_df  : random labeleld pixels, true class mix -> outer TEST metrics
    Columns: aoi, x, y, label, <features...>
    """

    stacked_features = features.stack(pixel=('y', 'x'))
    label_values = labels.stack(pixel=('y', 'x')).values
    is_valid = np.isfinite(label_values) & stacked_features.notnull().all('band').values
    valid_indices = np.flatnonzero(is_valid)
    valid_labels = label_values[valid_indices].astype(int)

    balanced_indices = np.concatenate[(
        random_generator.choice(
            valid_indices[valid_labels == class_label],
            size=min(config.n_per_class_train, int((valid_labels == class_label).sum()))
        )
        for class_label in (0, 1) if (valid_labels == class_label).any()
    )]

    natural_indices = random_generator.choice(
        valid_indices, 
        size=min(config.n_test_max, valid_indices.size), 
        replace=False
    )

    def build_df(selected_indices: np.ndarray) -> pd.DataFrame:
        subset = stacked_features.isel(pixel=selected_indices)
        df = pd.DataFrame(
            subset.transpose('pixel', 'band').values,
            columns=[str(b) for b in subset['band'].values]
        )
        df.insert(0, 'label', label_values[selected_indices].astype(int))
        df.insert(0, 'y', subset['y'].values)
        df.insert(0, 'x', subset['x'].values)
        df.insert(0, 'aoi', aoi.name)
        return df

    return build_df(balanced_indices), build_df(natural_indices)


def sample_aoi(
    aoi: AOI,
    features: xr.DataArray,
    labels: xr.DataArray,
    config: Config,
    random_generator: np.random.Generator
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns (balanced_df, natural_df) for one AOI.
        balanced_df : equal pixels per class (capped) -> training / inner validation
        natural_df  : random labeleld pixels, true class mix -> outer TEST metrics
    Columns: aoi, x, y, label, <features...>
    """

    # 1) Which pixels are usable? A small (y, x) boolean raster, evaluated per chunk
    features_present = features.notnull().all("band").compute().values
    label_values = labels.values
    row_indices, col_indices = np.nonzero(np.isfinite(label_values) & features_present)
    valid_labels = label_values[row_indices, col_indices].astype(int)

    # 2) Choose pixels from the labels aone; no feature values have been read yet
    balanced_positions = np.concatenate([
        random_generator.choice(
            np.flatnonzero(valid_labels == class_label),
            size=min(config.n_per_class_train, int((valid_labels == class_label).sum())),
            replace=False
        )
        for class_label in (0, 1) if (valid_labels == class_label).any()
    ])

    natural_positions = random_generator.choice(
        row_indices.size, size=min(config.n_test_max, row_indices.size), replace=False
    )

    # 3) Read feature values only at the chosen pixels (pointwise lookup across chunks)
    def build_df(selected_positions: np.ndarray) -> pd.DataFrame:
        subset = features.isel(
            y=xr.DataArray(row_indices[selected_positions], dims='pixel'),
            x=xr.DataArray(col_indices[selected_positions], dims='pixel')
        )

        df = pd.DataFrame(
            subset.transpose('pixel', 'band').values,
            columns=[str(name) for name in subset['band'].values]
        )

        df.insert(0, 'label', valid_labels[selected_positions])
        df.insert(0, 'y', subset['y'].values)
        df.insert(0, 'x', subset['x'].values)
        df.insert(0, 'aoi', aoi.name)

        return df

    return build_df(balanced_positions), build_df(natural_positions)


def assign_blocks(samples: pd.DataFrame, block_size_m: float) -> pd.DataFrame:
    """Add a unique spatial block id (grid cell, per AOI) and AOI-separated planar coords."""
    
    block_col_index = np.floor(samples["x"] / block_size_m).astype(int).astype(str)
    block_row_index = np.floor(samples["y"] / block_size_m).astype(int).astype(str)
    
    samples = samples.copy()
    samples["block"] = samples["aoi"] + "_" + block_col_index + "_" + block_row_index

    # Offset each AOI by 1e9 m so KD-tree neighbors can never cross AOIs/UTM zones
    aoi_codes = samples["aoi"].astype("category").cat.codes.to_numpy()
    samples["aoi_x"] = samples["x"].to_numpy() + aoi_codes * 1e9
    samples["aoi_y"] = samples["y"].to_numpy()

    return samples


def buffered_block_splits(
    samples: pd.DataFrame,
    n_splits: int,
    buffer_m: float,
    seed: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    "Stratified block k-fold: training pixels within `buffer_m` of any validation pixel are dropped."
    
    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=seed
    )

    coords = samples[["aoi_x", "aoi_y"]].to_numpy()
    splits = []

    for training_indices, validation_indices in splitter.split(
        samples, 
        samples["label"], 
        groups=samples["block"]
    ):
        if buffer_m > 0:
            distances, _ = KDTree(coords[validation_indices]).query(
                coords[training_indices], k=1, 
                distance_upper_bound=buffer_m
            )
            training_indices = training_indices[np.isinf(distances)]
        splits.append((training_indices, validation_indices))
    
    return splits


def leave_one_aoi_splits(samples: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    """Each AOI in `samples` serves once as the validation fold (disjoint scenes -> no buffer)."""

    aoi_names = samples["aoi"].to_numpy()

    splits = []
    for validation_aoi in samples["aoi"].unique():
        validation_indices = np.flatnonzero(aoi_names == validation_aoi)
        training_indices = np.flatnonzero(aoi_names != validation_aoi)
        splits.append((training_indices, validation_indices))

    return splits


def make_inner_splits(samples: pd.DataFrame, config: Config):
    """Helper function that selects a split strategy based on configuration."""

    if config.inner_scheme == "aoi":
        if samples["aoi"].nunique() < 3:
            logger.warning("Fewer than 3 training AOIs; falling back to buffered block splits.")
        else:
            return leave_one_aoi_splits(samples)
    
    return buffered_block_splits(
        samples, 
        config.n_inner_splits, 
        config.buffer_m,
        config.seed
    )