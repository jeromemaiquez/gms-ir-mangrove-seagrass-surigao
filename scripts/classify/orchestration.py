import numpy as np
import pandas as pd

import logging
logger = logging.getLogger("spatial_validation")

from ml_config import AOI, Config
import data_prep
import split_prep

NON_FEATURE_COLS = {"aoi", "x", "y", "label", "block", "aoi_separated_x", "aoi_separated_y"}

def prepare_data(aois: list[AOI], config: Config):
    """Load every AOI once; return features (dict), balanced + natural pixel tables."""
    
    random_generator = np.random.default_rng(config.seed)
    features_by_aoi, balanced_dfs, natural_dfs = {}, [], []

    for aoi in aois:
        logger.info('Loading %s', aoi.name)

        image = data_prep.load_image(aoi)
        features = data_prep.build_features(image, config.mangrove_indices, config.use_texture, config.scene_standardize)
        labels = data_prep.rasterize_labels(aoi, image)

        balanced, natural = split_prep.sample_aoi(aoi, features, labels, config, random_generator)
        
        balanced_dfs.append(balanced)
        natural_dfs.append(natural)
        features_by_aoi[aoi.name] = features

        logger.info(
            ' %s: %d balanced / %d natural samples (mangrove share %.2f)',
            aoi.name, len(balanced), len(natural), natural['label'].mean()
        )

    balanced_samples = split_prep.assign_blocks(
        pd.concat(balanced_dfs, ignore_index=True),
        config.block_size_m
    )

    natural_samples = split_prep.assign_blocks(
        pd.concat(natural_dfs, ignore_index=True),
        config.block_size_m
    )

    config.feature_cols = [col for col in balanced_samples.columns if col not in NON_FEATURE_COLs]

    return features_by_aoi, balanced_samples, natural_samples


def run_leave_one_aoi_out():
    ...


def summarize_results(fold_results: pd.DataFrame) -> pd.DataFrame:
    """Summarizes all results into one DataFrame."""
    
    metric_names = [
        "precision", 
        "recall",
        "f1_score",
        "iou",
        "balanced_accuracy",
        "mcc",
        "roc_auc",
        "pr_auc"
    ]

    summary = fold_results[metric_names].agg(["mean", "std", "min", "max"]).T
    summary["worst_aoi"] = [fold_results.loc[fold_results[name].idxmin(), "test_aoi"] for name in metric_names]

    return summary

def fit_final_model():
    ... 