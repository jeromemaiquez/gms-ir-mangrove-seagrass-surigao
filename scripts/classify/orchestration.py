import numpy as np
import pandas as pd

import joblib
import logging
logger = logging.getLogger("spatial_validation")

from ml_config import AOI, Config
import data_prep
import split_prep
import model_train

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

def fit_final_model(balanced_samples: pd.DataFrame, config: Config):
    """Refit on ALL AOIs (tuned by leave-one-AOI-out) for deployment on genuinely new scenes."""

    inner_splits = split_prep.make_inner_splits(balanced_samples, config)
    estimator, best_parameters, inner_validation_score = model_train.tune_model(
        balanced_samples, config.feature_cols, inner_splits, config
    )

    out_of_fold_probs, out_of_fold_labels = model_train.out_of_fold_probabilities(
        estimator, balanced_samples[config.feature_cols].to_numpy(),
        balanced_samples['label'].to_numpy(), inner_splits
    )

    threshold = model_train.pick_threshold(out_of_fold_probs, out_of_fold_labels)

    joblib.dump({
            'model': estimator,
            'threshold': threshold,
            'features': config.feature_cols,
            'parameters': best_parameters,
            'config': {name: str(value) for name, value in vars(config).items()},
        },
        config.out_dir / 'final_model.joblib'
    )

    logger.info("Final model saved (threshold %.2f, inner validation %s %.3f)",
                threshold, config.scoring, inner_validation_score)
    
    return estimator, threshold

