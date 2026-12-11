import numpy as np
import pandas as pd

import joblib
import logging
logger = logging.getLogger("spatial_validation")

from scripts.classify.ml_config import AOI, Config
from scripts.classify import data_prep, split_prep, model_train, inference, auto_sample

NON_FEATURE_COLS = {"aoi", "x", "y", "label", "block", "aoi_separated_x", "aoi_separated_y"}

def prepare_data(aois: list[AOI], config: Config):
    """Load every AOI once; return features (dict), balanced + natural pixel tables."""
    
    if config.auto_generate_labels:
        auto_sample.validate_label_generation_config(config)
    
    random_generator = np.random.default_rng(config.seed)
    features_by_aoi, balanced_dfs, natural_dfs = {}, [], []

    for aoi in aois:
        logger.info('Loading %s', aoi.name)

        image = data_prep.load_image(aoi)
        features = data_prep.build_features(image, config.mangrove_indices, config.use_texture, config.scene_standardize)

        if config.auto_generate_labels:
            label_raster = auto_sample.build_label_raster_from_datasets(aoi, image, config)
            points = auto_sample.generate_points(label_raster, config, random_generator)
            auto_sample.save_points_for_inspection(
                points, image.rio.crs, config.out_dir / f'auto_samples_{aoi.name}.gpkg'
            )
            balanced, natural = auto_sample.sample_aoi_from_points(aoi, features, points, config, random_generator)
        
        else:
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

    config.feature_cols = [col for col in balanced_samples.columns if col not in NON_FEATURE_COLS]
    config.feature_cols = [col for col in config.feature_cols if 'aoi' not in col]  # Remove new columns from block assignment
    # print(config.feature_cols)

    return features_by_aoi, balanced_samples, natural_samples


def run_leave_one_aoi_out(features_by_aoi, balanced_samples: pd.DataFrame, natural_samples: pd.DataFrame, config: Config):
    """Outer loop: every AOI is an unseen test image once."""
    
    feature_cols = config.feature_cols
    
    fold_results = []
    for test_aoi in features_by_aoi:
        logger.info("=== OUTER FOLD: test AOI = %s ===", test_aoi)
        training_samples = balanced_samples[balanced_samples['aoi'] != test_aoi].reset_index(drop=True)
        test_samples = natural_samples[natural_samples['aoi'] == test_aoi].reset_index(drop=True)

        inner_splits = split_prep.make_inner_splits(training_samples,config)    # spatially separated
        estimator, best_parameters, inner_validation_score = model_train.tune_model(
            training_samples, feature_cols, inner_splits, config)

        out_of_fold_probs, out_of_fold_labels = model_train.out_of_fold_probabilities(
            estimator, training_samples[feature_cols].to_numpy(), training_samples['label'].to_numpy(), inner_splits
        )

        threshold = model_train.pick_threshold(out_of_fold_probs, out_of_fold_labels)   # NOT using test AOI

        test_probabilities = estimator.predict_proba(test_samples[feature_cols].to_numpy())[:, 1]
        test_labels = test_samples['label'].to_numpy()

        fold_metrics = model_train.compute_metrics(test_labels, test_probabilities, threshold)
        fold_metrics.update(model_train.block_bootstrap_confidence_intervals(
            test_samples, test_probabilities, threshold, config.n_bootstrap_reps, config.seed
        ))
        fold_metrics.update(
            test_aoi=test_aoi,
            inner_validation_score=inner_validation_score,
            best_parameters=best_parameters,
            f1_score_at_threshold_0p5=model_train.f1_score(test_labels, test_probabilities >= 0.5, zero_division=0)
        )

        fold_results.append(fold_metrics)
        logger.info(" test f1_score=%.3f iou==%.3f mcc=%.3f (inner validation %s=%.3f)",
                    fold_metrics['f1_score'], fold_metrics['iou'], fold_metrics['mcc'], config.scoring, inner_validation_score)

        if config.write_test_maps:
            probability_raster = inference.predict_probability_raster(estimator, features_by_aoi[test_aoi], feature_cols)
            inference.write_maps(probability_raster, threshold, config.out_dir / f"held_out{test_aoi}")

    return pd.DataFrame(fold_results)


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

