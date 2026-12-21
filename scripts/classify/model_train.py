import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    jaccard_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

from ml_config import AOI, Config


def get_model_and_parameter_grid(model_name: str, seed: int, n_rf_trees: int = 300):
    """Helper function that selects a classifier by name and instantiates."""
    
    if model_name == 'random_forest':
        return (
            RandomForestClassifier(
                n_estimators=n_rf_trees, 
                n_jobs=1,
                random_state=seed, 
                class_weight="balanced_subsample"
            ),
            {
                'max_depth': [6, 10, 16, None],
                'min_samples_leaf': [5, 20, 50, 100],
                'max_features': ['sqrt', 0.3, 0.5]
            }
        )

    if model_name == 'hist_gradient_boosting':
        return (
            HistGradientBoostingClassifier(random_state=seed, early_stopping=True),
            {
                'learning_rate': [0.03, 0.06, 00.1],
                'max_leaf_nodes': [0, 16, 31],
                'min_samples_leaf': [50, 200, 500],
                'l2_regularization': [0.0, 1.0, 10.0]
            }
        )

    raise ValueError(f'Unknown/unsupported model {model_name}')


def tune_model(training_samples: pd.DataFrame, feature_cols: list[str], splits, config: Config):
    """Hyperparameter search where every validation fold is spatially separated from training."""

    estimator, parameter_grid = get_model_and_parameter_grid(
        config.model_name,
        config.seed,
        config.n_rf_trees
    )

    search = RandomizedSearchCV(
        estimator,
        parameter_grid,
        n_iter=config.n_search_iterations,
        scoring=config.scoring,
        cv=splits,
        refit=True,
        random_state=config.seed,
        n_jobs=-1
    )

    search.fit(training_samples[feature_cols].to_numpy(), training_samples['label'].to_numpy())

    return search.best_estimator_, search.best_params_, float(search.best_score_)


def out_of_fold_probabilities(
        estimator, 
        feature_matrix: np.ndarray, 
        labels: np.ndarray, 
        splits
) -> tuple[np.ndarray, np.ndarray]:
    """Out-of-fold mangrove probabilities (only rows that appear in some validation fold)."""
    
    probabilities = np.full(len(labels), np.nan)
    for training_indices, validation_indices in splits:
        fitted_model = clone(estimator).fit(
            feature_matrix[training_indices], 
            labels[training_indices]
        )

        probabilities[validation_indices] = fitted_model.predict_proba(
            feature_matrix[validation_indices]
        )[:, 1]

    has_prediction = np.isfinite(probabilities)

    return probabilities[has_prediction], labels[has_prediction]


def pick_threshold(probabilities: np.ndarray, labels: np.ndarray) -> float:
    """Decision threshold maximizing MCC on spatially-separated out-of-fold prediction."""

    candidate_thresholds = np.linspace(0.05, 0.95, 91)
    mcc_scores = [matthews_corrcoef(labels, probabilities >= threshold)
                  for threshold in candidate_thresholds]

    return float(candidate_thresholds[int(np.argmax(mcc_scores))])


def compute_metrics(labels: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict:
    """Computes accuracy metrics for model predictions."""

    predicted_labels = (probabilities >= threshold).astype(int)

    metrics = {
        'n_samples': int(len(labels)),
        'prevalence': float(labels.mean()),
        'threshold': threshold,
        'precision': precision_score(labels, predicted_labels, zero_division=0),
        'recall': recall_score(labels, predicted_labels, zero_division=0),
        'f1_score': f1_score(labels, predicted_labels, zero_division=0),
        'iou': jaccard_score(labels, predicted_labels, zero_division=0),
        'balanced_accuracy': balanced_accuracy_score(labels, predicted_labels),
        'mcc': matthews_corrcoef(labels, predicted_labels)
    }

    if len(np.unique(labels)) == 2:
        metrics['roc_auc'] = roc_auc_score(labels, probabilities)
        metrics['pr_auc'] = average_precision_score(labels, probabilities)

    return metrics


def block_bootstrap_confidence_intervals(
    test_samples: pd.DataFrame,
    probabilities: np.ndarray,
    threshold: float,
    n_bootstrap_reps: int,
    seed: int,
    metric_names=('f1_score', 'iou', 'mcc')
) -> dict:
    """Resample whole spatial blocks (not pixels) -> 95% intervals that respect spatial autocorrelation."""

    random_generator = np.random.default_rng(seed)
    
    labels = test_samples['label'].to_numpy()
    
    block_ids = test_samples['block'].to_numpy()
    indices_by_block = {block: np.flatnonzero(block_ids == block) for block in np.unique(block_ids)}
    block_names = list(indices_by_block)
    
    bootstrap_draws = {name: [] for name in metric_names}
    for _ in range(n_bootstrap_reps):
        picked_positions = random_generator.choice(
            len(block_names),
            size=len(block_names),
            replace=True
        )

        resampled_indices = np.concatenate(
            [indices_by_block[block_names[position]] for position in picked_positions]
        )

        if len(np.unique(labels[resampled_indices])) < 2:
            continue

        replicate_metrics = compute_metrics(
            labels[resampled_indices],
            probabilities[resampled_indices],
            threshold
        )

        for name in metric_names:
            bootstrap_draws[name].append(replicate_metrics[name])

    return {f'{name}_ci_95': [float(np.percentile(draws, 2.5)), 
                              float(np.percentile(draws, 97.5))]
                for name, draws in bootstrap_draws.items() if draws}