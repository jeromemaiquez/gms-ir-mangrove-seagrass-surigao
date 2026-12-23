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

from .ml_config import AOI, Config
from .auto_sample import mangrove_code_of, class_names_of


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


def aligned_probabilities(estimator, feature_matrix: np.ndarray, n_classes: int) -> np.ndarray:
    """(n_samples, n_classes) probabilities whose columns are the class codes, also when this
    estimator never saw some class (e.g. a class missing from the training AOIs)."""
    
    probabilities = np.zeros((len(feature_matrix), n_classes))
    probabilities[:, estimator.classes_.astype(int)] = estimator.predict_proba(feature_matrix)
    return probabilities


def resolve_scoring(config: Config):
    """`mangrove_average_precision` = average precision of mangrove vs. the rest, read from the
    mangrove column of the class-probability matrix, so it works for any number of classes.
    Any other value is handed to scikit-learn unchanged (e.g., f1_macro)."""

    if config.scoring != 'mangrove_average_precision':
        return config.scoring

    mangrove_code, n_classes = mangrove_code_of(config), len(class_names_of(config))

    def mangrove_average_precision(estimator, feature_matrix, labels):
        is_mangrove = labels == mangrove_code
        if not is_mangrove.any():
            return 0.0
        return average_precision_score(
            is_mangrove, aligned_probabilities(estimator, feature_matrix, n_classes)[:, mangrove_code]
        )

    return mangrove_average_precision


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
        scoring=resolve_scoring(config),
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
        splits,
        n_classes: int
) -> tuple[np.ndarray, np.ndarray]:
    """Out-of-fold class probabilities (n_rows, n_classes) for rows that appear in some validation fold."""
    
    probabilities = np.full((len(labels), n_classes), np.nan)
    for training_indices, validation_indices in splits:
        fitted_model = clone(estimator).fit(
            feature_matrix[training_indices], 
            labels[training_indices]
        )

        probabilities[validation_indices] = aligned_probabilities(
            fitted_model, feature_matrix[validation_indices], n_classes
        )

    has_prediction = np.isfinite(probabilities).all(axis=1)

    return probabilities[has_prediction], labels[has_prediction]


def pick_threshold(probabilities: np.ndarray, labels: np.ndarray) -> float:
    """Decision threshold maximizing MCC on spatially-separated out-of-fold prediction."""

    candidate_thresholds = np.linspace(0.05, 0.95, 91)
    mcc_scores = [matthews_corrcoef(labels, probabilities >= threshold)
                  for threshold in candidate_thresholds]

    return float(candidate_thresholds[int(np.argmax(mcc_scores))])


def predict_classes(probabilities: np.ndarray, threshold: float, mangrove_code: int) -> np.ndarray:
    """Mangrove where its probability reaches the threshold, otherwise the most likely other class."""

    other_probabilities = probabilities.copy()
    other_probabilities[:, mangrove_code] = -1.0
    
    predicted = other_probabilities.argmax(axis=1)
    predicted[probabilities[:, mangrove_code] >= threshold] = mangrove_code

    return predicted


def ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """Element-wise division that gives NaN without a warning where the denominator is zero."""
    return np.divide(numerator, denominator, out=np.full(numerator.shape, np.nan), 
        where=denominator > 0)


def compute_metrics(
        labels: np.ndarray, 
        probabilities: np.ndarray, 
        threshold: float,
        mangrove_code: int,
        class_names: list[str]
) -> dict:
    """Mangrove-vs-rest metrics (threshold applied to the mangrove probability). With more than
    two classes also accuracy, macro f1 and per-class precision / recall / f1 / iou of the full
    class prediction (NaN for classes without test samples)."""
    
    is_mangrove = labels == mangrove_code
    mangrove_probability = probabilities[:, mangrove_code]
    predicted_is_mangrove = mangrove_probability >= threshold
    metrics = {
        "n_samples": int(len(labels)),
        "prevalence": float(is_mangrove.mean()),
        "threshold": threshold,
        "precision": precision_score(is_mangrove, predicted_is_mangrove, zero_division=0),
        "recall": recall_score(is_mangrove, predicted_is_mangrove, zero_division=0),
        "f1_score": f1_score(is_mangrove, predicted_is_mangrove, zero_division=0),
        "iou": jaccard_score(is_mangrove, predicted_is_mangrove, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(is_mangrove, predicted_is_mangrove),
        "mcc": matthews_corrcoef(is_mangrove, predicted_is_mangrove),
    }

    if is_mangrove.any() and not is_mangrove.all():
        metrics["roc_auc"] = roc_auc_score(is_mangrove, mangrove_probability)
        metrics["pr_auc"] = average_precision_score(is_mangrove, mangrove_probability)
    
    if len(class_names) > 2:
        predicted = predict_classes(probabilities, threshold, mangrove_code)
        confusion = confusion_matrix(labels, predicted, labels=np.arange(len(class_names)))
        
        true_positive = np.diag(confusion).astype(float)
        false_negative = confusion.sum(axis=1) - true_positive
        false_positive = confusion.sum(axis=0) - true_positive
        
        per_class = {
            "precision": ratio(true_positive, true_positive + false_positive),
            "recall": ratio(true_positive, true_positive + false_negative),
            "f1_score": ratio(2 * true_positive, 2 * true_positive + false_positive + false_negative),
            "iou": ratio(true_positive, true_positive + false_positive + false_negative),
        }
        
        has_support = confusion.sum(axis=1) > 0
        metrics["accuracy"] = accuracy_score(labels, predicted)
        metrics["macro_f1"] = float(np.mean(per_class["f1_score"][has_support]))
        
        for code, name in enumerate(class_names):
            for metric_name, values in per_class.items():
                metrics[f"{metric_name}_{name}"] = float(values[code]) if has_support[code] else np.nan
    
    return metrics


def block_bootstrap_confidence_intervals(
    test_samples: pd.DataFrame,
    probabilities: np.ndarray,
    threshold: float,
    config: Config
) -> dict:
    """Resample whole spatial blocks (not pixels) -> 95% intervals that respect spatial
    autocorrelation. Intervals for the mangrove-vs-rest metrics (and macro f1 if multi-class)."""
    class_names, mangrove_code = class_names_of(config), mangrove_code_of(config)
    metric_names = ("f1_score", "iou", "mcc") + (("macro_f1",) if len(class_names) > 2 else ())
    random_generator = np.random.default_rng(config.seed)
    labels = test_samples["label"].to_numpy()
    block_ids = test_samples["block"].to_numpy()
    indices_by_block = {block: np.flatnonzero(block_ids == block) for block in np.unique(block_ids)}
    block_names = list(indices_by_block)
    bootstrap_draws = {name: [] for name in metric_names}
    for _ in range(config.n_bootstrap_reps):
        picked_positions = random_generator.choice(len(block_names), size=len(block_names),
                                                   replace=True)
        resampled_indices = np.concatenate(
            [indices_by_block[block_names[position]] for position in picked_positions])
        is_mangrove = labels[resampled_indices] == mangrove_code
        if not is_mangrove.any() or is_mangrove.all():
            continue
        replicate_metrics = compute_metrics(labels[resampled_indices],
                                            probabilities[resampled_indices], threshold,
                                            mangrove_code, class_names)
        for name in metric_names:
            bootstrap_draws[name].append(replicate_metrics[name])
    return {f"{name}_confidence_interval_95": [float(np.percentile(draws, 2.5)),
                                               float(np.percentile(draws, 97.5))]
            for name, draws in bootstrap_draws.items() if draws}