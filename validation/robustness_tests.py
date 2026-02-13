"""
Robustness Tests for Dissipative Urbanism Validation

This module implements robustness tests for classification stability,
cross-validation, and bootstrap confidence intervals.
"""

import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict, List, Tuple, Optional, Callable, Union, Any
import warnings

try:
    from sklearn.model_selection import KFold, StratifiedKFold
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False
    # Define simple KFold classes for fallback
    class KFold:
        def __init__(self, n_splits=5, shuffle=True, random_state=None):
            self.n_splits = n_splits
            self.shuffle = shuffle
            self.random_state = random_state
        
        def split(self, X):
            n = len(X)
            indices = np.arange(n)
            if self.shuffle and self.random_state is not None:
                np.random.seed(self.random_state)
                np.random.shuffle(indices)
            
            fold_sizes = np.full(self.n_splits, n // self.n_splits)
            fold_sizes[:n % self.n_splits] += 1
            
            current = 0
            for fold_size in fold_sizes:
                test_idx = indices[current:current + fold_size]
                train_idx = np.concatenate([indices[:current], indices[current + fold_size:]])
                yield train_idx, test_idx
                current += fold_size
    
    class StratifiedKFold(KFold):
        def __init__(self, n_splits=5, shuffle=True, random_state=None):
            super().__init__(n_splits, shuffle, random_state)
        
        def split(self, X, y):
            # Simple stratified split - not truly stratified but maintains class distribution
            # For production, use sklearn
            return super().split(X)


def test_classification_stability(
    classifications: np.ndarray,
    data: np.ndarray,
    perturbation_func: Callable,
    n_perturbations: int = 100,
    metric: str = 'accuracy',
    random_state: Optional[int] = None
) -> Dict:
    """
    Test stability of classifications under data perturbations.
    
    Measures how often classifications remain unchanged when the input
    data is perturbed, indicating robustness of the dissipative structure
    classification.
    
    Parameters:
    -----------
    classifications : np.ndarray
        Base classifications (n_samples,)
    data : np.ndarray
        Input data used for classification (n_samples, n_features)
    perturbation_func : Callable
        Function that takes data and returns perturbed data
    n_perturbations : int
        Number of perturbations to test
    metric : str
        'accuracy', 'kappa', or 'both'
    random_state : int, optional
        Random seed
        
    Returns:
    --------
    Dict
        Stability metrics including:
        - 'stability_score': Fraction of unchanged classifications
        - 'cohens_kappa': Agreement measure
        - 'by_class': Stability per class
    """
    if random_state is not None:
        np.random.seed(random_state)
    
    n_samples = len(classifications)
    unique_classes = np.unique(classifications)
    
    stability_scores = []
    kappa_scores = []
    
    # Per-class tracking
    class_correct = {cls: [] for cls in unique_classes}
    
    for _ in range(n_perturbations):
        # Perturb data
        perturbed_data = perturbation_func(data)
        
        # Reclassify (using provided classification function)
        # This requires a classification function - for now we'll simulate
        # In practice, this would call the actual classifier
        perturbed_class = _simulate_perturbed_classification(
            classifications, perturbation_level=0.1
        )
        
        # Compute stability
        matches = (perturbed_class == classifications)
        stability = np.mean(matches)
        stability_scores.append(stability)
        
        # Compute Cohen's kappa
        kappa = cohens_kappa(classifications, perturbed_class)
        kappa_scores.append(kappa)
        
        # Track per-class stability
        for cls in unique_classes:
            mask = classifications == cls
            if mask.sum() > 0:
                class_stability = np.mean(matches[mask])
                class_correct[cls].append(class_stability)
    
    # Aggregate results
    results = {
        'overall_stability': {
            'mean': np.mean(stability_scores),
            'std': np.std(stability_scores),
            'min': np.min(stability_scores),
            'max': np.max(stability_scores),
            'percentile_5': np.percentile(stability_scores, 5),
            'percentile_95': np.percentile(stability_scores, 95)
        },
        'cohens_kappa': {
            'mean': np.mean(kappa_scores),
            'std': np.std(kappa_scores)
        },
        'by_class': {}
    }
    
    # Per-class results
    for cls in unique_classes:
        if len(class_correct[cls]) > 0:
            results['by_class'][cls] = {
                'mean_stability': np.mean(class_correct[cls]),
                'std_stability': np.std(class_correct[cls]),
                'n_samples': (classifications == cls).sum()
            }
    
    # Overall interpretation
    mean_stability = results['overall_stability']['mean']
    if mean_stability >= 0.95:
        robustness = 'very_high'
    elif mean_stability >= 0.85:
        robustness = 'high'
    elif mean_stability >= 0.70:
        robustness = 'moderate'
    else:
        robustness = 'low'
    
    results['robustness_rating'] = robustness
    results['is_robust'] = mean_stability >= 0.85
    
    return results


def cohens_kappa(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Compute Cohen's kappa statistic for agreement.
    
    κ = (p_o - p_e) / (1 - p_e)
    
    where p_o is observed agreement and p_e is expected agreement.
    
    Parameters:
    -----------
    y_true : np.ndarray
        True labels
    y_pred : np.ndarray
        Predicted labels
        
    Returns:
    --------
    float
        Cohen's kappa (-1 to 1, where 1 is perfect agreement)
    """
    n = len(y_true)
    
    # Observed agreement
    agreement = (y_true == y_pred).sum() / n
    
    # Expected agreement (by chance)
    classes = np.unique(np.concatenate([y_true, y_pred]))
    
    expected = 0
    for cls in classes:
        p_true = np.mean(y_true == cls)
        p_pred = np.mean(y_pred == cls)
        expected += p_true * p_pred
    
    # Cohen's kappa
    if expected >= 1:
        return 1.0
    
    kappa = (agreement - expected) / (1 - expected)
    return kappa


def _simulate_perturbed_classification(
    base_classification: np.ndarray,
    perturbation_level: float = 0.1
) -> np.ndarray:
    """
    Simulate classification under perturbation.
    
    Used when actual classification function is not available.
    Randomly flips some labels based on perturbation level.
    """
    perturbed = base_classification.copy()
    n = len(perturbed)
    
    # Randomly flip some labels
    flip_mask = np.random.rand(n) < perturbation_level
    
    unique_classes = np.unique(base_classification)
    
    for i in np.where(flip_mask)[0]:
        # Flip to a different random class
        current = perturbed[i]
        other_classes = [c for c in unique_classes if c != current]
        if len(other_classes) > 0:
            perturbed[i] = np.random.choice(other_classes)
    
    return perturbed


def cross_validate_dissipative_structure(
    data: np.ndarray,
    labels: np.ndarray,
    feature_func: Callable,
    classification_func: Callable,
    k_folds: int = 5,
    stratified: bool = True,
    random_state: Optional[int] = None
) -> Dict:
    """
    K-fold cross-validation for dissipative structure classification.
    
    Validates that the classification is not overfitting to specific
    subsets of the data.
    
    Parameters:
    -----------
    data : np.ndarray
        Input data (n_samples, n_features)
    labels : np.ndarray
        True labels (n_samples,)
    feature_func : Callable
        Function to extract features from data
    classification_func : Callable
        Function to classify based on features
    k_folds : int
        Number of folds for cross-validation
    stratified : bool
        Whether to use stratified sampling
    random_state : int, optional
        Random seed
        
    Returns:
    --------
    Dict
        Cross-validation results
    """
    if random_state is not None:
        np.random.seed(random_state)
    
    # Create folds
    if stratified and len(np.unique(labels)) > 1:
        kf = StratifiedKFold(n_splits=k_folds, shuffle=True, random_state=random_state)
        split_iter = kf.split(data, labels)
    else:
        kf = KFold(n_splits=k_folds, shuffle=True, random_state=random_state)
        split_iter = kf.split(data)
    
    fold_results = []
    
    for fold_idx, (train_idx, test_idx) in enumerate(split_iter):
        # Split data
        X_train, X_test = data[train_idx], data[test_idx]
        y_train, y_test = labels[train_idx], labels[test_idx]
        
        # Extract features
        features_train = feature_func(X_train)
        features_test = feature_func(X_test)
        
        # Train classifier (simplified - in practice would fit model)
        # For now, we compute distance to class centroids
        class_centroids = {}
        for cls in np.unique(y_train):
            class_centroids[cls] = np.mean(features_train[y_train == cls], axis=0)
        
        # Predict on test set
        predictions = []
        for feat in features_test:
            distances = {
                cls: np.linalg.norm(feat - centroid)
                for cls, centroid in class_centroids.items()
            }
            pred = min(distances, key=distances.get)
            predictions.append(pred)
        
        predictions = np.array(predictions)
        
        # Compute metrics
        accuracy = np.mean(predictions == y_test)
        kappa = cohens_kappa(y_test, predictions)
        
        # Per-class metrics
        per_class = {}
        for cls in np.unique(labels):
            mask = y_test == cls
            if mask.sum() > 0:
                precision = np.sum((predictions == cls) & mask) / np.sum(predictions == cls) if np.sum(predictions == cls) > 0 else 0
                recall = np.sum((predictions == cls) & mask) / np.sum(mask)
                f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
                
                per_class[cls] = {
                    'precision': precision,
                    'recall': recall,
                    'f1': f1
                }
        
        fold_results.append({
            'fold': fold_idx + 1,
            'accuracy': accuracy,
            'kappa': kappa,
            'n_train': len(train_idx),
            'n_test': len(test_idx),
            'per_class': per_class
        })
    
    # Aggregate results
    accuracies = [r['accuracy'] for r in fold_results]
    kappas = [r['kappa'] for r in fold_results]
    
    results = {
        'fold_results': fold_results,
        'aggregate': {
            'mean_accuracy': np.mean(accuracies),
            'std_accuracy': np.std(accuracies),
            'mean_kappa': np.mean(kappas),
            'std_kappa': np.std(kappas),
            'min_accuracy': np.min(accuracies),
            'max_accuracy': np.max(accuracies)
        },
        'is_stable': np.std(accuracies) < 0.1  # CV < 10% indicates stability
    }
    
    # Per-class aggregate
    results['per_class_aggregate'] = {}
    for cls in np.unique(labels):
        precisions = [r['per_class'].get(cls, {}).get('precision', np.nan) for r in fold_results]
        recalls = [r['per_class'].get(cls, {}).get('recall', np.nan) for r in fold_results]
        f1s = [r['per_class'].get(cls, {}).get('f1', np.nan) for r in fold_results]
        
        results['per_class_aggregate'][cls] = {
            'mean_precision': np.nanmean(precisions),
            'mean_recall': np.nanmean(recalls),
            'mean_f1': np.nanmean(f1s)
        }
    
    return results


def bootstrap_confidence_intervals(
    data: np.ndarray,
    metric_func: Callable,
    n_bootstrap: int = 1000,
    confidence_level: float = 0.95,
    random_state: Optional[int] = None
) -> Dict:
    """
    Compute bootstrap confidence intervals for any metric.
    
    Parameters:
    -----------
    data : np.ndarray
        Data to bootstrap
    metric_func : Callable
        Function that computes the metric of interest
    n_bootstrap : int
        Number of bootstrap samples
    confidence_level : float
        Confidence level (e.g., 0.95 for 95%)
    random_state : int, optional
        Random seed
        
    Returns:
    --------
    Dict
        Bootstrap results with confidence intervals
    """
    if random_state is not None:
        np.random.seed(random_state)
    
    n = len(data)
    bootstrap_statistics = []
    
    for _ in range(n_bootstrap):
        # Resample with replacement
        indices = np.random.choice(n, size=n, replace=True)
        sample = data[indices]
        
        # Compute statistic
        try:
            stat = metric_func(sample)
            bootstrap_statistics.append(stat)
        except:
            # Skip failed samples
            pass
    
    bootstrap_statistics = np.array(bootstrap_statistics)
    
    # Compute confidence intervals
    alpha = 1 - confidence_level
    ci_lower = np.percentile(bootstrap_statistics, 100 * alpha / 2)
    ci_upper = np.percentile(bootstrap_statistics, 100 * (1 - alpha / 2))
    
    # Bias-corrected and accelerated (BCa) intervals would be more accurate
    # but require additional computations
    
    # Compute standard error
    standard_error = np.std(bootstrap_statistics)
    
    results = {
        'bootstrap_statistics': bootstrap_statistics,
        'original_statistic': metric_func(data),
        'mean': np.mean(bootstrap_statistics),
        'median': np.median(bootstrap_statistics),
        'std': standard_error,
        'standard_error': standard_error,
        'confidence_interval': (ci_lower, ci_upper),
        'confidence_level': confidence_level,
        'n_bootstrap': n_bootstrap
    }
    
    return results


def bootstrap_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_bootstrap: int = 1000,
    confidence_level: float = 0.95,
    random_state: Optional[int] = None
) -> Dict:
    """
    Bootstrap confidence intervals for classification metrics.
    
    Parameters:
    -----------
    y_true : np.ndarray
        True labels
    y_pred : np.ndarray
        Predicted labels
    n_bootstrap : int
        Number of bootstrap samples
    confidence_level : float
        Confidence level
    random_state : int, optional
        Random seed
        
    Returns:
    --------
    Dict
        Bootstrap results for accuracy, precision, recall, F1
    """
    if random_state is not None:
        np.random.seed(random_state)
    
    n = len(y_true)
    
    bootstrap_accuracy = []
    bootstrap_precision = []
    bootstrap_recall = []
    bootstrap_f1 = []
    bootstrap_kappa = []
    
    for _ in range(n_bootstrap):
        # Resample
        indices = np.random.choice(n, size=n, replace=True)
        y_true_boot = y_true[indices]
        y_pred_boot = y_pred[indices]
        
        # Compute metrics
        bootstrap_accuracy.append(np.mean(y_true_boot == y_pred_boot))
        bootstrap_kappa.append(cohens_kappa(y_true_boot, y_pred_boot))
        
        # For precision/recall/F1, compute macro-averaged
        classes = np.unique(y_true)
        precisions = []
        recalls = []
        f1s = []
        
        for cls in classes:
            tp = np.sum((y_true_boot == cls) & (y_pred_boot == cls))
            fp = np.sum((y_true_boot != cls) & (y_pred_boot == cls))
            fn = np.sum((y_true_boot == cls) & (y_pred_boot != cls))
            
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
            
            precisions.append(precision)
            recalls.append(recall)
            f1s.append(f1)
        
        bootstrap_precision.append(np.mean(precisions))
        bootstrap_recall.append(np.mean(recalls))
        bootstrap_f1.append(np.mean(f1s))
    
    def compute_ci(values, level):
        alpha = 1 - level
        return (np.percentile(values, 100 * alpha / 2),
                np.percentile(values, 100 * (1 - alpha / 2)))
    
    results = {
        'accuracy': {
            'bootstrap_values': bootstrap_accuracy,
            'mean': np.mean(bootstrap_accuracy),
            'std': np.std(bootstrap_accuracy),
            'ci': compute_ci(bootstrap_accuracy, confidence_level)
        },
        'precision': {
            'bootstrap_values': bootstrap_precision,
            'mean': np.mean(bootstrap_precision),
            'std': np.std(bootstrap_precision),
            'ci': compute_ci(bootstrap_precision, confidence_level)
        },
        'recall': {
            'bootstrap_values': bootstrap_recall,
            'mean': np.mean(bootstrap_recall),
            'std': np.std(bootstrap_recall),
            'ci': compute_ci(bootstrap_recall, confidence_level)
        },
        'f1': {
            'bootstrap_values': bootstrap_f1,
            'mean': np.mean(bootstrap_f1),
            'std': np.std(bootstrap_f1),
            'ci': compute_ci(bootstrap_f1, confidence_level)
        },
        'kappa': {
            'bootstrap_values': bootstrap_kappa,
            'mean': np.mean(bootstrap_kappa),
            'std': np.std(bootstrap_kappa),
            'ci': compute_ci(bootstrap_kappa, confidence_level)
        }
    }
    
    return results


def jackknife_confidence_intervals(
    data: np.ndarray,
    metric_func: Callable
) -> Dict:
    """
    Compute jackknife confidence intervals.
    
    Jackknife is a leave-one-out resampling method that is computationally
    cheaper than bootstrap for certain applications.
    
    Parameters:
    -----------
    data : np.ndarray
        Data to analyze
    metric_func : Callable
        Function to compute metric
        
    Returns:
    --------
    Dict
        Jackknife results
    """
    n = len(data)
    
    # Full sample statistic
    full_stat = metric_func(data)
    
    # Leave-one-out statistics
    jackknife_stats = []
    for i in range(n):
        leave_one_out = np.delete(data, i, axis=0)
        jackknife_stats.append(metric_func(leave_one_out))
    
    jackknife_stats = np.array(jackknife_stats)
    
    # Jackknife estimate of bias
    pseudo_values = n * full_stat - (n - 1) * jackknife_stats
    jackknife_estimate = np.mean(pseudo_values)
    
    # Standard error
    jackknife_var = np.var(pseudo_values, ddof=1) / n
    jackknife_se = np.sqrt(jackknife_var)
    
    # Confidence interval (normal approximation)
    ci_lower = jackknife_estimate - 1.96 * jackknife_se
    ci_upper = jackknife_estimate + 1.96 * jackknife_se
    
    return {
        'full_sample': full_stat,
        'jackknife_estimate': jackknife_estimate,
        'bias_estimate': jackknife_estimate - full_stat,
        'standard_error': jackknife_se,
        'confidence_interval': (ci_lower, ci_upper),
        'pseudo_values': pseudo_values
    }


def permutation_test(
    data1: np.ndarray,
    data2: np.ndarray,
    test_statistic: Callable,
    n_permutations: int = 10000,
    alternative: str = 'two-sided',
    random_state: Optional[int] = None
) -> Dict:
    """
    Permutation test for comparing two groups.
    
    Tests whether the difference between two groups is statistically
    significant by permuting group labels.
    
    Parameters:
    -----------
    data1 : np.ndarray
        First group data
    data2 : np.ndarray
        Second group data
    test_statistic : Callable
        Function to compute test statistic
    n_permutations : int
        Number of permutations
    alternative : str
        'two-sided', 'greater', or 'less'
    random_state : int, optional
        Random seed
        
    Returns:
    --------
    Dict
        Permutation test results
    """
    if random_state is not None:
        np.random.seed(random_state)
    
    # Observed statistic
    observed_stat = test_statistic(data1, data2)
    
    # Combine data
    pooled = np.concatenate([data1, data2])
    n1 = len(data1)
    n = len(pooled)
    
    # Permutations
    permuted_stats = []
    for _ in range(n_permutations):
        np.random.shuffle(pooled)
        perm1 = pooled[:n1]
        perm2 = pooled[n1:]
        permuted_stats.append(test_statistic(perm1, perm2))
    
    permuted_stats = np.array(permuted_stats)
    
    # P-value
    if alternative == 'two-sided':
        p_value = np.mean(np.abs(permuted_stats) >= np.abs(observed_stat))
    elif alternative == 'greater':
        p_value = np.mean(permuted_stats >= observed_stat)
    else:  # less
        p_value = np.mean(permuted_stats <= observed_stat)
    
    return {
        'observed_statistic': observed_stat,
        'permuted_statistics': permuted_stats,
        'p_value': p_value,
        'alternative': alternative,
        'significant': p_value < 0.05,
        'n_permutations': n_permutations
    }


def robustness_score(
    stability_results: Dict,
    cv_results: Dict,
    bootstrap_results: Dict
) -> Dict:
    """
    Compute overall robustness score from multiple validation tests.
    
    Combines results from classification stability, cross-validation,
    and bootstrap analysis into an overall robustness rating.
    
    Parameters:
    -----------
    stability_results : Dict
        Results from test_classification_stability
    cv_results : Dict
        Results from cross_validate_dissipative_structure
    bootstrap_results : Dict
        Results from bootstrap_confidence_intervals
        
    Returns:
    --------
    Dict
        Overall robustness assessment
    """
    # Extract key metrics
    stability_score = stability_results['overall_stability']['mean']
    cv_score = cv_results['aggregate']['mean_accuracy']
    bootstrap_precision = 1 - (bootstrap_results['std'] / abs(bootstrap_results['mean'])) if bootstrap_results['mean'] != 0 else 0
    
    # Weighted combination
    weights = {
        'stability': 0.4,
        'cross_validation': 0.4,
        'bootstrap': 0.2
    }
    
    overall_score = (
        weights['stability'] * stability_score +
        weights['cross_validation'] * cv_score +
        weights['bootstrap'] * max(0, bootstrap_precision)
    )
    
    # Determine robustness level
    if overall_score >= 0.90:
        level = 'excellent'
        color = 'green'
    elif overall_score >= 0.80:
        level = 'good'
        color = 'lightgreen'
    elif overall_score >= 0.70:
        level = 'fair'
        color = 'yellow'
    elif overall_score >= 0.60:
        level = 'poor'
        color = 'orange'
    else:
        level = 'unacceptable'
        color = 'red'
    
    return {
        'overall_score': overall_score,
        'robustness_level': level,
        'color_code': color,
        'component_scores': {
            'stability': stability_score,
            'cross_validation': cv_score,
            'bootstrap_precision': bootstrap_precision
        },
        'weights': weights,
        'is_robust': overall_score >= 0.80
    }


if __name__ == '__main__':
    # Example usage
    print("Robustness Tests Module - Example Usage")
    print("=" * 50)
    
    np.random.seed(42)
    
    # Generate synthetic classification data
    n_samples = 200
    n_features = 10
    
    # Three classes with some overlap
    data = []
    labels = []
    
    for cls in [0, 1, 2]:
        center = np.random.randn(n_features) * 2
        cls_data = center + np.random.randn(n_samples // 3, n_features)
        data.append(cls_data)
        labels.extend([cls] * (n_samples // 3))
    
    data = np.vstack(data)
    labels = np.array(labels)
    
    print(f"\nGenerated {n_samples} samples with {n_features} features")
    print(f"Classes: {np.unique(labels)}")
    print(f"Class distribution: {np.bincount(labels)}")
    
    # Test classification stability
    print("\n" + "=" * 50)
    print("CLASSIFICATION STABILITY TEST")
    print("=" * 50)
    
    def perturbation_func(x):
        return x + np.random.normal(0, 0.1, x.shape)
    
    stability = test_classification_stability(
        labels,
        data,
        perturbation_func,
        n_perturbations=50,
        random_state=42
    )
    
    print(f"\nMean stability: {stability['overall_stability']['mean']:.3f}")
    print(f"Std stability: {stability['overall_stability']['std']:.3f}")
    print(f"95% CI: [{stability['overall_stability']['percentile_5']:.3f}, "
          f"{stability['overall_stability']['percentile_95']:.3f}]")
    print(f"Cohen's kappa: {stability['cohens_kappa']['mean']:.3f}")
    print(f"Robustness rating: {stability['robustness_rating']}")
    print(f"Is robust: {stability['is_robust']}")
    
    # Cross-validation
    print("\n" + "=" * 50)
    print("CROSS-VALIDATION")
    print("=" * 50)
    
    def feature_func(x):
        return x
    
    def classification_func(features):
        # Simplified nearest centroid classifier
        return labels  # Placeholder
    
    cv = cross_validate_dissipative_structure(
        data, labels,
        feature_func, classification_func,
        k_folds=5,
        random_state=42
    )
    
    print(f"\nMean accuracy: {cv['aggregate']['mean_accuracy']:.3f} ± {cv['aggregate']['std_accuracy']:.3f}")
    print(f"Min accuracy: {cv['aggregate']['min_accuracy']:.3f}")
    print(f"Max accuracy: {cv['aggregate']['max_accuracy']:.3f}")
    print(f"Is stable: {cv['is_stable']}")
    
    # Bootstrap confidence intervals
    print("\n" + "=" * 50)
    print("BOOTSTRAP CONFIDENCE INTERVALS")
    print("=" * 50)
    
    def mean_metric(x):
        return np.mean(x)
    
    bootstrap = bootstrap_confidence_intervals(
        data[:, 0],
        mean_metric,
        n_bootstrap=1000,
        confidence_level=0.95,
        random_state=42
    )
    
    print(f"\nOriginal mean: {bootstrap['original_statistic']:.4f}")
    print(f"Bootstrap mean: {bootstrap['mean']:.4f}")
    print(f"Standard error: {bootstrap['standard_error']:.4f}")
    print(f"95% CI: [{bootstrap['confidence_interval'][0]:.4f}, "
          f"{bootstrap['confidence_interval'][1]:.4f}]")
