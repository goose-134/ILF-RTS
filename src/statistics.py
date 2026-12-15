import numpy as np
from scipy import stats


def balanced_accuracy(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    recalls = []
    for label in np.unique(y_true):
        mask = y_true == label
        recalls.append(np.mean(y_pred[mask] == label))
    return float(np.mean(recalls))


def parametric_confidence_interval(values, confidence=0.95):
    values = np.asarray(values, dtype=float)
    mean = values.mean()
    if len(values) <= 1:
        return mean, 0.0, (mean, mean)
    sd = values.std(ddof=1)
    quantile = stats.norm.ppf((1 + confidence) / 2)
    half_width = quantile * sd / np.sqrt(len(values))
    return float(mean), float(sd), (float(mean - half_width), float(mean + half_width))


def bootstrap_confidence_interval(values, resamples=1000, confidence=0.95, seed=42):
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    bootstrap_means = np.empty(resamples)
    for index in range(resamples):
        drawn = rng.choice(values, size=len(values), replace=True)
        bootstrap_means[index] = drawn.mean()
    lower = np.percentile(bootstrap_means, (1 - confidence) / 2 * 100)
    upper = np.percentile(bootstrap_means, (1 + confidence) / 2 * 100)
    return float(values.mean()), float(lower), float(upper)


def paired_t_test(reference, candidate):
    result = stats.ttest_rel(reference, candidate)
    return float(result.statistic), float(result.pvalue)


def wilcoxon_signed_rank(reference, candidate):
    reference = np.asarray(reference, dtype=float)
    candidate = np.asarray(candidate, dtype=float)
    if np.all(reference == candidate):
        return 0.0, 1.0
    result = stats.wilcoxon(reference, candidate)
    return float(result.statistic), float(result.pvalue)


def holm_bonferroni(p_values, alpha=0.05):
    p_values = np.asarray(p_values, dtype=float)
    count = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.empty(count)
    running = 0.0
    for rank, index in enumerate(order):
        candidate = (count - rank) * p_values[index]
        running = max(running, candidate)
        adjusted[index] = min(running, 1.0)
    return adjusted, adjusted < alpha


def benjamini_hochberg(p_values, alpha=0.05):
    p_values = np.asarray(p_values, dtype=float)
    count = len(p_values)
    order = np.argsort(p_values)
    ranked = p_values[order]
    adjusted = np.empty(count)
    previous = 1.0
    for rank in range(count - 1, -1, -1):
        value = ranked[rank] * count / (rank + 1)
        previous = min(previous, value)
        adjusted[order[rank]] = min(previous, 1.0)
    return adjusted, adjusted < alpha


def win_counts(reference, candidate):
    reference = np.asarray(reference, dtype=float)
    candidate = np.asarray(candidate, dtype=float)
    return int(np.sum(candidate > reference))


def compare_models(iteration_reference, iteration_candidate, alpha=0.05, bootstrap=False):
    if bootstrap:
        mean, lower, upper = bootstrap_confidence_interval(
            iteration_candidate, resamples=1000, confidence=1 - alpha
        )
        sd = float(np.asarray(iteration_candidate, dtype=float).std(ddof=1))
    else:
        mean, sd, (lower, upper) = parametric_confidence_interval(
            iteration_candidate, confidence=1 - alpha
        )
    t_statistic, t_p_value = paired_t_test(iteration_reference, iteration_candidate)
    w_statistic, w_p_value = wilcoxon_signed_rank(iteration_reference, iteration_candidate)
    wins = win_counts(iteration_reference, iteration_candidate)
    return {
        "mean": mean,
        "sd": sd,
        "ci_lower": lower,
        "ci_upper": upper,
        "t_statistic": t_statistic,
        "t_p_value": t_p_value,
        "wilcoxon_statistic": w_statistic,
        "wilcoxon_p_value": w_p_value,
        "win_count": wins,
    }
