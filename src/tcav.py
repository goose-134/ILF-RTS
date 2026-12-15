import numpy as np
import torch
from scipy import stats
from sklearn.svm import LinearSVC
from sklearn.model_selection import StratifiedKFold, cross_val_score

from .statistics import benjamini_hochberg

N_MIN = 100
T_START = 0.05
T_STEP = 0.01
N_RANDOM_SUBSETS = 100
RANDOM_SUBSET_SIZE = 100


def measure_mask(values, threshold, direction):
    if direction == "high":
        return values >= np.percentile(values, 100 * (1 - threshold))
    return values <= np.percentile(values, 100 * threshold)


def greedy_concept_mask(measure_matrix, direction, n_min=N_MIN,
                        t_start=T_START, step=T_STEP):
    student_count = measure_matrix.shape[0]
    threshold = t_start
    final_threshold = None
    selected = np.zeros(student_count, dtype=bool)
    while threshold <= 1.0 + 1e-12:
        combined = np.ones(student_count, dtype=bool)
        for column in range(measure_matrix.shape[1]):
            combined &= measure_mask(measure_matrix[:, column], threshold, direction)
        if combined.sum() >= n_min:
            selected = combined
            final_threshold = threshold
            break
        threshold = round(threshold + step, 4)
    if final_threshold is None:
        combined = np.ones(student_count, dtype=bool)
        for column in range(measure_matrix.shape[1]):
            combined &= measure_mask(measure_matrix[:, column], 1.0, direction)
        selected = combined
        final_threshold = 1.0
    return selected, final_threshold


def sample_random_concepts(student_count, n_subsets=N_RANDOM_SUBSETS,
                           subset_size=RANDOM_SUBSET_SIZE, seed=42):
    rng = np.random.default_rng(seed)
    subsets = np.empty((n_subsets, subset_size), dtype=np.int64)
    for index in range(n_subsets):
        subsets[index] = rng.choice(student_count, size=subset_size, replace=False)
    return subsets


def train_cav(concept_features, nonconcept_features):
    features = np.concatenate([concept_features, nonconcept_features], axis=0)
    labels = np.concatenate([
        np.ones(len(concept_features)),
        np.zeros(len(nonconcept_features))
    ])
    classifier = LinearSVC(dual="auto")
    classifier.fit(features, labels)
    weights = np.ravel(classifier.coef_).astype(np.float64)
    norm = np.linalg.norm(weights)
    if norm == 0:
        norm = 1.0
    return weights / norm, classifier


def cav_probe_accuracy(concept_features, nonconcept_features, folds=5):
    features = np.concatenate([concept_features, nonconcept_features], axis=0)
    labels = np.concatenate([
        np.ones(len(concept_features)),
        np.zeros(len(nonconcept_features))
    ])
    validator = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    scores = cross_val_score(LinearSVC(dual="auto"), features, labels,
                             cv=validator, scoring="accuracy")
    return float(scores.mean())


def build_nonconcept_set(student_count, concept_mask, rng, subset_size=N_MIN):
    available = np.flatnonzero(~concept_mask)
    if len(available) < subset_size:
        subset_size = len(available)
    return rng.choice(available, size=subset_size, replace=False)


def directional_derivatives(model, layer, cav_vector, inputs):
    captured = {}

    def hook(module, module_input, output):
        captured["activation"] = output

    handle = layer.register_forward_hook(hook)
    model.zero_grad()
    output = model(*inputs)
    handle.remove()
    activation = captured["activation"]
    if isinstance(output, tuple):
        target = output[0]
    else:
        target = output
    gradients = torch.autograd.grad(
        outputs=target,
        inputs=activation,
        grad_outputs=torch.ones_like(target),
        retain_graph=True,
        create_graph=False,
    )[0]
    cav = torch.as_tensor(cav_vector, dtype=activation.dtype, device=activation.device)
    return (gradients * cav).sum(dim=-1), target


def layer_activation_features(model, layer, inputs):
    captured = {}

    def hook(module, module_input, output):
        captured["activation"] = output.detach()

    handle = layer.register_forward_hook(hook)
    model.eval()
    with torch.no_grad():
        model(*inputs)
    handle.remove()
    activation = captured["activation"]
    if activation.dim() > 2:
        activation = activation.reshape(activation.shape[0], -1)
    return activation.cpu().numpy()


def global_concept_score(derivatives, class_mask):
    if class_mask.sum() == 0:
        return 0.0
    return float(np.mean(derivatives[class_mask] > 0))


def local_concept_score(derivatives):
    values = 1.0 / (1.0 + np.exp(-derivatives))
    return values


def subset_concept_score(derivatives, subset_mask):
    if subset_mask.sum() == 0:
        return 0.0
    return float(np.mean(derivatives[subset_mask] > 0))


def confusion_masks(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return {
        "TP": (y_true == 1) & (y_pred == 1),
        "FP": (y_true == 0) & (y_pred == 1),
        "TN": (y_true == 0) & (y_pred == 0),
        "FN": (y_true == 1) & (y_pred == 0),
    }


def run_tcav(model, layers, inputs, embedding_features, y_true, y_pred,
             concept_specs, seed=42):
    rng = np.random.default_rng(seed)
    student_count = len(y_true)
    random_subsets = sample_random_concepts(student_count, seed=seed)
    results = {}
    for concept_name, spec in concept_specs.items():
        concept_mask, final_threshold = greedy_concept_mask(
            spec["measures"], spec["direction"]
        )
        concept_indices = np.flatnonzero(concept_mask)
        nonconcept_indices = build_nonconcept_set(student_count, concept_mask, rng)
        concept_features = embedding_features[concept_indices]
        nonconcept_features = embedding_features[nonconcept_indices]
        probe_accuracy = cav_probe_accuracy(concept_features, nonconcept_features)
        layer_derivatives = []
        layer_cavs = {}
        for layer in layers:
            layer_features = layer_activation_features(model, layer, inputs)
            cav_vector, _ = train_cav(
                layer_features[concept_indices],
                layer_features[nonconcept_indices],
            )
            derivatives, _ = directional_derivatives(model, layer, cav_vector, inputs)
            layer_derivatives.append(derivatives.detach().cpu().numpy())
            layer_cavs[layer] = cav_vector
        stacked_derivatives = np.stack(layer_derivatives, axis=0).mean(axis=0)
        class_masks = confusion_masks(y_true, y_pred)
        global_scores = {
            "pass": global_concept_score(stacked_derivatives, y_true == 1),
            "fail": global_concept_score(stacked_derivatives, y_true == 0),
        }
        local_scores = local_concept_score(stacked_derivatives)
        subset_scores = {
            name: subset_concept_score(stacked_derivatives, mask)
            for name, mask in class_masks.items()
        }
        random_sign_counts = np.array([
            global_concept_score(stacked_derivatives, random_subsets[index])
            for index in range(len(random_subsets))
        ])
        observed = global_concept_score(stacked_derivatives, np.ones(student_count, dtype=bool))
        if np.all(random_sign_counts == observed):
            p_value = 1.0
        else:
            p_value = float(stats.wilcoxon(
                random_sign_counts,
                np.full(len(random_sign_counts), observed),
                zero_method="wilcox",
            ).pvalue)
        results[concept_name] = {
            "concept_mask": concept_mask,
            "final_threshold": final_threshold,
            "concept_size": int(concept_mask.sum()),
            "probe_accuracy": probe_accuracy,
            "cav_vectors": layer_cavs,
            "derivatives": stacked_derivatives,
            "global_scores": global_scores,
            "local_scores": local_scores,
            "subset_scores": subset_scores,
            "random_sign_counts": random_sign_counts,
            "p_value": p_value,
        }
    p_values = np.array([results[name]["p_value"] for name in results])
    adjusted, rejected = benjamini_hochberg(p_values, alpha=0.05)
    for index, name in enumerate(results):
        results[name]["adjusted_p_value"] = float(adjusted[index])
        results[name]["significant"] = bool(rejected[index])
    return results
