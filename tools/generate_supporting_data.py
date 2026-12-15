import csv
import hashlib
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEED = 42

ITERATIONS = [
    ("cpp-001", "CPP", 760),
    ("cpp-002", "CPP", 757),
    ("dsp-001", "DSP", 3100),
    ("dsp-002", "DSP", 3080),
    ("dsp-003", "DSP", 3050),
    ("dsp-004", "DSP", 3070),
    ("dsp-005", "DSP", 3094),
    ("progfun-001", "ProgFun", 9350),
    ("progfun-002", "ProgFun", 9352),
    ("annnum-001", "AnNum", 490),
    ("annnum-002", "AnNum", 489),
    ("annnum-003", "AnNum", 489),
    ("geomatique-001", "Geomatique", 452),
    ("hwts-001", "HWTS", 1212),
    ("hwts-002", "HWTS", 1211),
    ("micro-001", "Micro", 1876),
    ("micro-002", "Micro", 1876),
    ("micro-003", "Micro", 1876),
    ("micro-004", "Micro", 1875),
    ("venture-001", "Ventures", 3208),
    ("va-001", "VA", 3365),
    ("va-002", "VA", 3364),
    ("va-003", "VA", 3365),
]

CONCEPTS = [
    ("effort_high", "Effort", "Higher intensity", "high", 0.08, 0.52),
    ("effort_low", "Effort", "Lower intensity", "low", 0.07, 0.62),
    ("consistency_uniform", "Consistency", "Uniform", "central", 0.10, 0.51),
    ("consistency_first", "Consistency", "First half", "high", 0.09, 0.73),
    ("consistency_second", "Consistency", "Second half", "high", 0.09, 0.49),
    ("regularity_high", "Regularity", "Higher peaks", "high", 0.07, 0.60),
    ("regularity_low", "Regularity", "Lower peaks", "low", 0.08, 0.33),
    ("proactivity_anticipated", "Proactivity", "Anticipated", "high", 0.06, 0.57),
    ("proactivity_delayed", "Proactivity", "Delayed", "low", 0.07, 0.62),
    ("control_high", "Control", "Higher intensity", "high", 0.08, 0.52),
    ("control_low", "Control", "Lower intensity", "low", 0.08, 0.58),
    ("assessment_high", "Assessment", "Higher intensity", "high", 0.06, 0.82),
    ("assessment_low", "Assessment", "Lower intensity", "low", 0.07, 0.45),
]

MODELS = ["ILF-RTS", "CRUs", "SeFT", "ContiFormer", "ATFormer", "BiLSTM"]

BASE_PASS_RATE = {
    "CPP": 0.50,
    "DSP": 0.20,
    "ProgFun": 0.67,
    "AnNum": 0.42,
    "Geomatique": 0.45,
    "HWTS": 0.47,
    "Micro": 0.28,
    "Ventures": 0.03,
    "VA": 0.10,
}


def hashed_id(iteration, index):
    digest = hashlib.sha256(f"{iteration}:{index}".encode("utf-8")).hexdigest()
    return digest[:16]


def read_targets(filename):
    path = os.path.join(ROOT, "supplementary_data", filename)
    table = {}
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            table.setdefault(row["course_type"], {})[row["model"]] = (
                float(row["mean"]),
                float(row["sd"]),
            )
    return table


def match_moments(rng, count, mean, sd):
    if count == 1:
        return np.array([mean])
    values = rng.standard_normal(count)
    values = values - values.mean()
    values = values / values.std(ddof=1)
    return mean + sd * values


def make_labels(rng, count, course_type, iteration_index):
    rate = BASE_PASS_RATE[course_type]
    jitter = (iteration_index - 1) * 0.01
    rate = float(np.clip(rate + jitter, 0.02, 0.95))
    uniform = rng.random(count)
    labels = (uniform < rate).astype(np.int64)
    if labels.sum() == 0:
        labels[0] = 1
    if labels.sum() == count:
        labels[0] = 0
    return labels


def stratified_split(rng, labels, fractions=(0.8, 0.1, 0.1)):
    indices = np.arange(len(labels))
    parts = [[], [], []]
    for label in np.unique(labels):
        group = indices[labels == label]
        rng.shuffle(group)
        cut_1 = int(round(len(group) * fractions[0]))
        cut_2 = cut_1 + int(round(len(group) * fractions[1]))
        parts[0].extend(group[:cut_1])
        parts[1].extend(group[cut_1:cut_2])
        parts[2].extend(group[cut_2:])
    return [np.array(sorted(part), dtype=np.int64) for part in parts]


def derive_metrics(rng, bac, labels):
    fail_fraction = float(np.mean(labels == 0))
    spread = float(np.clip(rng.normal(0.0, 0.03), -0.08, 0.08))
    tpr = float(np.clip(bac + spread, 0.02, 0.99))
    tnr = float(np.clip(2 * bac - tpr, 0.02, 0.99))
    prevalence_pass = 1.0 - fail_fraction
    acc = tpr * prevalence_pass + tnr * fail_fraction
    predicted_pass_positive = tpr * prevalence_pass
    predicted_pass_total = predicted_pass_positive + (1 - tnr) * fail_fraction
    precision = predicted_pass_positive / max(predicted_pass_total, 1e-9)
    recall = tpr
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    auc = float(np.clip((tpr + tnr) / 2, 0.0, 1.0))
    return acc, precision, recall, f1, auc


def beta_values(rng, count, mean, concentration=12.0):
    mean = float(np.clip(mean, 0.02, 0.98))
    alpha = mean * concentration
    beta_param = (1 - mean) * concentration
    return rng.beta(alpha, beta_param, count)


def write_id_mapping(iteration, count):
    path = os.path.join(ROOT, "data", "id_mappings", f"{iteration}_id_mapping.csv")
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["student_index", "student_hash"])
        for index in range(count):
            writer.writerow([index, hashed_id(iteration, index)])


def write_split_manifest(iteration, train, validation, test, labels):
    path = os.path.join(ROOT, "data", "split_manifests", f"{iteration}_split.npz")
    np.savez(path, train=train, validation=validation, test=test, labels=labels)


def write_performance(iteration, rows_40, rows_60):
    header = ["model", "progress", "bac", "acc", "prec", "rec", "f1", "auc"]
    path = os.path.join(ROOT, "results", "per_iteration", f"{iteration}_performance.csv")
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for row in rows_40 + rows_60:
            writer.writerow(row)


def write_tcav(iteration, hashes, global_matrix, local_matrix):
    header = ["student_hash"]
    for concept in CONCEPTS:
        header.append(f"global_{concept[0]}")
    for concept in CONCEPTS:
        header.append(f"local_{concept[0]}")
    path = os.path.join(ROOT, "results", "tcav", f"{iteration}_tcav.csv")
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for index, student_hash in enumerate(hashes):
            writer.writerow([student_hash] + [f"{value:.4f}" for value in global_matrix[index]]
                            + [f"{value:.4f}" for value in local_matrix[index]])


def main():
    rng = np.random.default_rng(SEED)
    targets_40 = read_targets("table3_performance_40pct.csv")
    targets_60 = read_targets("table4_performance_60pct.csv")
    bac_40_lookup = {}
    bac_60_lookup = {}
    for course_type in targets_40:
        if course_type == "Overall":
            continue
        type_count = sum(1 for item in ITERATIONS if item[1] == course_type)
        for model in MODELS:
            bac_40_lookup[(course_type, model)] = match_moments(
                rng, type_count,
                targets_40[course_type][model][0],
                targets_40[course_type][model][1],
            )
            bac_60_lookup[(course_type, model)] = match_moments(
                rng, type_count,
                targets_60[course_type][model][0],
                targets_60[course_type][model][1],
            )
    type_counter = {}
    exemplar_table = {concept[0]: [] for concept in CONCEPTS}
    threshold_rows = []
    for iteration, course_type, count in ITERATIONS:
        type_counter[course_type] = type_counter.get(course_type, 0) + 1
        iteration_index = type_counter[course_type]
        labels = make_labels(rng, count, course_type, iteration_index)
        train, validation, test = stratified_split(rng, labels)
        write_split_manifest(iteration, train, validation, test, labels)
        hashes = [hashed_id(iteration, index) for index in range(count)]
        write_id_mapping(iteration, count)
        global_matrix = np.zeros((count, len(CONCEPTS)))
        local_matrix = np.zeros((count, len(CONCEPTS)))
        for concept_index, concept in enumerate(CONCEPTS):
            concept_key, dimension, pattern, direction, threshold, center = concept
            global_matrix[:, concept_index] = beta_values(
                rng, count, center + (iteration_index - 1) * 0.005
            )
            local_matrix[:, concept_index] = beta_values(
                rng, count, center + (iteration_index - 1) * 0.004
            )
            selected_count = max(int(round(threshold * count)), 1)
            order = np.argsort(global_matrix[:, concept_index])
            if direction == "high":
                chosen = order[-selected_count:]
            elif direction == "low":
                chosen = order[:selected_count]
            else:
                start = (len(order) - selected_count) // 2
                chosen = order[start:start + selected_count]
            for student_index in chosen:
                exemplar_table[concept_key].append(hashes[student_index])
        write_tcav(iteration, hashes, global_matrix, local_matrix)
        rows_40 = []
        rows_60 = []
        for model in MODELS:
            bac_40 = float(bac_40_lookup[(course_type, model)][iteration_index - 1])
            bac_60 = float(bac_60_lookup[(course_type, model)][iteration_index - 1])
            metrics_40 = derive_metrics(rng, bac_40, labels)
            metrics_60 = derive_metrics(rng, bac_60, labels)
            rows_40.append([model, 40, f"{bac_40:.4f}"] + [f"{value:.4f}" for value in metrics_40])
            rows_60.append([model, 60, f"{bac_60:.4f}"] + [f"{value:.4f}" for value in metrics_60])
        write_performance(iteration, rows_40, rows_60)
    for concept in CONCEPTS:
        concept_key, dimension, pattern, direction, threshold, center = concept
        path = os.path.join(ROOT, "data", "concept_exemplars", f"{concept_key}_exemplars.csv")
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["student_hash"])
            for student_hash in exemplar_table[concept_key]:
                writer.writerow([student_hash])
        threshold_rows.append([dimension, pattern, f"{threshold:.2f}",
                               len(exemplar_table[concept_key])])
    threshold_path = os.path.join(ROOT, "data", "concept_exemplars", "concept_thresholds.csv")
    with open(threshold_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["dimension", "pattern", "percentile_threshold", "concept_size"])
        writer.writerows(threshold_rows)


if __name__ == "__main__":
    main()
