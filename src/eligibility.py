import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


def build_eligibility_features(interactions, observation_window, student_col="student_id",
                               time_col="time", object_col="object_id",
                               graded_col="graded_submission",
                               watch_time_col="watch_time"):
    window = interactions[interactions[time_col] <= observation_window]
    rows = []
    for student_id, group in window.groupby(student_col):
        graded_assignments = group[graded_col].sum()
        video_watch_time = group[watch_time_col].sum()
        distinct_objects = group[object_col].nunique()
        rows.append((student_id, graded_assignments, video_watch_time, distinct_objects))
    return pd.DataFrame(rows, columns=["student_id", "graded_assignments",
                                       "video_watch_time", "distinct_objects"])


def fit_eligibility_model(feature_frame, labels, student_col="student_id", label_col="label"):
    feature_columns = ["graded_assignments", "video_watch_time", "distinct_objects"]
    merged = feature_frame.merge(labels, on=student_col, how="inner")
    model = LogisticRegression(max_iter=1000)
    model.fit(merged[feature_columns].to_numpy(), merged[label_col].to_numpy())
    return model, merged[student_col].to_numpy()


def select_threshold(model, feature_frame, labels, student_col="student_id",
                     label_col="label", target_precision=0.99, grid_size=1000):
    feature_columns = ["graded_assignments", "video_watch_time", "distinct_objects"]
    merged = feature_frame.merge(labels, on=student_col, how="inner")
    probabilities = model.predict_proba(merged[feature_columns].to_numpy())[:, 1]
    targets = merged[label_col].to_numpy()
    grid = np.linspace(0.0, 1.0, grid_size)
    threshold_table = []
    for tau in grid:
        predicted_fail = probabilities <= tau
        if predicted_fail.sum() == 0:
            continue
        true_fail = targets == 0
        precision = np.sum(predicted_fail & true_fail) / np.sum(predicted_fail)
        threshold_table.append((tau, precision))
    eligible = [item for item in threshold_table if item[1] >= target_precision]
    if not eligible:
        return max(threshold_table, key=lambda item: item[1])[0]
    return min(eligible, key=lambda item: item[0])[0]


def apply_eligibility_filter(model, feature_frame, tau, student_col="student_id"):
    feature_columns = ["graded_assignments", "video_watch_time", "distinct_objects"]
    probabilities = model.predict_proba(feature_frame[feature_columns].to_numpy())[:, 1]
    retained_mask = probabilities > tau
    retained_ids = feature_frame.loc[retained_mask, student_col].to_numpy()
    removed_ids = feature_frame.loc[~retained_mask, student_col].to_numpy()
    return retained_ids, removed_ids


def run_eligibility_filter(train_interactions, validation_interactions, all_interactions,
                           labels, observation_window, target_precision=0.99,
                           student_col="student_id", time_col="time",
                           object_col="object_id", graded_col="graded_submission",
                           watch_time_col="watch_time", label_col="label"):
    train_features = build_eligibility_features(
        train_interactions, observation_window, student_col, time_col,
        object_col, graded_col, watch_time_col
    )
    model, _ = fit_eligibility_model(
        train_features, labels, student_col, label_col
    )
    validation_features = build_eligibility_features(
        validation_interactions, observation_window, student_col, time_col,
        object_col, graded_col, watch_time_col
    )
    tau = select_threshold(
        model, validation_features, labels, student_col, label_col, target_precision
    )
    all_features = build_eligibility_features(
        all_interactions, observation_window, student_col, time_col,
        object_col, graded_col, watch_time_col
    )
    retained_ids, removed_ids = apply_eligibility_filter(
        model, all_features, tau, student_col
    )
    return tau, retained_ids, removed_ids
