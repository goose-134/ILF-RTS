import numpy as np
import pandas as pd


def build_interaction_tuples(clickstream, student_col="student_id", time_col="time",
                             action_col="action", object_col="object_id",
                             submission_col="submission_number"):
    columns = [student_col, time_col, action_col, object_col, submission_col]
    frame = clickstream[columns].copy()
    frame = frame.sort_values([student_col, time_col]).reset_index(drop=True)
    return frame


def fit_category_encoder(values):
    categories = pd.unique(pd.Series(values).dropna())
    return {value: index for index, value in enumerate(categories)}


def apply_category_encoder(values, mapping):
    return pd.Series(values).map(mapping).to_numpy()


def normalize_submission_count(frame, student_col, submission_col):
    global_max = frame[submission_col].max()
    if global_max == 0:
        global_max = 1.0
    frame = frame.copy()
    frame["norm_submission"] = frame[submission_col] / global_max
    return frame, float(global_max)


def add_delta_time(frame, student_col, time_col):
    frame = frame.copy()
    previous = frame.groupby(student_col)[time_col].shift(1)
    frame["delta_time"] = (frame[time_col] - previous).fillna(0.0)
    return frame


def truncate_interactions(frame, student_col, time_col, course_duration, progress):
    cutoff = progress * course_duration
    truncated = frame[frame[time_col] <= cutoff].copy()
    return truncated.reset_index(drop=True)


def encode_interactions(frame, action_col, object_col):
    action_mapping = fit_category_encoder(frame[action_col])
    object_mapping = fit_category_encoder(frame[object_col])
    frame = frame.copy()
    frame["action_idx"] = apply_category_encoder(frame[action_col], action_mapping)
    frame["object_idx"] = apply_category_encoder(frame[object_col], object_mapping)
    return frame, action_mapping, object_mapping


def assemble_student_arrays(frame, student_col):
    feature_columns = ["delta_time", "action_idx", "object_idx", "norm_submission"]
    student_arrays = []
    for student_id, group in frame.groupby(student_col):
        matrix = group[feature_columns].to_numpy(dtype=np.float32)
        student_arrays.append((student_id, matrix))
    return student_arrays


def zero_pad_sequences(student_arrays):
    max_length = max(matrix.shape[0] for _, matrix in student_arrays)
    dimension = student_arrays[0][1].shape[1]
    student_ids = []
    padded = np.zeros((len(student_arrays), max_length, dimension), dtype=np.float32)
    masks = np.zeros((len(student_arrays), max_length), dtype=bool)
    lengths = np.zeros(len(student_arrays), dtype=np.int64)
    for row, (student_id, matrix) in enumerate(student_arrays):
        length = matrix.shape[0]
        padded[row, :length] = matrix
        masks[row, :length] = True
        lengths[row] = length
        student_ids.append(student_id)
    return student_ids, padded, masks, lengths


def preprocess_clickstream(clickstream, course_duration, progress, student_col="student_id",
                           time_col="time", action_col="action", object_col="object_id",
                           submission_col="submission_number"):
    frame = build_interaction_tuples(
        clickstream, student_col, time_col, action_col, object_col, submission_col
    )
    frame, submission_max = normalize_submission_count(frame, student_col, submission_col)
    frame = add_delta_time(frame, student_col, time_col)
    frame = truncate_interactions(frame, student_col, time_col, course_duration, progress)
    frame, action_mapping, object_mapping = encode_interactions(frame, action_col, object_col)
    student_arrays = assemble_student_arrays(frame, student_col)
    student_ids, padded, masks, lengths = zero_pad_sequences(student_arrays)
    return {
        "student_ids": student_ids,
        "sequences": padded,
        "masks": masks,
        "lengths": lengths,
        "action_mapping": action_mapping,
        "object_mapping": object_mapping,
        "submission_max": submission_max,
        "max_length": padded.shape[1],
    }
