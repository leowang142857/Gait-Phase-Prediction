import csv
import json
import pickle
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    auc,
    average_precision_score,
    classification_report,
    f1_score,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from auto_label_dataset import RAW_DIR, load_rows, trim_rows

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "dataset" / "preprocessing" / "labeled_dataset.csv"
OUT = ROOT / "gait_phase_model_results"
COMMON = OUT / "_common"

RANDOM_STATE = 42
WINDOW_STRIDE = 1
MIN_WINDOW = 8
MAX_WINDOW = 20
FEATURE_COLUMNS = 20
CV_SPLITS = 3

LABEL_NAMES = [
    "heel_strike",
    "full_contact",
    "heel_off",
    "toe_off",
    "swing_up",
    "swing_down",
]
CLASS_LABELS = list(range(len(LABEL_NAMES)))


def load_preprocessed_dataset(path: Path) -> tuple[np.ndarray, np.ndarray]:
    rows: list[list[float]] = []

    with path.open("r", encoding="utf-8", newline="") as file:
        for row in csv.reader(file):
            rows.append([float(value) for value in row])

    array = np.asarray(rows, dtype=np.float64)
    return array[:, :FEATURE_COLUMNS], array[:, FEATURE_COLUMNS].astype(np.int64)


def get_sequence_lengths() -> list[tuple[str, int]]:
    lengths: list[tuple[str, int]] = []

    for path in sorted(RAW_DIR.glob("*.csv"), key=lambda file_path: int(file_path.stem)):
        lengths.append((path.stem, len(trim_rows(load_rows(path)))))

    return lengths


def split_into_sequences(
    features: np.ndarray,
    labels: np.ndarray,
    sequence_lengths: list[tuple[str, int]],
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    sequences: list[tuple[str, np.ndarray, np.ndarray]] = []
    start = 0

    for sequence_name, length in sequence_lengths:
        end = start + length
        sequences.append((sequence_name, features[start:end], labels[start:end]))
        start = end

    if start != len(features):
        raise ValueError("Sequence lengths do not match the preprocessed dataset.")

    return sequences


def get_run_lengths(sequences: list[tuple[str, np.ndarray, np.ndarray]]) -> list[int]:
    run_lengths: list[int] = []

    for _, _, labels in sequences:
        start = 0
        while start < len(labels):
            end = start
            while end + 1 < len(labels) and labels[end + 1] == labels[start]:
                end += 1
            run_lengths.append(end - start + 1)
            start = end + 1

    return run_lengths


def choose_window_size(sequences: list[tuple[str, np.ndarray, np.ndarray]]) -> int:
    run_lengths = get_run_lengths(sequences)
    candidate = int(round(np.percentile(run_lengths, 25)))
    return int(np.clip(candidate, MIN_WINDOW, MAX_WINDOW))


def build_feature_names() -> list[str]:
    feature_names: list[str] = []
    stat_names = ["mean", "max", "min", "last", "delta"]

    for stat_name in stat_names:
        for column_index in range(FEATURE_COLUMNS):
            feature_names.append(f"col_{column_index + 1:02d}_{stat_name}")

    return feature_names


def extract_window_features(window: np.ndarray) -> np.ndarray:
    mean_values = window.mean(axis=0)
    max_values = window.max(axis=0)
    min_values = window.min(axis=0)
    last_values = window[-1]
    delta_values = window[-1] - window[0]

    return np.concatenate(
        [mean_values, max_values, min_values, last_values, delta_values]
    ).astype(np.float64)


def build_window_dataset(
    sequences: list[tuple[str, np.ndarray, np.ndarray]],
    window_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    windows: list[np.ndarray] = []
    window_labels: list[int] = []
    groups: list[str] = []

    for sequence_name, sequence_features, sequence_labels in sequences:
        for end in range(window_size - 1, len(sequence_features), WINDOW_STRIDE):
            start = end - window_size + 1
            window = sequence_features[start : end + 1]
            windows.append(extract_window_features(window))
            window_labels.append(int(sequence_labels[end]))
            groups.append(sequence_name)

    return (
        np.asarray(windows, dtype=np.float64),
        np.asarray(window_labels, dtype=np.int64),
        np.asarray(groups),
    )


def estimate_model_size_bytes(model: Pipeline) -> int:
    return len(pickle.dumps(model))


def save_window_distribution_plot(labels: np.ndarray, output_path: Path) -> None:
    counts = np.bincount(labels, minlength=len(LABEL_NAMES))

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(np.arange(len(LABEL_NAMES)), counts, color="#2563eb")
    ax.set_xticks(np.arange(len(LABEL_NAMES)))
    ax.set_xticklabels(LABEL_NAMES, rotation=25, ha="right")
    ax.set_ylabel("window count")
    ax.set_title("Window label distribution")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: Path,
    title: str,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        labels=CLASS_LABELS,
        display_labels=LABEL_NAMES,
        ax=ax,
        colorbar=True,
        xticks_rotation=45,
    )
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_roc_curve(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    output_path: Path,
    title: str,
) -> None:
    y_bin = label_binarize(y_true, classes=CLASS_LABELS)

    fig, ax = plt.subplots(figsize=(8, 6))
    for class_index, class_name in enumerate(LABEL_NAMES):
        fpr, tpr, _ = roc_curve(y_bin[:, class_index], y_proba[:, class_index])
        ax.plot(fpr, tpr, label=f"{class_name} (AUC = {auc(fpr, tpr):.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1, label="chance")
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    ax.set_title(title)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_precision_recall_curve(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    output_path: Path,
    title: str,
) -> None:
    y_bin = label_binarize(y_true, classes=CLASS_LABELS)

    fig, ax = plt.subplots(figsize=(8, 6))
    for class_index, class_name in enumerate(LABEL_NAMES):
        precision, recall, _ = precision_recall_curve(
            y_bin[:, class_index], y_proba[:, class_index]
        )
        ap = average_precision_score(y_bin[:, class_index], y_proba[:, class_index])
        ax.plot(recall, precision, label=f"{class_name} (AP = {ap:.3f})")

    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.set_title(title)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_per_class_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: Path,
    title: str,
) -> None:
    precision, recall, f1_each, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=CLASS_LABELS,
        zero_division=0,
    )

    x = np.arange(len(LABEL_NAMES))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(x - width, precision, width=width, label="precision")
    ax.bar(x, recall, width=width, label="recall")
    ax.bar(x + width, f1_each, width=width, label="f1")
    ax.set_xticks(x)
    ax.set_xticklabels(LABEL_NAMES, rotation=25, ha="right")
    ax.set_ylabel("score")
    ax.set_ylim(0, 1.05)
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_feature_importance(
    model: Pipeline,
    feature_names: list[str],
    output_path: Path,
    title: str,
) -> None:
    clf = model.named_steps["clf"]
    if not hasattr(clf, "feature_importances_"):
        return

    importances = clf.feature_importances_
    top_indices = np.argsort(importances)[-20:]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(np.arange(len(top_indices)), importances[top_indices], color="#2563eb")
    ax.set_yticks(np.arange(len(top_indices)))
    ax.set_yticklabels([feature_names[index] for index in top_indices])
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def format_c_array(values: np.ndarray, values_per_line: int = 8) -> str:
    flattened = np.asarray(values, dtype=np.float64).reshape(-1)
    chunks: list[str] = []

    for start in range(0, len(flattened), values_per_line):
        row = ", ".join(f"{value:.10f}f" for value in flattened[start : start + values_per_line])
        chunks.append(f"    {row}")

    return ",\n".join(chunks)


def export_logistic_regression_to_c(
    model: Pipeline,
    window_size: int,
    output_dir: Path,
) -> tuple[Path, Path]:
    scaler = model.named_steps["scaler"]
    clf = model.named_steps["clf"]
    feature_count = clf.coef_.shape[1]
    class_count = clf.coef_.shape[0]

    header_path = output_dir / "gait_model.h"
    source_path = output_dir / "gait_model.c"
    logistic_coef_rows = ",\n".join(
        "    {" + ", ".join(f"{value:.10f}f" for value in row) + "}"
        for row in clf.coef_
    )

    header_path.write_text(
        f"""#ifndef GAIT_MODEL_H
#define GAIT_MODEL_H

#define GAIT_WINDOW_SIZE {window_size}
#define GAIT_INPUT_COLUMNS {FEATURE_COLUMNS}
#define GAIT_FEATURE_COUNT {feature_count}
#define GAIT_CLASS_COUNT {class_count}

int gait_predict(const float window[GAIT_WINDOW_SIZE][GAIT_INPUT_COLUMNS], float scores[GAIT_CLASS_COUNT]);

#endif
""",
        encoding="utf-8",
    )

    source_path.write_text(
        f"""#include "gait_model.h"

static const float SCALER_MEAN[GAIT_FEATURE_COUNT] = {{
{format_c_array(scaler.mean_)}
}};

static const float SCALER_SCALE[GAIT_FEATURE_COUNT] = {{
{format_c_array(scaler.scale_)}
}};

static const float LOGISTIC_COEF[GAIT_CLASS_COUNT][GAIT_FEATURE_COUNT] = {{
{logistic_coef_rows}
}};

static const float LOGISTIC_INTERCEPT[GAIT_CLASS_COUNT] = {{
{format_c_array(clf.intercept_)}
}};

static void extract_features(
    const float window[GAIT_WINDOW_SIZE][GAIT_INPUT_COLUMNS],
    float features[GAIT_FEATURE_COUNT]
) {{
    for (int col = 0; col < GAIT_INPUT_COLUMNS; ++col) {{
        float sum = 0.0f;
        float max_value = window[0][col];
        float min_value = window[0][col];
        float first_value = window[0][col];
        float last_value = window[GAIT_WINDOW_SIZE - 1][col];

        for (int row = 0; row < GAIT_WINDOW_SIZE; ++row) {{
            float value = window[row][col];
            sum += value;
            if (value > max_value) max_value = value;
            if (value < min_value) min_value = value;
        }}

        features[col] = sum / (float)GAIT_WINDOW_SIZE;
        features[GAIT_INPUT_COLUMNS + col] = max_value;
        features[GAIT_INPUT_COLUMNS * 2 + col] = min_value;
        features[GAIT_INPUT_COLUMNS * 3 + col] = last_value;
        features[GAIT_INPUT_COLUMNS * 4 + col] = last_value - first_value;
    }}
}}

int gait_predict(
    const float window[GAIT_WINDOW_SIZE][GAIT_INPUT_COLUMNS],
    float scores[GAIT_CLASS_COUNT]
) {{
    float features[GAIT_FEATURE_COUNT];
    float scaled[GAIT_FEATURE_COUNT];
    int best_class = 0;
    float best_score = 0.0f;

    extract_features(window, features);

    for (int feature_index = 0; feature_index < GAIT_FEATURE_COUNT; ++feature_index) {{
        scaled[feature_index] =
            (features[feature_index] - SCALER_MEAN[feature_index]) / SCALER_SCALE[feature_index];
    }}

    for (int class_index = 0; class_index < GAIT_CLASS_COUNT; ++class_index) {{
        float score = LOGISTIC_INTERCEPT[class_index];
        for (int feature_index = 0; feature_index < GAIT_FEATURE_COUNT; ++feature_index) {{
            score += LOGISTIC_COEF[class_index][feature_index] * scaled[feature_index];
        }}
        scores[class_index] = score;
        if (class_index == 0 || score > best_score) {{
            best_score = score;
            best_class = class_index;
        }}
    }}

    return best_class;
}}
""",
        encoding="utf-8",
    )

    return header_path, source_path


def build_tree_code(
    tree: DecisionTreeClassifier,
    node_index: int,
    depth: int,
) -> str:
    indent = "    " * depth
    left = tree.tree_.children_left[node_index]
    right = tree.tree_.children_right[node_index]

    if left == right:
        class_index = int(np.argmax(tree.tree_.value[node_index][0]))
        return f"{indent}return {class_index};\n"

    feature_index = int(tree.tree_.feature[node_index])
    threshold = float(tree.tree_.threshold[node_index])
    left_code = build_tree_code(tree, left, depth + 1)
    right_code = build_tree_code(tree, right, depth + 1)

    return (
        f"{indent}if (scaled[{feature_index}] <= {threshold:.10f}f) {{\n"
        f"{left_code}"
        f"{indent}}} else {{\n"
        f"{right_code}"
        f"{indent}}}\n"
    )


def export_decision_tree_to_c(
    model: Pipeline,
    window_size: int,
    output_dir: Path,
) -> tuple[Path, Path]:
    scaler = model.named_steps["scaler"]
    clf = model.named_steps["clf"]
    feature_count = scaler.mean_.shape[0]

    header_path = output_dir / "gait_model.h"
    source_path = output_dir / "gait_model.c"

    header_path.write_text(
        f"""#ifndef GAIT_MODEL_H
#define GAIT_MODEL_H

#define GAIT_WINDOW_SIZE {window_size}
#define GAIT_INPUT_COLUMNS {FEATURE_COLUMNS}
#define GAIT_FEATURE_COUNT {feature_count}
#define GAIT_CLASS_COUNT {len(LABEL_NAMES)}

int gait_predict(const float window[GAIT_WINDOW_SIZE][GAIT_INPUT_COLUMNS]);

#endif
""",
        encoding="utf-8",
    )

    tree_code = build_tree_code(clf, 0, 1)

    source_path.write_text(
        f"""#include "gait_model.h"

static const float SCALER_MEAN[GAIT_FEATURE_COUNT] = {{
{format_c_array(scaler.mean_)}
}};

static const float SCALER_SCALE[GAIT_FEATURE_COUNT] = {{
{format_c_array(scaler.scale_)}
}};

static void extract_features(
    const float window[GAIT_WINDOW_SIZE][GAIT_INPUT_COLUMNS],
    float features[GAIT_FEATURE_COUNT]
) {{
    for (int col = 0; col < GAIT_INPUT_COLUMNS; ++col) {{
        float sum = 0.0f;
        float max_value = window[0][col];
        float min_value = window[0][col];
        float first_value = window[0][col];
        float last_value = window[GAIT_WINDOW_SIZE - 1][col];

        for (int row = 0; row < GAIT_WINDOW_SIZE; ++row) {{
            float value = window[row][col];
            sum += value;
            if (value > max_value) max_value = value;
            if (value < min_value) min_value = value;
        }}

        features[col] = sum / (float)GAIT_WINDOW_SIZE;
        features[GAIT_INPUT_COLUMNS + col] = max_value;
        features[GAIT_INPUT_COLUMNS * 2 + col] = min_value;
        features[GAIT_INPUT_COLUMNS * 3 + col] = last_value;
        features[GAIT_INPUT_COLUMNS * 4 + col] = last_value - first_value;
    }}
}}

int gait_predict(const float window[GAIT_WINDOW_SIZE][GAIT_INPUT_COLUMNS]) {{
    float features[GAIT_FEATURE_COUNT];
    float scaled[GAIT_FEATURE_COUNT];

    extract_features(window, features);

    for (int feature_index = 0; feature_index < GAIT_FEATURE_COUNT; ++feature_index) {{
        scaled[feature_index] =
            (features[feature_index] - SCALER_MEAN[feature_index]) / SCALER_SCALE[feature_index];
    }}

{tree_code}}}
""",
        encoding="utf-8",
    )

    return header_path, source_path


def select_deploy_model(summary: list[dict]) -> dict:
    candidates = [item for item in summary if item["supports_c_export"]]
    best_f1 = max(item["test_f1_macro"] for item in candidates)
    near_best = [item for item in candidates if best_f1 - item["test_f1_macro"] <= 0.01]
    return min(near_best, key=lambda item: item["model_size_bytes"])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    COMMON.mkdir(parents=True, exist_ok=True)

    frame_features, frame_labels = load_preprocessed_dataset(DATA_FILE)
    sequences = split_into_sequences(frame_features, frame_labels, get_sequence_lengths())
    window_size = choose_window_size(sequences)
    feature_names = build_feature_names()
    window_features, window_labels, window_groups = build_window_dataset(sequences, window_size)

    (COMMON / "window_config.json").write_text(
        json.dumps(
            {
                "window_size": window_size,
                "window_stride": WINDOW_STRIDE,
                "window_label_rule": "use the label of the last frame in the window",
                "feature_count": len(feature_names),
                "feature_summary": ["mean", "max", "min", "last", "delta"],
                "raw_input_columns": FEATURE_COLUMNS,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (COMMON / "feature_names.json").write_text(
        json.dumps(feature_names, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    save_window_distribution_plot(window_labels, COMMON / "window_label_distribution.png")

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
    train_index, test_index = next(
        splitter.split(window_features, window_labels, groups=window_groups)
    )

    X_train = window_features[train_index]
    X_test = window_features[test_index]
    y_train = window_labels[train_index]
    y_test = window_labels[test_index]
    groups_train = window_groups[train_index]
    groups_test = window_groups[test_index]

    (COMMON / "split_info.json").write_text(
        json.dumps(
            {
                "train_groups": sorted(set(groups_train.tolist())),
                "test_groups": sorted(set(groups_test.tolist())),
                "train_windows": int(len(train_index)),
                "test_windows": int(len(test_index)),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    cv = GroupKFold(n_splits=min(CV_SPLITS, len(set(groups_train.tolist()))))

    pipelines_and_grids = [
        (
            "decision_tree",
            "DecisionTree",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", DecisionTreeClassifier(random_state=RANDOM_STATE)),
                ]
            ),
            {
                "clf__criterion": ["gini", "entropy", "log_loss"],
                "clf__splitter": ["best", "random"],
                "clf__max_depth": [3, 5, 8, 12, 16, 20, None],
                "clf__min_samples_split": [2, 4, 8, 12, 16],
                "clf__min_samples_leaf": [1, 2, 4, 8, 12],
                "clf__class_weight": [None, "balanced"],
                "clf__ccp_alpha": [0.0, 0.0005, 0.001, 0.005, 0.01],
            },
            True,
        ),
        (
            "random_forest",
            "RandomForest",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
                    ),
                ]
            ),
            {
                "clf__n_estimators": [100, 200, 300, 500],
                "clf__criterion": ["gini", "entropy", "log_loss"],
                "clf__max_depth": [8, 12, 16, 24, None],
                "clf__min_samples_split": [2, 4, 8, 12],
                "clf__min_samples_leaf": [1, 2, 4, 8],
                "clf__max_features": ["sqrt", "log2", None, 0.5],
                "clf__class_weight": [None, "balanced", "balanced_subsample"],
            },
            False,
        ),
        (
            "knn",
            "KNN",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", KNeighborsClassifier()),
                ]
            ),
            {
                "clf__n_neighbors": [1, 3, 5, 7, 9, 11, 15, 21, 31, 41],
                "clf__weights": ["uniform", "distance"],
                "clf__metric": ["minkowski", "euclidean", "manhattan"],
                "clf__p": [1, 2, 3],
                "clf__leaf_size": [20, 30, 40, 50],
            },
            False,
        ),
        (
            "logistic_regression",
            "LogisticRegression",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        LogisticRegression(
                            max_iter=3000,
                            random_state=RANDOM_STATE,
                            solver="lbfgs",
                            penalty="l2",
                        ),
                    ),
                ]
            ),
            {
                "clf__C": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 300.0, 1000.0],
                "clf__class_weight": [None, "balanced"],
                "clf__tol": [1e-4, 1e-3, 1e-2],
            },
            True,
        ),
        (
            "svm_rbf",
            "SVM_RBF",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        SVC(
                            kernel="rbf",
                            random_state=RANDOM_STATE,
                            probability=True,
                        ),
                    ),
                ]
            ),
            {
                "clf__C": [0.01, 0.1, 0.5, 1.0, 5.0, 20.0, 50.0, 100.0],
                "clf__gamma": ["scale", 0.0001, 0.001, 0.01, 0.05, 0.1, 1.0],
                "clf__class_weight": [None, "balanced"],
            },
            False,
        ),
        (
            "adaboost",
            "AdaBoost",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        AdaBoostClassifier(
                            estimator=DecisionTreeClassifier(
                                max_depth=2, random_state=RANDOM_STATE
                            ),
                            n_estimators=100,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
            {
                "clf__n_estimators": [50, 100, 200, 300, 500],
                "clf__learning_rate": [0.01, 0.05, 0.1, 0.3, 0.5, 1.0],
                "clf__estimator__criterion": ["gini", "entropy"],
                "clf__estimator__max_depth": [1, 2, 3, 4],
                "clf__estimator__min_samples_split": [2, 4, 8],
                "clf__estimator__min_samples_leaf": [1, 2, 4, 8],
            },
            False,
        ),
    ]

    summary: list[dict] = []

    for folder, display_name, pipeline, grid, supports_c_export in pipelines_and_grids:
        model_dir = OUT / folder
        model_dir.mkdir(parents=True, exist_ok=True)

        search = GridSearchCV(
            pipeline,
            param_grid=grid,
            cv=cv,
            scoring="f1_macro",
            n_jobs=-1,
            refit=True,
        )
        search.fit(X_train, y_train, groups=groups_train)
        best_model = search.best_estimator_

        y_train_pred = best_model.predict(X_train)
        y_test_pred = best_model.predict(X_test)
        y_test_proba = best_model.predict_proba(X_test)

        train_accuracy = accuracy_score(y_train, y_train_pred)
        test_accuracy = accuracy_score(y_test, y_test_pred)
        test_f1_macro = f1_score(y_test, y_test_pred, average="macro", zero_division=0)
        model_size_bytes = estimate_model_size_bytes(best_model)

        report = classification_report(
            y_test,
            y_test_pred,
            labels=CLASS_LABELS,
            target_names=LABEL_NAMES,
            zero_division=0,
        )
        (model_dir / "classification_report.txt").write_text(report, encoding="utf-8")
        joblib.dump(best_model, model_dir / "best_model.joblib")

        metrics = {
            "model": display_name,
            "window_size": window_size,
            "window_stride": WINDOW_STRIDE,
            "best_cv_f1_macro": float(search.best_score_),
            "train_accuracy": float(train_accuracy),
            "test_accuracy": float(test_accuracy),
            "test_f1_macro": float(test_f1_macro),
            "model_size_bytes": int(model_size_bytes),
            "supports_c_export": supports_c_export,
            "best_params": {
                key: (
                    value
                    if isinstance(value, (int, float, str, bool, type(None)))
                    else repr(value)
                )
                for key, value in search.best_params_.items()
            },
        }
        (model_dir / "metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        save_confusion_matrix(
            y_test,
            y_test_pred,
            model_dir / "confusion_matrix.png",
            f"{display_name} confusion matrix",
        )
        save_roc_curve(
            y_test,
            y_test_proba,
            model_dir / "roc_curve.png",
            f"{display_name} ROC (OvR)",
        )
        save_precision_recall_curve(
            y_test,
            y_test_proba,
            model_dir / "precision_recall_curve.png",
            f"{display_name} precision-recall (OvR)",
        )
        save_per_class_metrics(
            y_test,
            y_test_pred,
            model_dir / "per_class_metrics.png",
            f"{display_name} per-class metrics",
        )
        save_feature_importance(
            best_model,
            feature_names,
            model_dir / "feature_importance.png",
            f"{display_name} feature importance",
        )

        metrics["model_dir"] = folder
        summary.append(metrics)
        print(display_name, "best:", search.best_params_, "test_f1_macro:", round(test_f1_macro, 4))

    deploy_model_info = select_deploy_model(summary)
    deploy_dir = OUT / deploy_model_info["model_dir"] / "c_export"
    deploy_dir.mkdir(parents=True, exist_ok=True)
    deploy_model = joblib.load(OUT / deploy_model_info["model_dir"] / "best_model.joblib")

    if deploy_model_info["model_dir"] == "logistic_regression":
        header_path, source_path = export_logistic_regression_to_c(
            deploy_model, window_size, deploy_dir
        )
    else:
        header_path, source_path = export_decision_tree_to_c(
            deploy_model, window_size, deploy_dir
        )

    deploy_summary = {
        "selected_model": deploy_model_info["model"],
        "selected_model_dir": deploy_model_info["model_dir"],
        "window_size": window_size,
        "selection_rule": "highest macro F1 among C-exportable models; if within 0.01, choose the smaller model",
        "c_header": str(header_path.relative_to(ROOT)),
        "c_source": str(source_path.relative_to(ROOT)),
    }

    (OUT / "all_models_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (OUT / "deploy_model_selection.json").write_text(
        json.dumps(deploy_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("Done. Output directory:", OUT)


if __name__ == "__main__":
    main()
