# Gait Phase Prediction

**Six-phase gait classification from plantar pressure and inertial sensing**

For the personal project of Regeneron ISEF 2026 · ETSD021 · Zimu Wang

## Why I built it

I developed this classifier for a two-degree-of-freedom ankle–foot device powered by four pneumatic artificial muscles. A fixed timer can fall out of step when the wearer changes pace. I wanted the controller to tell when the heel touches down, when weight shifts toward the forefoot, and when the foot is in the air.

The insole provides 18 pressure readings per frame. An inertial measurement unit adds two angles. Pressure helps identify contact with the ground, while the angles help distinguish the two parts of swing when the insole is unloaded. The model turns the latest eight frames into one phase estimate that an embedded controller can use.

This repository contains the Python labeling and training code and a standalone C export of the logistic regression model. The model estimates the phase **at the most recent frame**. Predicting a future phase to compensate for pneumatic delay is a separate research question. The recordings, actuator firmware, and personal project materials are excluded.

## Run the C model

The [C implementation](c_export/gait_model.c) on ESP32 development board includes the feature extraction, standardization parameters and classifier weights. It runs without Python or a trained model file. The [header](c_export/gait_model.h) supports C and C++ callers.

Save this example as `demo.c` in the repository root.

```c
#include <stdio.h>
#include "c_export/gait_model.h"

int main(void) {
    const float window[GAIT_WINDOW_SIZE][GAIT_INPUT_COLUMNS] = {{0.0f}};
    float scores[GAIT_CLASS_COUNT];
    int phase = gait_predict(window, scores);
    printf("phase=%d\n", phase);
    return 0;
}
```

```sh
cc -std=c11 -O2 demo.c c_export/gait_model.c -o demo
./demo
```

The zero-filled input checks the interface and prints `phase=5` with the included weights. For real input, wait for eight complete, finite frames. Place the oldest frame in row 0 and the newest in row 7. The six output scores are unnormalized linear scores. The function returns the index of the largest score.

| ID | Phase | ID | Phase |
|---:|---|---:|---|
| 0 | Heel strike | 3 | Toe off |
| 1 | Full contact | 4 | Swing up |
| 2 | Heel off | 5 | Swing down |

## Train with your own recordings

Start with Python 3.12. Run these commands from the repository root on macOS or Linux.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p dataset/raw
```

To follow the original workflow, supply five recordings named `1.csv` through `5.csv` in `dataset/raw/`. Use one continuous recording per file, one frame per row and no header. Supply exactly 20 finite numeric values per frame. Remove timestamps, including numeric millisecond timestamps, before running the scripts.

| Columns (1-based) | Input |
|---|---|
| 1–11 | Forefoot pressure channels |
| 12–18 | Heel pressure channels |
| 19 | First IMU angle in degrees, used to split swing |
| 20 | Second IMU angle in degrees |

Use the original sensor ordering, scale, mounting orientation and sampling cadence when evaluating the included model. For a different sensor layout, verify the channel mapping and retrain. Record complete strides with both contact and unloaded intervals. Ensure all six phases appear in the training folds. Back up any previous outputs before running the scripts. The labeler overwrites its output even if no input files are present.

```sh
python auto_label_dataset.py
python train.py
```

1. [Labeling](auto_label_dataset.py) trims partial cycles and uses forefoot contact, heel pressure peaks, heel unloading and the first angle to assign heuristic phase labels. The labeled data is saved to `dataset/preprocessing/labeled_dataset.csv`.
2. [Training](train.py) keeps windows within each recording. For each channel it computes the mean, maximum, minimum, latest value and change from the first frame, giving 100 features. The full search compares six model families and can take substantial CPU time.
3. The selected model is exported under `gait_phase_model_results/<model>/c_export/`. Check `deploy_model_selection.json` for the selected paths. A new export can select a decision tree with a different function signature. The example above targets the bundled logistic regression export.

## What the archived result measures

The included C model matched **555 of 607** automatically labeled windows in recording 2, giving **91.43% accuracy** and **0.8813 macro F1**. Recordings 1, 3, 4 and 5 supplied the training windows. The comparison used overlapping windows and the reference labels came from sensor rules.

Recording 2 also informed model selection. The result describes agreement on that recording. Independent evaluation would require fresh recordings with separately verified labels. This release has no actuator controls and does not establish clinical benefit or a measured prediction lead time.
