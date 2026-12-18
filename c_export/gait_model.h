#ifndef GAIT_MODEL_H
#define GAIT_MODEL_H

#define GAIT_WINDOW_SIZE 8
#define GAIT_INPUT_COLUMNS 20
#define GAIT_FEATURE_COUNT 100
#define GAIT_CLASS_COUNT 6

#ifdef __cplusplus
extern "C" {
#endif

int gait_predict(const float window[GAIT_WINDOW_SIZE][GAIT_INPUT_COLUMNS], float scores[GAIT_CLASS_COUNT]);

#ifdef __cplusplus
}
#endif

#endif
