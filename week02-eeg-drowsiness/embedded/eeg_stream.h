/* Sample-by-sample EEG drowsiness detector for a microcontroller.
 * One channel, fixed memory (one struct), no malloc, single-precision float.
 * Chain: 0.5 Hz high-pass -> four band filters (delta, theta, alpha, beta) -> power per second
 * -> 8 s window -> three log features -> own-baseline subtraction -> logistic regression. */
#ifndef EEG_STREAM_H
#define EEG_STREAM_H

#include <stdint.h>
#include <stddef.h>

#define EEG_MIN_FS 100
#define EEG_MAX_FS 1000
#define EEG_WINDOW_S 8     /* seconds of band power in one decision */
#define EEG_WARMUP_S 10    /* filters need time to settle: no results before this second */
#define EEG_CAL_S 120      /* calibration: the person is assumed alert in the first 120 s */
#define EEG_ARTIFACT_UV 70.0f /* a sample this far from zero (after the 0.5 Hz high-pass) is an artifact; chosen on synthetic data, not tuned on real recordings */
#define EEG_NFEAT 3
#define EEG_NBANDS 4       /* delta 0.5-4, theta 4-8, alpha 8-13, beta 13-30 Hz */

typedef struct { float b0, b1, b2, a1, a2, z1, z2; } eeg_biquad;

/* Trained offline (Python, Day 7). Features are standardised with mean/scale, then
 * z = w . features + b. Probability of "drowsy" = 1 / (1 + exp(-z)). */
typedef struct {
    float mean[EEG_NFEAT], scale[EEG_NFEAT], w[EEG_NFEAT], b;
} eeg_model;

typedef struct {
    uint32_t fs, in_second;       /* sampling rate, samples seen in the current second */
    uint32_t seconds;             /* whole seconds seen */
    const eeg_model *model;
    eeg_biquad hp0, hp[3], lp[4];
    float sec_power[EEG_NBANDS];  /* sum of squares in the current second */
    float peak;                   /* largest |sample| in the current second */
    float ring[EEG_WINDOW_S][EEG_NBANDS]; /* mean-square power of the last 8 seconds */
    uint8_t ring_bad[EEG_WINDOW_S];       /* 1 = that second held an artifact */
    float cal_sum[EEG_NFEAT];
    uint32_t cal_count;
} eeg_stream;

enum { EEG_REJECTED = 0, EEG_CALIBRATING = 1, EEG_SCORED = 2 };

typedef struct {
    uint32_t end_second;          /* the window covers the 8 s before this second */
    int status;                   /* EEG_REJECTED, EEG_CALIBRATING or EEG_SCORED */
    float power[EEG_NBANDS];      /* mean-square power per band, valid unless REJECTED */
    float feat[EEG_NFEAT];        /* log(theta/alpha), log((theta+alpha)/beta), log(share of beta) */
    float prob_drowsy;            /* only when SCORED */
    int drowsy;                   /* 1 if prob_drowsy > 0.5, only when SCORED */
} eeg_result;

/* Returns 0 on success, -1 if fs is out of range or model is NULL. The model must stay valid. */
int eeg_init(eeg_stream *s, uint32_t fs, const eeg_model *model);
/* Feed one sample in microvolts. Returns 1 when a new result is ready (once per second,
 * starting at EEG_WARMUP_S), else 0. */
int eeg_push(eeg_stream *s, float sample_uv, eeg_result *out);
size_t eeg_state_size(void);

#endif
