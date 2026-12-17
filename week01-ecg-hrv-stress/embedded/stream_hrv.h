/* Sample-by-sample R-peak detection and HRV for a microcontroller.
 * Fixed memory (one struct), no malloc, single-precision float. */
#ifndef STREAM_HRV_H
#define STREAM_HRV_H

#include <stddef.h>
#include <stdint.h>

#define HRV_MIN_FS 100
#define HRV_MAX_FS 1000
#define HRV_ECG_RING 512 /* filtered ECG history, must be a power of two */
#define HRV_MWI_MAX 128  /* moving window: 0.12 s at HRV_MAX_FS is 120 */
#define HRV_RR_HISTORY 9 /* intervals used for the local median */

typedef struct {
    float b0, b1, b2, a1, a2; /* coefficients */
    float x1, x2, y1, y2;     /* past inputs and outputs */
} hrv_biquad;

typedef struct {
    uint32_t fs, n; /* sampling rate, samples seen so far */
    hrv_biquad highpass, lowpass;
    float previous; /* last band-passed sample, for the derivative */
    float ecg[HRV_ECG_RING];
    float mwi[HRV_MWI_MAX];
    float mwi_sum;
    uint32_t mwi_len, mwi_pos;

    float level;     /* typical height of a QRS energy peak */
    float candidate; /* highest energy of the peak being followed, 0 = none */
    uint32_t candidate_n, last_peak_n, last_decay_n, last_r;
    int has_r;

    float rr_history[HRV_RR_HISTORY]; /* last intervals in ms, accepted or not */
    uint32_t rr_seen;

    uint32_t count, rejected, pairs, over50; /* running HRV */
    float mean, m2, diff_sq, previous_rr;
    int previous_ok;
} hrv_stream;

typedef struct {
    uint32_t intervals, rejected; /* accepted and rejected RR intervals */
    float mean_hr, sdnn, rmssd, pnn50;
} hrv_result;

/* Returns 0 on success, -1 if fs is out of range. */
int hrv_init(hrv_stream *s, uint32_t fs);
/* Feed one ECG sample. Returns 1 if a beat was confirmed; *r_index is then its
 * sample number. The answer arrives a short time after the beat itself. */
int hrv_push(hrv_stream *s, float sample, uint32_t *r_index);
/* HRV of all accepted intervals so far. Fields that cannot be computed yet are 0. */
void hrv_read(const hrv_stream *s, hrv_result *out);
size_t hrv_state_size(void);

#endif
