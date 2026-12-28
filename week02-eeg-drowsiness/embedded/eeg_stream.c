#include "eeg_stream.h"

#include <math.h>
#include <string.h>

/* Second-order Butterworth section by the bilinear transform (designed once, in double). */
static void design(eeg_biquad *q, double fc, double fs, int highpass) {
    const double pi = 3.14159265358979323846;
    double k = tan(pi * fc / fs), r2 = 1.41421356237309505;
    double norm = 1.0 / (1.0 + r2 * k + k * k);
    double b0 = highpass ? norm : k * k * norm;
    q->b0 = (float)b0;
    q->b1 = (float)(highpass ? -2.0 * b0 : 2.0 * b0);
    q->b2 = (float)b0;
    q->a1 = (float)(2.0 * (k * k - 1.0) * norm);
    q->a2 = (float)((1.0 - r2 * k + k * k) * norm);
    q->z1 = q->z2 = 0.0f;
}

/* Transposed direct form II: the best of the simple forms for single precision. */
static float run(eeg_biquad *q, float x) {
    float y = q->b0 * x + q->z1;
    q->z1 = q->b1 * x - q->a1 * y + q->z2;
    q->z2 = q->b2 * x - q->a2 * y;
    return y;
}

int eeg_init(eeg_stream *s, uint32_t fs, const eeg_model *model) {
    static const double hp_edges[3] = {4.0, 8.0, 13.0};
    static const double lp_edges[4] = {4.0, 8.0, 13.0, 30.0};
    int i;
    if (fs < EEG_MIN_FS || fs > EEG_MAX_FS || model == NULL) return -1;
    memset(s, 0, sizeof *s);
    s->fs = fs;
    s->model = model;
    design(&s->hp0, 0.5, fs, 1);
    for (i = 0; i < 3; i++) design(&s->hp[i], hp_edges[i], fs, 1);
    for (i = 0; i < 4; i++) design(&s->lp[i], lp_edges[i], fs, 0);
    return 0;
}

/* Fill out->power and out->feat from the 8 s ring. Returns 0 if a ratio cannot be formed. */
static int features(const eeg_stream *s, eeg_result *out) {
    int b, t;
    float total = 0.0f;
    for (b = 0; b < EEG_NBANDS; b++) {
        float sum = 0.0f;
        for (t = 0; t < EEG_WINDOW_S; t++) sum += s->ring[t][b];
        out->power[b] = sum / EEG_WINDOW_S;
        total += out->power[b];
    }
    if (!(out->power[1] > 0.0f && out->power[2] > 0.0f && out->power[3] > 0.0f)) return 0;
    out->feat[0] = logf(out->power[1] / out->power[2]);
    out->feat[1] = logf((out->power[1] + out->power[2]) / out->power[3]);
    out->feat[2] = logf(out->power[3] / total);
    return 1;
}

static void score(eeg_stream *s, eeg_result *out) {
    const eeg_model *m = s->model;
    int i;
    float z = m->b;
    for (i = 0; i < EEG_NFEAT; i++) {
        float change = out->feat[i] - s->cal_sum[i] / (float)s->cal_count; /* vs own baseline */
        z += m->w[i] * (change - m->mean[i]) / m->scale[i];
    }
    if (z > 30.0f) z = 30.0f;
    if (z < -30.0f) z = -30.0f;
    out->prob_drowsy = 1.0f / (1.0f + expf(-z));
    out->drowsy = out->prob_drowsy > 0.5f;
}

int eeg_push(eeg_stream *s, float sample_uv, eeg_result *out) {
    float u = run(&s->hp0, sample_uv), v;
    int b, t, bad = 0;
    if (fabsf(u) > s->peak) s->peak = fabsf(u);
    v = run(&s->lp[0], u);
    s->sec_power[0] += v * v;
    for (b = 1; b < EEG_NBANDS; b++) {
        v = run(&s->lp[b], run(&s->hp[b - 1], u));
        s->sec_power[b] += v * v;
    }
    if (++s->in_second < s->fs) return 0;

    /* One second finished: store its power, then look at the last 8 seconds. */
    t = (int)(s->seconds % EEG_WINDOW_S);
    for (b = 0; b < EEG_NBANDS; b++) {
        s->ring[t][b] = s->sec_power[b] / (float)s->fs;
        s->sec_power[b] = 0.0f;
    }
    s->ring_bad[t] = s->peak > EEG_ARTIFACT_UV;
    s->peak = 0.0f;
    s->in_second = 0;
    s->seconds++;
    if (s->seconds < EEG_WARMUP_S || s->seconds < EEG_WINDOW_S) return 0;

    memset(out, 0, sizeof *out);
    out->end_second = s->seconds;
    for (t = 0; t < EEG_WINDOW_S; t++) bad |= s->ring_bad[t];
    if (!bad && features(s, out)) {
        if (s->seconds <= EEG_CAL_S) {
            for (b = 0; b < EEG_NFEAT; b++) s->cal_sum[b] += out->feat[b];
            s->cal_count++;
            out->status = EEG_CALIBRATING;
        } else if (s->cal_count > 0) {
            score(s, out);
            out->status = EEG_SCORED;
        }
    }
    return 1;
}

size_t eeg_state_size(void) { return sizeof(eeg_stream); }
