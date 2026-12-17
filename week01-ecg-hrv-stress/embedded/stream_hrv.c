#include "stream_hrv.h"

#include <math.h>
#include <string.h>

#define RING(i) ((i) & (HRV_ECG_RING - 1))

/* Second-order Butterworth low-pass or high-pass (bilinear transform). */
static void design(hrv_biquad *f, float cutoff, float fs, int highpass)
{
    float k = tanf(3.14159265f * cutoff / fs);
    float norm = 1.0f / (1.0f + 1.41421356f * k + k * k);

    f->b0 = (highpass ? 1.0f : k * k) * norm;
    f->b1 = (highpass ? -2.0f : 2.0f * k * k) * norm;
    f->b2 = f->b0;
    f->a1 = 2.0f * (k * k - 1.0f) * norm;
    f->a2 = (1.0f - 1.41421356f * k + k * k) * norm;
}

static float filter(hrv_biquad *f, float x)
{
    float y = f->b0 * x + f->b1 * f->x1 + f->b2 * f->x2 - f->a1 * f->y1 - f->a2 * f->y2;

    f->x2 = f->x1;
    f->x1 = x;
    f->y2 = f->y1;
    f->y1 = y;
    return y;
}

int hrv_init(hrv_stream *s, uint32_t fs)
{
    if (fs < HRV_MIN_FS || fs > HRV_MAX_FS)
        return -1;
    memset(s, 0, sizeof *s);
    s->fs = fs;
    s->mwi_len = fs * 12 / 100;
    design(&s->highpass, 5.0f, (float)fs, 1);
    design(&s->lowpass, 18.0f, (float)fs, 0);
    return 0;
}

static float median(const float *values, uint32_t n)
{
    float sorted[HRV_RR_HISTORY];

    for (uint32_t i = 0; i < n; i++) { /* insertion sort, n is tiny */
        uint32_t j = i;
        for (; j > 0 && sorted[j - 1] > values[i]; j--)
            sorted[j] = sorted[j - 1];
        sorted[j] = values[i];
    }
    return n % 2 ? sorted[n / 2] : 0.5f * (sorted[n / 2 - 1] + sorted[n / 2]);
}

/* Update the running HRV sums with one RR interval in ms. */
static void add_interval(hrv_stream *s, float rr)
{
    s->rr_history[s->rr_seen % HRV_RR_HISTORY] = rr;
    s->rr_seen++;
    uint32_t n = s->rr_seen < HRV_RR_HISTORY ? s->rr_seen : HRV_RR_HISTORY;
    float typical = median(s->rr_history, n);

    /* Only past intervals are known, so a bad one is skipped, not repaired. */
    if (rr < 300.0f || rr > 2000.0f || fabsf(rr - typical) > 0.2f * typical) {
        s->rejected++;
        s->previous_ok = 0; /* no successive difference across a gap */
        return;
    }
    s->count++; /* Welford's method: mean and variance without storing data */
    float delta = rr - s->mean;
    s->mean += delta / (float)s->count;
    s->m2 += delta * (rr - s->mean);

    if (s->previous_ok) {
        float diff = rr - s->previous_rr;
        s->diff_sq += diff * diff;
        s->pairs++;
        if (fabsf(diff) > 50.001f)
            s->over50++;
    }
    s->previous_rr = rr;
    s->previous_ok = 1;
}

int hrv_push(hrv_stream *s, float sample, uint32_t *r_index)
{
    uint32_t n = s->n++;

    if (n == 0) { /* start the filter as if the input had always been this value */
        s->highpass.x1 = s->highpass.x2 = sample;
    }
    float band = filter(&s->lowpass, filter(&s->highpass, sample));
    s->ecg[RING(n)] = band;

    float slope = band - s->previous;
    s->previous = band;
    s->mwi_sum += slope * slope - s->mwi[s->mwi_pos];
    s->mwi[s->mwi_pos] = slope * slope;
    if (++s->mwi_pos == s->mwi_len) { /* recompute the sum to stop rounding drift */
        s->mwi_pos = 0;
        s->mwi_sum = 0.0f;
        for (uint32_t i = 0; i < s->mwi_len; i++)
            s->mwi_sum += s->mwi[i];
    }
    float energy = s->mwi_sum / (float)s->mwi_len;

    if (n < 2 * s->fs) { /* first 2 s: only learn how big a QRS is */
        if (energy > s->level)
            s->level = energy;
        s->last_peak_n = s->last_decay_n = n;
        return 0;
    }

    /* No beat for 1.7 s: the threshold is probably too high, so lower it. */
    if (s->candidate == 0.0f && n - s->last_peak_n > s->fs * 17 / 10
        && n - s->last_decay_n > s->fs / 2) {
        s->level *= 0.5f;
        s->last_decay_n = n;
    }

    int refractory = s->has_r && n - s->last_peak_n < s->fs * 3 / 10;
    if (energy > 0.3f * s->level && energy > s->candidate
        && (s->candidate > 0.0f || !refractory)) {
        s->candidate = energy;
        s->candidate_n = n;
    }

    /* The peak is final when nothing higher has appeared for 150 ms. */
    if (s->candidate == 0.0f || n - s->candidate_n < s->fs * 15 / 100)
        return 0;

    uint32_t first = s->candidate_n - s->fs * 20 / 100;
    uint32_t r = first;
    for (uint32_t i = first + 1; i <= s->candidate_n; i++)
        if (s->ecg[RING(i)] > s->ecg[RING(r)])
            r = i;

    float height = s->candidate < 3.0f * s->level ? s->candidate : 3.0f * s->level;
    s->level = 0.875f * s->level + 0.125f * height; /* one spike cannot dominate */
    s->last_peak_n = s->candidate_n;
    s->candidate = 0.0f;

    if (s->has_r)
        add_interval(s, (float)(r - s->last_r) * 1000.0f / (float)s->fs);
    s->last_r = r;
    s->has_r = 1;
    *r_index = r;
    return 1;
}

void hrv_read(const hrv_stream *s, hrv_result *out)
{
    memset(out, 0, sizeof *out);
    out->intervals = s->count;
    out->rejected = s->rejected;
    if (s->count > 0)
        out->mean_hr = 60000.0f / s->mean;
    if (s->count > 1)
        out->sdnn = sqrtf(s->m2 / (float)(s->count - 1));
    if (s->pairs > 0) {
        out->rmssd = sqrtf(s->diff_sq / (float)s->pairs);
        out->pnn50 = 100.0f * (float)s->over50 / (float)s->pairs;
    }
}

size_t hrv_state_size(void)
{
    return sizeof(hrv_stream);
}
