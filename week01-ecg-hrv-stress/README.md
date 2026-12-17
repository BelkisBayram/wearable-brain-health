# Week 01: ECG, heart rate variability and stress

**Status: complete.** Short report at the [end of this page](#week-1-report).

The autonomic nervous system, regulated by the brain, changes the time between heartbeats.
This project measures that variability (HRV) from a single-lead ECG.

## Plan
- [x] Day 1: synthetic ECG and R-peak detection
- [x] Day 2: time-domain HRV (SDNN, RMSSD, pNN50)
- [x] Day 3: frequency-domain HRV (LF, HF)
- [x] Day 4: artifact and ectopic beat handling
- [x] Day 5: validation on a public recording
- [x] Day 6: rest vs. stress classifier
- [x] Day 7: embedded-friendly streaming version and report

## Day 1
`hrv/ecg.py` generates a synthetic ECG with known beat times (plus noise and baseline
wander) and detects R peaks with a Pan-Tompkins-style pipeline. All results so far are
on **synthetic data**.

```bash
pip install -r requirements.txt
python demo.py
pytest
```

The Day 7 part also needs a C compiler (`gcc` or `clang`).

![R-peak detection](figures/day1_rpeaks.png)

## Day 2
`hrv/time_domain.py` turns R-peak times into **RR intervals** (time between consecutive
beats, in ms) and computes four numbers:

| Metric | Meaning |
|--------|---------|
| Mean HR | 60000 / mean RR, in beats per minute |
| SDNN | standard deviation of RR: overall variability |
| RMSSD | root mean square of successive RR differences: fast, beat-to-beat variability |
| pNN50 | percentage of successive differences larger than 50 ms |

**Why:** heart rate alone does not show how the rhythm changes from beat to beat. RMSSD and
pNN50 are mainly linked to parasympathetic (vagal) activity, and often drop under stress.
SDNN also includes slower changes and depends on recording length, so compare it only
between recordings of equal duration (here 5 minutes).

![RR intervals](figures/day2_rr.png)

Results from `python demo.py` (**synthetic data**, 5 min each):

| Recording | Mean HR (bpm) | SDNN (ms) | RMSSD (ms) | pNN50 (%) |
|-----------|---------------|-----------|------------|-----------|
| low variability | 70.1 | 15.2 | 21.3 | 0.9 |
| high variability | 70.2 | 60.6 | 85.3 | 50.9 |

Values from detected peaks matched the true beat times to the shown precision. With more
noise, peaks start to move by one sample (4 ms) and small errors appear. Largest error over
10 recordings per noise level:

| Noise (std) | SDNN (ms) | RMSSD (ms) | pNN50 (points) |
|-------------|-----------|------------|----------------|
| 0.05 | 0.00 | 0.00 | 0.00 |
| 0.10 | 0.05 | 0.09 | 0.29 |
| 0.15 | 0.22 | 0.47 | 0.58 |

**Limits:** the synthetic beats fall exactly on sample points and each interval is random and
independent, which is easier and simpler than a real heart. These results check the code;
they are not evidence of accuracy on real recordings.

## Day 3
`hrv/frequency_domain.py` asks **how fast** the rhythm changes, not only how much:

1. Each RR interval arrives once per beat, so the series is unevenly spaced in time.
2. It is resampled to an even 4 Hz grid with a cubic spline.
3. Welch's method (128 s windows, 50% overlap) estimates the power spectral density.
4. The area under the spectrum is summed in two standard bands.

| Band | Range (Hz) | Common interpretation |
|------|------------|-----------------------|
| LF | 0.04 to 0.15 | mix of sympathetic and parasympathetic activity, linked to blood pressure regulation |
| HF | 0.15 to 0.40 | parasympathetic (vagal) activity that follows breathing |

**Why:** two recordings can have the same overall variability but different rhythms. To test
the code, `oscillating_beats` builds beat times from two sine waves of chosen size, so the
correct power is known in advance (a sine of amplitude A has power A²/2).

![RR spectrum](figures/day3_spectrum.png)

Results from `python demo.py` (**synthetic data**, 5 min each, peaks detected from the ECG):

| Case | LF expected | LF measured | HF expected | HF measured | LF/HF |
|------|-------------|-------------|-------------|-------------|-------|
| strong HF (0.25 Hz) | 200 | 201.4 | 800 | 795.3 | 0.25 |
| strong LF (0.10 Hz) | 800 | 798.4 | 112 | 111.4 | 7.17 |
| slow breathing (0.10 Hz only) | 800 | 796.4 | 0 | 1.0 | very large |

Power is in ms². The third case matters: the same breathing-type oscillation, slowed to
6 breaths per minute, lands in the LF band. A high LF/HF therefore does not prove stress,
and LF/HF should not be read as a simple "sympathetic vs. parasympathetic balance".
Breathing rate should be known or controlled.

**Limits:** pure sine waves are far cleaner than a real heart rhythm, so these small errors
only show that the calculation is correct. A single missed or false beat can distort the
spectrum a lot; that is Day 4.

## Day 4
A wearable ECG is noisy, and one wrong beat creates one or two very wrong RR intervals.
`hrv/artifacts.py` repairs the **list of beats** before any HRV number is calculated.

An interval is suspicious if it differs by more than 20% from the **local median** (up to 11
neighbouring intervals). The pattern around it decides the repair:

| Pattern | Likely cause | Repair |
|---------|--------------|--------|
| short, and adding a neighbour gives one normal interval | false detection | remove the beat |
| short then long, together about two normal intervals | ectopic (early) beat | move it to the middle |
| long, about 2 or 3 normal intervals | missed detection | insert evenly spaced beats |
| none of these | unknown | flag it, change nothing |

**Why:** HRV is built from differences between intervals, so a few errors dominate the result.
The median is used because, unlike the mean, one outlier hardly moves it. Repairing beat times
means the Day 2 and Day 3 code works unchanged.

![Artifact repair](figures/day4_artifacts.png)

Results from `python demo.py` (**synthetic data**, 5 min, 4 ectopic + 4 lost + 4 false beats,
peaks detected from the damaged ECG):

| Recording | SDNN (ms) | RMSSD (ms) | pNN50 (%) | LF (ms²) | HF (ms²) |
|-----------|-----------|------------|-----------|----------|----------|
| clean | 30.1 | 28.7 | 5.7 | 449.8 | 443.8 |
| damaged | 124.9 | 164.0 | 13.5 | 6184.4 | 9469.7 |
| repaired | 29.8 | 28.8 | 6.0 | 443.5 | 420.4 |

Over 20 damaged recordings, the largest error after repair was 0.2 ms (SDNN and RMSSD),
0.9 points (pNN50), 6.3 ms² (LF) and 23.4 ms² (HF).

The same rule also raises **false alarms** when healthy rhythm varies a lot. On clean synthetic
recordings with independent random intervals (20 recordings of 5 min per row):

| RR std (ms) | Beats changed (%) | Flagged only (%) |
|-------------|-------------------|------------------|
| 15 | 0.00 | 0.00 |
| 40 | 0.00 | 0.00 |
| 60 | 0.07 | 0.47 |
| 80 | 0.80 | 2.57 |

**Limits:** the test artifacts are isolated (at least 8 beats apart); bursts of noise would be
harder. The synthetic ectopic beat has a normal shape, unlike many real ones. Repaired beats are
estimates, so a recording with many repairs should be rejected, not trusted. The 20% limit is a
common simple choice and was not tuned on real data.

## Day 5
Until now everything was synthetic. Today the same code runs on a **real, public ECG**: record 100
of the MIT-BIH Arrhythmia Database (30 min, 360 Hz, lead MLII, 650 000 samples), which comes with
beat-by-beat labels from cardiologists. `hrv/physionet.py` downloads three small files from the
wfdb-python repository on GitHub (PhysioNet itself was not reachable from the build machine) and
keeps them in `data/`, which is not committed. `hrv/validation.py` pairs each annotated beat with
at most one detected beat within 150 ms, then counts found, missed and extra beats.

Results from `python demo.py` (**real data**, 2273 annotated beats, 34 of them not normal: 33
atrial premature beats and 1 ventricular premature beat):

| Check | Result |
|-------|--------|
| beats found / missed / extra | 2273 / 0 / 0 |
| sensitivity, precision | 100.00%, 100.00% |
| timing offset vs annotation | mean -0.15 ms, std 1.15 ms, largest 44.4 ms |

The detector was written and tuned on synthetic data and was not changed for this test. One
record of a calm, mostly regular rhythm is an easy case, so this does **not** show that it works
on noisy wearable data or on other patients.

**The more interesting result is about HRV.** Clinical HRV uses only normal-to-normal (NN)
intervals, because a premature beat creates one short and one long interval that are not
autonomic variability. Per 5-minute window (RMSSD in ms; HF in ms²):

| Window | NN-only reference RMSSD | detected, no repair | detected + Day 4 repair | HF no repair | HF repaired |
|--------|------------------------|---------------------|-------------------------|--------------|-------------|
| 0-5 min | 26.0 | 56.0 | 34.5 | 769 | 529 |
| 5-10 | 25.4 | 42.7 | 25.6 | 684 | 503 |
| 10-15 | 28.8 | 61.4 | 28.7 | 604 | 526 |
| 15-20 | 29.6 | 61.5 | 29.8 | 1096 | 630 |
| 20-25 | 27.2 | 78.6 | 35.7 | 967 | 616 |
| 25-30 | 29.7 | 77.7 | 40.7 | 1125 | 705 |

- Without repair, RMSSD is **1.7 to 2.9 times too high** because of the premature beats alone.
  Detection is not the problem: using all annotated beats gives almost the same numbers
  (largest RMSSD gap 2.88 ms).
- The Day 4 repair changed or flagged 33 beats (30 ectopic, 3 unresolved), and all 33 are
  within 1 s of an annotated premature beat. It never touched a normal beat here.
- It fixes most windows (error under 0.3 ms in three of six) but not all: the largest RMSSD
  error after repair is 11.1 ms. Premature beats that come in short runs are harder, and
  moving a beat to the midpoint is only an estimate.
- Repaired HF is not the same as the NN-only value either; I did not compute an NN-only HF
  because the spectrum needs an unbroken beat series.

![Real ECG and HRV](figures/day5_real_ecg.png)

**Limits:** one patient, 30 minutes, one dataset; the reference is itself a human annotation;
a patient on cardiac medication (see the record header) is not a healthy-resting model. The
150 ms tolerance and 20% repair threshold were not tuned. Also, this record has no stress
labels, so it says nothing about stress yet (Day 6).

Data: Moody GB, Mark RG. *The impact of the MIT-BIH Arrhythmia Database.* IEEE Eng Med Biol
2001; Goldberger et al., PhysioNet, Circulation 2000.

## Day 6
`hrv/stress.py` decides whether a 3-minute window is **rest or stress**. Each window goes through
the whole pipeline (ECG, R peaks, Day 4 repair, HRV), giving six numbers: mean heart rate, pNN50
and the logarithms of SDNN, RMSSD, LF and HF. A logistic regression combines them.

**The data is synthetic.** The public stress datasets on PhysioNet and other research servers
could not be downloaded from the build machine. So 24 people were simulated, each with their own
resting values and their own reaction to stress. What stress does was **written in as an
assumption**: on average the heart is 9 bpm faster, the HF (vagal) oscillation is smaller, LF has
no clear direction and breathing is a little faster. Lower HF under stress is the most common
finding in a review by Kim et al. (2018, [DOI](https://doi.org/10.30773/pi.2017.08.17)), which
also reports higher LF, not modelled here. The sizes of all effects are my own choice.

**Why it is tested this way:**
- **Leave-one-person-out:** the model is always tested on a person it has never seen. Mixing one
  person's windows into both training and test would let it learn the person, not the stress.
- **Change from own rest:** people differ a lot at rest (one person's stressed heart rate is
  another's calm one). One extra rest recording per person is subtracted from their windows. That
  recording is never used as a training or test sample.
- **Heart rate alone** is the comparison: HRV features are only worth their cost if they beat it.

![Rest vs. stress](figures/day6_stress.png)

Results from `python demo.py` (**synthetic data**, 24 people, 192 windows, chance = 50%):

| Features | Accuracy | People below 75% | Range over 5 other simulated groups |
|----------|----------|------------------|-------------------------------------|
| heart rate only | 70.8% | 14 | 67.2 to 74.0% |
| all 6 | 74.5% | 7 | 71.4 to 80.2% |
| heart rate only, change from own rest | 81.8% | 6 | 71.9 to 83.3% |
| all 6, change from own rest | 82.8% | 5 | 77.6 to 89.1% |

- Using each person's own rest as a reference helped in all 5 other groups (2.1 to 15.6 points
  with 6 features).
- The six features were never worse than heart rate alone (both relative to own rest), but the
  advantage was anywhere from 0.5 to 17.2 points. With 24 people, small differences mean little.
- The average hides individuals: for at least one person every version is at 50%.

**Limits:** these scores are **not** evidence that stress can be detected in real people. The
classifier only recovers the differences I put into the simulation. Real stress is not a clean
on/off state; movement, posture, talking, caffeine and fitness change the same numbers. The rest
reference was recorded in ideal conditions. The next honest step would be a labelled dataset such
as WESAD or PhysioNet's driver stress recordings, with the same leave-one-person-out test.

## Day 7
A wearable cannot wait for the whole recording. `embedded/stream_hrv.c` receives **one ECG sample
at a time** and keeps everything in one fixed struct (**2760 bytes**, no `malloc`, single-precision
float). `hrv/streaming.py` compiles it and runs it from Python so it can be tested like the rest.

| Step | Offline (Day 1 to 4) | Streaming (C) |
|------|----------------------|---------------|
| filter | forward and backward, no delay | causal biquads, small delay |
| threshold | from the whole recording | adapts beat by beat, 2 s warm-up |
| bad intervals | repaired using past and future | skipped using past values only |
| HRV | computed from the full list | running sums (Welford's method) |

**Why:** a microcontroller has little RAM and cannot look into the future. Running sums give mean,
SDNN, RMSSD and pNN50 without storing the intervals. LF and HF are **not** in the C version: they
need a window of past intervals and a spectrum, which costs more memory.

![Streaming detector](figures/day7_streaming.png)

Results from `python demo.py`, **real data** (MIT-BIH record 100, 30 min):

- 2269 of 2273 beats found, no false ones. 3 of the 4 missed beats are in the 2 s warm-up.
- The beat position is on average 9.0 ms later than the annotation (std 1.5 ms, largest 50 ms).
  A nearly constant delay cancels out in the intervals between beats.
- A beat is reported about 228 ms after it happens (median; largest 244 ms).

| HRV over the whole record | Mean HR | SDNN (ms) | RMSSD (ms) | pNN50 (%) |
|---------------------------|---------|-----------|------------|-----------|
| NN-only reference (annotations) | 75.5 | 36.0 | 27.5 | 5.3 |
| offline, no repair | 75.5 | 49.1 | 63.9 | 9.8 |
| offline + Day 4 repair | 75.5 | 37.2 | 32.8 | 6.6 |
| streaming C (skips 47 of 2268 intervals) | 75.4 | 38.5 | 31.7 | 6.4 |

Skipping is much better than doing nothing, but RMSSD is still 4.2 ms above the reference.

**Synthetic data** (10 recordings of 5 min per noise level, R wave height = 1):

| Noise (std) | Missed | False | Largest RMSSD error: streaming | offline |
|-------------|--------|-------|--------------------------------|---------|
| 0.05 | 0 | 0 | 0.1 ms | 0.0 ms |
| 0.10 | 0 | 0 | 0.4 ms | 0.1 ms |
| 0.15 | 0 | 0 | 0.7 ms | 0.5 ms |
| 0.20 | 0 | 25 | 1.1 ms | 0.5 ms |
| 0.30 | 22 | 2597 | 46.5 ms | 115.1 ms |

(3477 beats per level, counted after the warm-up.) At 0.30 noise both versions are unusable.

**Limits:** it was run on a PC, **not yet on a microcontroller**, so speed and power are unknown.
It assumes the R wave points upward (a reversed electrode needs the signal inverted). It has no
signal-quality check, so it still prints numbers for pure noise. The first 2 s are lost, and if the
rhythm changed suddenly and stayed changed, a few intervals would be skipped before the median
follows. Constants were not tuned on real data.

## Week 1 report
**Goal:** measure heart rate variability from a single-lead ECG and see what it can, and cannot,
say about stress.

**Built:** synthetic ECG generator, R-peak detector, time and frequency-domain HRV, beat repair,
a check against a public annotated recording, a rest vs. stress classifier and a streaming C
version.

**Learned:**
1. On the real record, detection was easy (all beats found offline) but HRV was still wrong:
   premature beats made RMSSD 1.7 to 2.9 times too high in 5-minute windows (Day 5).
2. LF/HF is not a simple stress meter: slow breathing alone can move power into LF (Day 3).
3. In the simulation, comparing each person with their own rest helped the classifier (Day 6).

**Not shown:** that stress can be detected in real people (the Day 6 data is synthetic), that the
detector works on noisy wearable signals or on other patients (one real record only), or that the
code is fast enough on a real device.

**Next steps for this project:** test on a labelled stress dataset, add a signal-quality check,
run the C code on a microcontroller and measure time per sample and power.
