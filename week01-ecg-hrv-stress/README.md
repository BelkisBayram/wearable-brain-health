# Week 01: ECG, heart rate variability and stress

The autonomic nervous system, regulated by the brain, changes the time between heartbeats.
This project measures that variability (HRV) from a single-lead ECG.

## Plan
- [x] Day 1: synthetic ECG and R-peak detection
- [x] Day 2: time-domain HRV (SDNN, RMSSD, pNN50)
- [ ] Day 3: frequency-domain HRV (LF, HF)
- [ ] Day 4: artifact and ectopic beat handling
- [ ] Day 5: validation on a public recording
- [ ] Day 6: rest vs. stress classifier
- [ ] Day 7: embedded-friendly streaming version and report

## Day 1
`hrv/ecg.py` generates a synthetic ECG with known beat times (plus noise and baseline
wander) and detects R peaks with a Pan-Tompkins-style pipeline. All results so far are
on **synthetic data**.

```bash
pip install -r requirements.txt
python demo.py
pytest
```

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
