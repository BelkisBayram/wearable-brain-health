# Week 01: ECG, heart rate variability and stress

The autonomic nervous system, regulated by the brain, changes the time between heartbeats.
This project measures that variability (HRV) from a single-lead ECG.

## Plan
- [x] Day 1: synthetic ECG and R-peak detection
- [ ] Day 2: time-domain HRV (SDNN, RMSSD, pNN50)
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
