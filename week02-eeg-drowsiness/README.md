# Week 02: EEG band power and drowsiness

The brain's electrical activity (EEG) has rhythms that change with its state. This project
measures them from a single channel, as a small wearable headband would, and asks what they can
and cannot say about drowsiness.

## Plan
- [x] Day 1: synthetic EEG and frequency band power
- [ ] Day 2: filtering (band-pass, 50 Hz mains) and sliding windows
- [ ] Day 3: blink and muscle artifact detection
- [ ] Day 4: features over time (relative power, theta/alpha and related ratios)
- [ ] Day 5: check on a public recording (if one can be downloaded)
- [ ] Day 6: eyes-closed or drowsiness classifier, tested on unseen people
- [ ] Day 7: embedded-friendly C version and report

## Day 1
`eeg/synthetic.py` builds a fake EEG and `eeg/bandpower.py` measures how much power it has in the
four classic bands.

| Band | Range (Hz) | Often linked with |
|------|------------|-------------------|
| delta | 0.5 to 4 | deep sleep |
| theta | 4 to 8 | drowsiness, light sleep |
| alpha | 8 to 13 | relaxed wakefulness, stronger with eyes closed (mostly at the back of the head) |
| beta | 13 to 30 | alertness, active thinking; also picks up muscle noise |

**How:** Welch's method cuts the signal into 4 s overlapping windows, computes the spectrum of each
and averages them. The area under the spectrum inside a band is its power. **Absolute** power is in
µV²; **relative** power is that band's share of the 0.5 to 30 Hz total.

**Why relative power:** absolute values depend on the electrode, skin contact and skull. If the
whole signal is scaled, absolute power changes but the shares stay the same.

**The data is synthetic:** 1/f background noise plus noise limited to 8.5 to 11.5 Hz as "alpha".
The two alpha sizes (3 and 9 µV RMS) are my own choice to mimic eyes open and eyes closed.

```bash
pip install -r requirements.txt
python demo.py
pytest
```

![Band power](figures/day1_bandpower.png)

(The two plotted signals use the same random seed, so only their alpha part differs.)

Results from `python demo.py` (**synthetic data**, 20 recordings of 60 s per condition, mean and
range):

| Condition | Alpha power (µV²) | Relative alpha (%) |
|-----------|-------------------|--------------------|
| eyes open (simulated) | 14.6 (13.2 to 16.3) | 25.9 (24.0 to 28.6) |
| eyes closed (simulated) | 86.8 (82.5 to 91.0) | 67.5 (65.9 to 69.1) |

Halving the amplitude of one recording took alpha power from 85.6 to 21.4 µV² (a quarter), while
relative alpha stayed at 66.5%.

The tests use pure sine waves, where the right answer is known: a sine of amplitude A has power
A²/2 and must appear only in its own band.

**Limits:** the clear separation is built into the simulation, so it says nothing about real
people. Real alpha differs a lot between people and some show very little. Relative power also has
a catch: if one band rises, the other shares fall even when their power did not change.
