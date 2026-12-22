# Week 02: EEG band power and drowsiness

The brain's electrical activity (EEG) has rhythms that change with its state. This project
measures them from a single channel, as a small wearable headband would, and asks what they can
and cannot say about drowsiness.

## Plan
- [x] Day 1: synthetic EEG and frequency band power
- [x] Day 2: filtering (band-pass, 50 Hz mains) and sliding windows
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

## Day 2
Raw EEG from a wearable is never clean. `eeg/filtering.py` removes the two most common problems
before any band power is measured, and cuts the signal into sliding windows.

- **Slow drift** (sweat, electrode movement): a 0.5 to 40 Hz Butterworth band-pass removes it.
  Left in, it lands in the delta band and looks like deep-sleep activity.
- **Mains hum** (50 Hz in Turkey): a narrow notch filter removes it.
- **Sliding windows:** 8 s windows moving 1 s at a time give one band-power value per second,
  so we can see how the brain state changes over time instead of one number per recording.
  Windows must be at least 4 s because the Welch method from Day 1 uses 4 s segments.

**Zero phase:** the filters run forwards and then backwards, so the signal is not shifted in time.
This only works offline. A live device can only run forwards, which delays the signal a little.
Edges of a filtered recording are less reliable, so the tests ignore the first and last 3 s.

![Filtering](figures/day2_filtering.png)

Results from `python demo.py` (**synthetic data**: eyes-closed EEG from Day 1 plus drift of
60 µV at 0.2 Hz and hum of 20 µV at 50 Hz, both my own choice; 20 recordings of 60 s, mean):

| Signal | Delta power (µV²) | Relative alpha (%) | RMS (µV) | Power at 49 to 51 Hz (µV²) |
|--------|-------------------|--------------------|----------|-----------------------------|
| true, no artifacts | 24.0 | 67.5 | 12.1 | 0.53 |
| dirty | 175.7 | 31.0 | 46.6 | 200.35 |
| cleaned | 22.4 | 68.4 | 11.4 | 0.00 |

The drift made delta power about 7 times too large and cut relative alpha from 67.5% to 31.0%.
Cleaning brings both back close to the truth. It is not exact: the band-pass also removes the
true signal's content below 0.5 Hz and above 40 Hz, so cleaned RMS (11.4) is slightly below the
true one (12.1).

Sliding windows on a 60 s synthetic recording (30 s eyes open, then 30 s eyes closed, simulated):
relative alpha is 27.6% then 64.8% for the true signal, but 7.7% then 28.5% when drift and hum
are left in. Both curves show the change, yet only the cleaned one has the right levels. The
jump appears at a window centre of 28 to 29 s, a little before 30 s, because a window that is
only partly eyes-closed already contains a lot of alpha. The window length sets how sharply a
change can be seen.

Tests (20 in total, 10 new today) check on pure sine waves that the band-pass keeps 10 Hz and
blocks 0.1, 50 and 80 Hz, that the notch removes 50 Hz without touching 10, 30 or 40 Hz, that
the window count and contents are right, and that bad arguments raise errors.

**Limits:** 50 Hz notch assumes the hum frequency is steady; real hum can wander slightly and
has harmonics (100 Hz) that this sampling rate (250 Hz) can still see. The drift here is a clean
sine; real drift is irregular. All numbers come from simulated data.
