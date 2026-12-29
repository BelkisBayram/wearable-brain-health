# Week 03: PPG heart rate on the wrist

Most smartwatches and fitness bands measure the pulse with **PPG** (photoplethysmography): a green
LED shines into the skin and a sensor measures how much light comes back. Each heartbeat pushes
blood into the wrist, more light is absorbed, and the signal dips and rises with the pulse. This
project builds a heart-rate estimator from that signal and asks when it breaks, the main enemy
being arm movement.

## Plan
- [x] Day 1: synthetic PPG, pulse peak detection, heart rate
- [x] Day 2: heart rate from the spectrum, and why it handles noise better than counting peaks
- [ ] Day 3: motion artifacts from a simulated accelerometer, and how much they hurt
- [ ] Day 4: motion-compensated heart rate (using the accelerometer as a reference)
- [ ] Day 5: check on a public recording (or a labelled synthetic stand-in if the download is blocked)
- [ ] Day 6: pulse rate variability from PPG compared with ECG HRV (Week 01)
- [ ] Day 7: embedded-friendly C version and report

## Day 1
`ppg/synthetic.py` builds a fake PPG and `ppg/peaks.py` finds the pulse peaks and turns them into
beats per minute.

- **The synthetic pulse:** each beat is a rounded systolic peak (height 1) followed by a smaller
  bump (0.35), the **dicrotic wave** that follows a notch in a real pulse. Heart rate can be fixed
  or change over time, with 3 % random beat-to-beat variation. A slow 0.25 Hz movement (like
  breathing) and white noise are added.
- **Peak detection:** band-pass 0.5 to 8 Hz (zero phase, so peaks do not move). This removes the slow
  movement. Then take local maxima that are at least 0.3 s apart (nothing beats faster than 200 per
  minute) and stand out by at least 30 % of the signal's typical height.
- **Heart rate:** 60 / (time between peaks). The **median** of these values is reported, because a
  single missed beat makes one value half as big and the median ignores it.
- **Sub-sample peak position:** at 64 Hz samples are 15.6 ms apart, which is 5 % of a beat at 180 bpm.
  Rounding every peak to a sample gave about 1 bpm of error at 100 bpm and 2 to 3 bpm at 140 to 180 bpm; fitting a parabola through the
  peak and its two neighbours brought it below 0.25 bpm.

![PPG peaks](figures/day1_ppg.png)

Results from `python demo.py` (**synthetic data**: 20 recordings of 60 s per row at 64 Hz, noise sd
0.05 where the pulse peak is 1; the first and last 3 s are not scored because the zero-phase filter
is less reliable at the edges; true HR is the median of the simulated beat intervals):

| True HR (bpm) | Beats found | Extra peaks | Mean HR error (bpm) | Worst (bpm) |
|---|---|---|---|---|
| 45 | 815 of 816 | 4 | 0.10 | 0.21 |
| 60 | 1082 of 1082 | 0 | 0.11 | 0.27 |
| 80 | 1441 of 1441 | 0 | 0.13 | 0.46 |
| 100 | 1799 of 1799 | 0 | 0.10 | 0.32 |
| 140 | 2515 of 2515 | 1 | 0.18 | 0.66 |
| 180 | 3243 of 3243 | 0 | 0.23 | 0.70 |

Same thing at 70 bpm with more noise (20 recordings, 1254 beats each row):

| Noise sd | Beats missed | Extra peaks | Mean HR error (bpm) | Worst (bpm) |
|---|---|---|---|---|
| 0.05 | 0 | 1 | 0.12 | 0.33 |
| 0.20 | 0 | 214 | 1.73 | 3.58 |
| 0.40 | 9 | 566 | 42.43 | 54.44 |
| 0.80 | 155 | 930 | 55.44 | 60.08 |
| 1.20 | 312 | 1160 | 56.82 | 64.22 |

**What goes wrong, and why.** The extra peaks are not random. For noise 0.2, the extra peaks fall at
0.34 to 0.46 of a beat after a true beat (median 0.39): they are the dicrotic bump, which noise lifts
into a separate peak. Once most beats have two peaks, the intervals alternate between about 0.39 and 0.61 of a beat,
which for a true 70 bpm means values near 180 and 115 bpm, and the median lands on one of them. The
mean error jumps from 1.7 to 42 bpm between noise 0.2 and 0.4. Day 2 uses the
spectrum, which looks at the repeating rhythm instead of single peaks.

Tests (25 in total on Day 1): the synthetic maximum is at the true beat; its height and dicrotic bump are as
designed; the number of beats matches the rate, also when the rate changes over time; every beat
is found from 45 to 180 bpm; heart rate error is below 1 bpm; peaks are placed more precisely than
one sample (at 32 Hz); a baseline movement 3 times larger than the pulse creates no peaks; scale and
offset of the signal do not matter; a flat signal gives no peaks; peaks closer than 0.3 s count
once; a missed beat gives one half-rate value but leaves the median alone; bad arguments raise errors.

```bash
pip install -r requirements.txt
python demo.py
pytest
```

## Day 2
`ppg/spectrum.py` estimates heart rate from the **spectrum** instead of counting peaks.

- **Idea:** a heartbeat repeats, so the signal has a strong frequency at the heart rate (1.2 Hz = 72
  bpm). The Fourier transform shows how much of each frequency is present; the strongest line in
  the 40 to 200 bpm range is the heart rate. Noise spreads over all frequencies, while the pulse
  stacks up in one place, so the line stays visible when single peaks are hidden.
- **Windows:** 8 s windows every 2 s, so the estimate follows a changing heart rate. Each window has
  its mean removed, a Hann window (smooth edges) and zero padding (finer frequency grid); the peak is
  refined with a parabola.
- **A trap I hit:** a pulse is not a sine, so there is also a line at **twice** the rate (the
  2nd harmonic, left plot), and with noise it sometimes wins and the answer is 2x too big. Fix:
  score each candidate rate f by the power at f **plus** the power at 2f. The true rate has both; its
  harmonic has nothing at 4f.

![Spectrum heart rate](figures/day2_spectrum.png)

Results from `python demo_day2.py` (**synthetic data**: 20 recordings of 60 s at 64 Hz per row,
8 s windows, pulse peak height 1; only windows inside 3 s to 57 s are scored; truth is the mean
simulated beat interval in the window; each cell is mean |HR error| in bpm, with the share of windows
off by more than 5 bpm in brackets):

| True HR | Noise sd | Counting peaks | Plain spectrum peak | Spectrum + harmonic |
|---|---|---|---|---|
| 70 | 0.05 | 0.35 (0 %) | 0.39 (0 %) | 0.40 (0 %) |
| 70 | 0.40 | 38.88 (86 %) | 10.87 (15 %) | 0.47 (0 %) |
| 70 | 1.20 | 56.65 (100 %) | 31.17 (46 %) | 13.43 (22 %) |
| 100 | 0.40 | 1.31 (2 %) | 12.87 (12 %) | 0.56 (0 %) |
| 140 | 0.40 | 1.09 (0 %) | 0.78 (0 %) | 0.70 (0 %) |
| 180 | 0.40 | 1.55 (2 %) | 0.83 (0 %) | 0.75 (0 %) |
| 180 | 1.20 | 35.22 (98 %) | 23.00 (31 %) | 17.20 (23 %) |

(The script prints all 15 combinations, 45 to 180 bpm at noise 0.05, 0.4 and 1.2.) HR 70 as noise
grows: 0.05, 0.2, 0.4, 0.8, 1.2 give 0.40, 0.42, 0.47, 0.96, 13.43 bpm for spectrum + harmonic, against
0.35, 6.60, 38.88, 54.87, 56.65 for counting peaks.

**Honest reading.**
- With clean signal all three are equal. The floor of about 0.4 bpm is higher than on Day 1 (0.1)
  because the truth is now an 8 s average and the simulated beats vary by 3 %, not because the
  methods got worse.
- The plain spectrum is **not** always better: at 100 bpm and noise 0.4 it is much worse than counting
  peaks (12.87 vs 1.31), because of the harmonic mistake. The harmonic rule fixes it.
- At noise 1.2 (noise bigger than the pulse) everything fails; spectrum + harmonic still has about 20 % of windows
  off by more than 5 bpm. The right plot shows it tracking a rise from 60 to 150 bpm with a small lag.
- The harmonic rule was added after I saw the plain spectrum fail on these same synthetic signals,
  so the numbers are partly tuned to this simulation. Real recordings will tell on Day 5.

Tests (38 in total, 13 new): a pure sine is found within 0.3 bpm; clean PPG from 45 to 180 bpm
within 1 bpm; offset and scale do not matter; the harmonic rule picks 80 where the plain peak picks a
stronger 160; the spectrum has less than a tenth of the peak-counting error at noise 0.4; a rising
rate is tracked within 5 bpm; window count and times; a flat signal gives nan; bad arguments raise errors.

```bash
python demo_day2.py
```

**Limits:** everything is simulated with simple Gaussian shapes, one shape for all beats, and white
noise. Real PPG changes shape with skin, pressure, temperature and age, and real noise is not white.
The biggest real problem, arm movement, is not simulated yet (Day 3). The 0.3 prominence factor and
the 0.5 to 8 Hz band were chosen by me, not tuned on real recordings.
