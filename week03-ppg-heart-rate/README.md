# Week 03: PPG heart rate on the wrist

Most smartwatches and fitness bands measure the pulse with **PPG** (photoplethysmography): a green
LED shines into the skin and a sensor measures how much light comes back. Each heartbeat pushes
blood into the wrist, more light is absorbed, and the signal dips and rises with the pulse. This
project builds a heart-rate estimator from that signal and asks when it breaks, the main enemy
being arm movement.

## Plan
- [x] Day 1: synthetic PPG, pulse peak detection, heart rate
- [x] Day 2: heart rate from the spectrum, and why it handles noise better than counting peaks
- [x] Day 3: motion artifacts from a simulated accelerometer, and how much they hurt
- [x] Day 4: motion-compensated heart rate (using the accelerometer as a reference)
- [x] Day 5: check on a public recording (or a labelled synthetic stand-in if the download is blocked)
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

## Day 3
`ppg/motion.py` simulates arm movement: a 3-axis **accelerometer** and the **motion artifact** it
leaves in the PPG. Then `demo_day3.py` measures how much that hurts the two estimators from Days 1 and 2.

- **Motion model (my assumption):** a walker or runner has a step rate (1.5 to 2.5 steps per second here). The arm
  swings once per two steps, so the accelerometer shows three lines: arm swing (half the step rate), the steps
  themselves, and twice the step rate. The step rate drifts slowly, like a real one.
- **How it gets into the PPG (my assumption):** the sensor moves against the skin, so the light signal gets
  a fixed mix of the three axes added. Its size is given as **strength** = artifact rms / pulse rms, so 1 means
  the motion is as large as the pulse.
- **The key fact:** motion is also *periodic*, so it makes strong lines in the spectrum. The spectrum
  method does not see "noise", it sees a second rhythm, and if that rhythm is stronger than the pulse it
  picks the wrong one (middle plot: the tallest line is a motion line, not the 100 bpm heart rate).

![Motion artifact](figures/day3_motion.png)

Results from `python demo_day3.py` (**synthetic data**: 20 recordings of 60 s at 64 Hz for each of 3 step rates,
1.5, 2.0 and 2.5 per second, so 60 recordings per row; white noise sd 0.05; 8 s windows scored between 3 s and 57 s; cell =
mean |HR error| in bpm, share of windows off by more than 5 bpm in brackets). "On motion" is the share of
windows whose true HR is at least 8 bpm away from every motion line and where the estimate is wrong *and* within 3 bpm of a
motion line, i.e. the estimator followed the arm instead of the heart:

| True HR | Motion strength | Counting peaks | Spectrum + harmonic | On motion |
|---|---|---|---|---|
| 70 | 0 | 0.35 (0 %) | 0.40 (0 %) | 0 % |
| 70 | 0.5 | 8.74 (20 %) | 0.57 (0 %) | 0 % |
| 70 | 1 | 14.10 (34 %) | 16.09 (79 %) | 100 % |
| 100 | 0.5 | 0.62 (0 %) | 0.70 (0 %) | 0 % |
| 100 | 1 | 5.89 (20 %) | 37.87 (98 %) | 100 % |
| 100 | 2 | 26.69 (86 %) | 38.06 (98 %) | 100 % |
| 140 | 0.5 | 0.61 (0 %) | 1.81 (2 %) | 0 % |
| 140 | 1 | 11.58 (42 %) | 74.58 (99 %) | 100 % |
| 140 | 4 | 62.44 (97 %) | 74.60 (99 %) | 100 % |

(The script prints all 18 combinations: strengths 0, 0.25, 0.5, 1, 2, 4 at 70, 100 and 140 bpm.)

**Honest reading.**
- Up to strength 0.5 the spectrum is fine (0.57 to 1.81 bpm). Counting peaks is fine at 100 and 140 bpm but
  already suffers at 70 bpm (2.79 bpm at strength 0.25, 8.74 at 0.5). At strength 1 the spectrum falls off a cliff:
  from under 2 bpm to tens of bpm within one step of the sweep.
- Under strong motion the spectrum is **not** more robust than counting peaks. At strength 1 it is much worse at
  100 and 140 bpm (37.9 vs 5.9 and 74.6 vs 11.6) and about the same at 70 bpm (16.1 vs 14.1); it wins only
  below that, at 70 bpm. Day 2's advantage was against *white* noise; motion is not white.
- Once it fails, it fails onto a motion line: from strength 1 upward, every counted window ended up wrong and on a
  motion line. Without a second sensor this cannot be told apart from a real heart rate. That is why
  the accelerometer is needed (Day 4).
- The "100 %" is partly a property of this simulation: with only 3 clean motion lines and strong artifacts, it is easy for one of them to be the tallest line. The windows near a motion line are left out of that column (in the table the counts are 827 of 1380 windows at HR 70, 1192 at HR 100 and 1134 at HR 140) because there a right answer cannot be told from a wrong one.
- Strengths of 1 or more are my choice of scale; I have no measurement of how large real wrist motion
  artifacts are relative to the pulse, and real coupling is not a fixed linear mix.

Tests (50 in total, 12 new): accelerometer shape and unit scale; arm swing is half the step rate and is
the dominant line; same seed gives the same signal; drift moves the lines; strength 0 changes nothing;
artifact rms equals the requested share of the PPG (3 strengths); the artifact is exactly a linear mix of
the axes; weak motion changes the spectrum estimate by under 2 bpm; strong motion moves it onto a motion
line; bad arguments raise errors.

```bash
python demo_day3.py
```

**Limits:** one fixed linear coupling, three clean motion lines, a single walker/runner pattern and white noise
on top. Real artifacts also come from changing contact pressure and ambient light, and are not a fixed mix of acceleration.

## Day 4
`ppg/compensate.py` uses the accelerometer as a **reference** to cancel motion before the Day 2 spectrum step.

- **Idea:** the accelerometer feels the arm move but not the pulse. Whatever part of the PPG can be
  predicted from the three accelerometer axes is motion; what is left is (mostly) pulse. Per 8 s window
  I fit `PPG ~ a1*x + a2*y + a3*z + constant` by least squares, subtract the motion part, and run the
  spectrum + harmonic estimator on the residual.
- **Lags:** the real sensor may react to movement a little late. "comp. + lags" also uses the axes
  delayed by 0, 3, 6 and 9 samples (0 to 0.14 s) as extra regressors.
- **Why the linear columns do not change with strength:** in the Day 3 simulation the artifact is
  *exactly* a linear mix of the axes, so least squares removes it perfectly at any size, and what
  remains is the same for every strength. That column shows the best case of this method, not what
  a real watch would get.
- **Harder coupling (also my invention):** each axis is delayed by 0.1 s (6 samples) and squashed with
  tanh (saturation) before it enters the PPG, so a plain linear fit can no longer match it.

![Motion compensation](figures/day4_compensated.png)

Results from `python demo_day4.py` (**synthetic data**: 20 recordings of 60 s at 64 Hz for each of
3 step rates, 1.5, 2.0 and 2.5 per second, so 1380 scored windows per row; noise sd 0.05; 8 s windows;
cell = mean |HR error| in bpm, share of windows off by more than 5 bpm in brackets):

| Coupling | True HR | Strength | Counting peaks | Spectrum | Compensated | Comp. + lags |
|---|---|---|---|---|---|---|
| linear | 70 | 1 | 14.10 (34 %) | 16.09 (79 %) | 1.48 (2 %) | 1.91 (4 %) |
| linear | 100 | 1 | 5.89 (20 %) | 37.87 (98 %) | 0.56 (0 %) | 1.01 (1 %) |
| linear | 100 | 4 | 31.98 (93 %) | 38.60 (99 %) | 0.56 (0 %) | 1.01 (1 %) |
| linear | 140 | 2 | 53.44 (93 %) | 74.71 (99 %) | 0.65 (0 %) | 0.72 (0 %) |
| harder | 100 | 1 | 4.90 (18 %) | 38.62 (98 %) | 5.90 (17 %) | 1.05 (1 %) |
| harder | 100 | 2 | 26.46 (85 %) | 38.90 (98 %) | 21.73 (61 %) | 1.24 (1 %) |
| harder | 100 | 4 | 31.51 (94 %) | 39.46 (99 %) | 30.84 (96 %) | 8.74 (19 %) |
| harder | 140 | 4 | 58.90 (96 %) | 77.30 (100 %) | 44.35 (95 %) | 5.62 (18 %) |

(The script prints all 24 combinations: HR 70, 100, 140 at strengths 0.5, 1, 2, 4 for both couplings.)

**The worst case: the heart rate sits on a motion line.** Step rate 2.0 per second, linear coupling,
strength 1, 460 windows per row (the step rate drifts about 5 %, so a window only partly sits on the line):

| True HR | Counting peaks | Spectrum | Compensated | Comp. + lags |
|---|---|---|---|---|
| 60 (= arm swing line) | 20.80 (37 %) | 3.51 (8 %) | 8.38 (15 %) | 16.82 (34 %) |
| 120 (= step line) | 10.33 (23 %) | 54.28 (94 %) | 1.05 (1 %) | 8.28 (14 %) |
| 90 (control, off the lines) | 8.00 (27 %) | 30.30 (100 %) | 0.46 (0 %) | 0.47 (0 %) |

**Honest reading.**
- In the easy case the accelerometer fixes what Day 3 broke: from 38 to 0.56 bpm at HR 100 and
  from 75 to 0.65 bpm at HR 140. Without it, neither Day 1 nor Day 2 method got below 5 bpm at strength 1 or more in the linear case.
- It is not free. With weak motion (strength 0.5) at 70 bpm compensation is *worse* than the plain
  spectrum (1.48 vs 0.57 bpm): the fit also removes a little pulse by chance, and more regressors
  remove more.
- When the heart rate is close to a motion frequency, the fit cannot tell pulse from motion and eats the pulse:
  at HR 60 (on the arm-swing line) it is worse than the plain spectrum (8.4 vs 3.5 bpm), and
  adding lags makes it worse still (16.8). The plain spectrum does well there only because
  it stays on the 60 bpm line, which here happens to be the heart rate too; the same method fails at 120.
- With a harder coupling, the plain linear fit breaks as motion grows (21.7 bpm at strength 2). Adding lags
  repairs it (1.24 bpm), but I picked the lag set (0 to 0.14 s) knowing the true delay was 0.1 s, so
  this is partly tuned to my simulation. At strength 4, even with lags, about 1 window in 5 is wrong.
- Strengths of 1 or more are my choice of scale, as on Day 3. Real recordings (Day 5) may behave quite differently.

Tests (56 in total, 6 new): a linear artifact is removed to within 15 % of the pulse's own size; with no motion
almost nothing is removed; the output has zero mean; where the plain spectrum is off by more than 20 bpm
the compensated median error is below 2 bpm; a delayed artifact is removed better with lags; bad arguments raise errors.

```bash
python demo_day4.py   # takes about 30 s
```

**Limits:** the accelerometer here is noise-free and its three axes carry the same three lines as the artifact, which is
the best case for a regression. Real accelerometers are noisy, and real artifacts also come from contact pressure
and light leaking in, which no accelerometer sees.

## Day 5
First test on **real data**. `ppg/bidmc.py` reads the public **BIDMC PPG and Respiration dataset** from
PhysioNet (Pimentel et al., IEEE TBME 2016): 8-minute recordings of hospital patients with a fingertip PPG
(125 Hz) and the heart rate the bedside monitor computed from the **ECG** once per second. `check_public.py`
downloads the first 10 recordings (about 30 MB, kept in `data_bidmc/`, not committed), cuts each into 8 s
windows every 2 s and compares the Day 1 and Day 2 estimators with the ECG heart rate averaged over the same window.
Windows where the monitor had a lost reading are skipped. The download worked this time, so nothing here is synthetic.

- **Why this reference:** the ECG is the standard way to get heart rate, so PPG is judged against it, not against itself.
- **A bug I hit:** the time column is rounded to 1 ms, so the median step between samples gave 100 Hz instead of 125 Hz
  and every estimate was about 20 bpm off. The rate is now (samples - 1) / total time; a test covers it.
- **What this dataset cannot tell:** there is **no accelerometer** and the patients are lying in bed, so it says nothing about
  motion (Days 3 and 4). It only tests the clean-signal part.

![Real PPG vs ECG](figures/day5_public.png)

Results from `python check_public.py` (**real data**: BIDMC recordings 01 to 10, 2370 windows of 8 s, reference heart rate
75 to 102 bpm; cell = mean |HR error| in bpm over windows with an estimate, share of windows off by more than 5 bpm or
without an estimate in brackets):

| Method | Mean error | Median error | Off by > 5 bpm |
|---|---|---|---|
| Counting peaks (Day 1) | 0.64 | 0.37 | 1.5 % |
| Spectrum, no harmonic rule | 1.13 | 0.38 | 1.9 % |
| Spectrum + harmonic rule (Day 2) | 1.98 | 0.39 | 3.8 % |

(Peak counting gave no estimate in 0.4 % of windows because fewer than 3 peaks were found; the script prints each recording.)

**Honest reading.**
- On clean real PPG all three are good: the median error is about 0.4 bpm, which is the same size as on the synthetic data.
- The Day 2 ranking **does not carry over**. The harmonic rule, which I added because it helped on my synthetic signals,
  is the **worst** here. Of its 89 windows off by more than 5 bpm, 69 (78 %) are at about **half** the true rate (0.41 to 0.52 of it) -
  the mirror image of the 2x mistake it was made to fix. In recording 10 it drops to about 40 bpm again and again.
  My guess, not tested: the scoring counts power at f and 2f, and a real pulse has a weak 2nd harmonic, so half the rate
  (whose 2nd harmonic is the real rate) can score higher. Exactly the risk I wrote on Day 2: the rule was tuned on the simulation.
- Not fixed today: changing the rule after seeing these 10 recordings would tune it to them again. A fair fix needs separate recordings
  for tuning and for testing.
- Counting peaks works best here, but only because these signals are clean; on Day 1 it failed once noise grew.
- Only 10 patients, one fingertip sensor, resting heart rates between 75 and 102 bpm: I cannot say anything about exercise, wrists or sleep.

Tests (61 in total, 5 new): the sampling rate is right with times rounded to 1 ms; the PLETH and HR columns are picked;
the reference is the window mean; a lost monitor reading or an empty window gives nan; a bad file layout raises an error.

```bash
python check_public.py   # downloads 10 recordings once, then takes about 3 s
```

**Limits:** ICU fingertip PPG is not wrist PPG; the reference is the monitor's own ECG heart rate, rounded to whole bpm and
smoothed by the monitor, so the errors below about 0.5 bpm are not meaningful.
