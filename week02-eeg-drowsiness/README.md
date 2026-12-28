# Week 02: EEG band power and drowsiness

The brain's electrical activity (EEG) has rhythms that change with its state. This project
measures them from a single channel, as a small wearable headband would, and asks what they can
and cannot say about drowsiness.

## Plan
- [x] Day 1: synthetic EEG and frequency band power
- [x] Day 2: filtering (band-pass, 50 Hz mains) and sliding windows
- [x] Day 3: blink and muscle artifact detection
- [x] Day 4: features over time (relative power, theta/alpha and related ratios)
- [x] Day 5: check on a public recording (download blocked here, so a labelled synthetic stand-in)
- [x] Day 6: alert vs drowsy classifier, tested on unseen people
- [x] Day 7: embedded-friendly C version and report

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

## Day 3
Even after filtering, two things still ruin a window: **eye blinks** and **muscle activity**.
`eeg/artifacts.py` finds both, and `clean_window_flags` marks which sliding windows to skip.

- **Blinks** are big (here 120 µV, several times the EEG), slow, positive bumps on a forehead
  electrode. The detector keeps 0.5 to 8 Hz and reports peaks above 6 "robust standard
  deviations". Robust means it uses the median and MAD, so the blinks themselves do not inflate
  the threshold. Peaks less than 1 s apart count once.
- **Muscle** (jaw, forehead) is fast, noisy activity at 30 to 100 Hz. The detector notches out
  50 Hz, keeps 30 to 100 Hz, measures its RMS in 1 s windows and flags windows far above the
  recording's median. It needs muscle to be present in under half of the windows.
- **Rejecting:** a blink removes +/- 0.4 s around it, a flagged muscle window is removed. Any
  8 s sliding window touching a removed sample is skipped.

Note why this uses the notch-only signal and not `clean()`: the 40 Hz low-pass of Day 2 would
throw away most of the muscle evidence.

![Artifacts](figures/day3_artifacts.png)

Results from `python demo.py` (**synthetic data**: eyes-closed EEG from Day 1, blinks and muscle
bursts added by me; 20 recordings of 60 s, two 2 s muscle bursts each; blink size, burst size
and blink rates are my own choices):

| Blinks per minute | Blinks found | Blink false alarms | Muscle windows found | Rel. alpha error, all windows (points) | Windows kept |
|---|---|---|---|---|---|
| 3 | 60 of 60 | 1 | 80 of 80 | 13.5 | 42 % |
| 6 | 120 of 120 | 1 | 80 of 80 | 23.0 | 23 % |
| 15 | 299 of 300 | 0 | 80 of 80 | 43.3 | 3 % |

Without any rejection, blinks and muscle shift relative alpha by 13 to 43 percentage points
(mean per 8 s window), far more than the eyes-open versus eyes-closed difference (about 40
points) we want to measure. In the windows that are kept the error is 0.00. That is expected
here: they contain nothing but the true signal, so it shows the detector leaves no artifact
behind in the simulation, not that real data would be this clean.

**The price is data.** At a normal-looking 15 blinks per minute, a blink lands in almost every 8 s
window and only 3 % survive. Rejection works for rare artifacts; with frequent ones you need
shorter windows, or to remove just the blink and repair the signal (for example with ICA or
regression, which need more than one channel).

Muscle detection depends on size (6 blinks per minute, 80 true burst windows, 0 false alarms):

| Burst size (µV RMS) | 2 | 4 | 8 | 15 |
|---|---|---|---|---|
| Windows found | 0 | 0 | 77 | 80 |

Bursts that are small compared with the 1/f background in the 30 to 100 Hz range are invisible to
this detector, so they also stay in the data.

Tests (38 in total, 18 new today) check: the blink bump has the requested time and height;
every blink in a recording is found within 0.15 s; clean EEG gives no blink and no muscle alarm
for 5 different seeds; two blinks 0.4 s apart count once; a muscle burst flags only its own
windows; the mask and window rejection give the expected windows on a hand-made case; bad
arguments raise errors.

**Limits:** all blinks look the same here and the electrode is assumed frontal, whereas real
blinks differ in size and shape, can be negative on other electrodes, and eye movements and
electrode pops look different again. The thresholds (k = 6, 0.4 s margin) were not tuned on real
recordings. One false blink alarm in 120 shows the threshold is not free of mistakes. All numbers
come from simulated data.

## Day 4
Now we turn each sliding window into a few numbers (**features**) that could tell alert from
drowsy. `eeg/features.py` computes, for every 8 s window moved 1 s at a time:

- **relative power** of delta, theta, alpha and beta (their shares of the total, Day 1);
- **theta / alpha** and **(theta + alpha) / beta**: ratios often used in drowsiness work, because
  slow rhythms tend to grow and fast ones to shrink when someone gets sleepy.
- **smoothing:** a single window is noisy, so `smooth` averages the last 30 windows. It uses only
  the present and past, so a live device can do it too (Day 2 showed why that matters). It skips
  NaN, so windows rejected on Day 3 (`feature_series(..., keep=...)`) simply leave a gap.

Ratios of band powers do not change when the whole signal is scaled, so a different electrode
gain does not matter; the tests check this directly.

![Features over time](figures/day4_features.png)

Results from `python demo.py` (**synthetic data**). `synthetic_state_eeg` makes 600 s recordings:
alert until 240 s (theta 2, alpha 3, beta 5 µV RMS), a straight-line change until 360 s, then
drowsy (theta 7, alpha 2, beta 2.5). These sizes and the "drowsy" pattern are **my own
assumption**, not measured from people. The simulation's own "drowsiness level" (0 to 1) is the
reference.

Spearman correlation of each feature with that level (mean of 20 recordings):

| Feature | Raw | Smoothed (30 windows) |
|---------|-----|-----------------------|
| relative delta | -0.43 | -0.73 |
| relative theta | 0.90 | 0.92 |
| relative alpha | -0.81 | -0.88 |
| relative beta | -0.90 | -0.91 |
| theta / alpha | 0.89 | 0.92 |
| (theta + alpha) / beta | 0.90 | 0.92 |

Delta has no built-in change, so its correlation is only a side effect of the other shares
changing (the shares must add to 100%); that is the catch of relative power noted on Day 1.

- **Smoothing trades noise for delay.** In the alert part, the spread of theta / alpha falls from
  0.265 to 0.099. But the smoothed curve crosses the halfway level at 337 s instead of 308 s
  (true halfway: 300 s), so the live answer comes late.
- **Scaling:** with the amplitude multiplied by 0.3, the biggest change in any feature was
  5e-15 (rounding error).
- **People differ.** 10 simulated people with alert alpha from 1.5 to 6 µV RMS (everything else
  equal) have alert theta / alpha from 0.31 to 1.58. Dividing by each person's own first two
  minutes brings it to 0.98 to 1.13. In this simulation a single fixed threshold still works
  (alert at most 1.58, drowsy at least 2.88), only because I made the drowsy change large (theta
  3.5 times bigger). With a smaller change, or real people, the ranges would overlap, which is why a
  personal baseline is common in practice.
- **With blinks (3 per minute, 30 per recording, 10 recordings):** 300 of 300 blinks found,
  57% of windows kept. Mean error of smoothed theta / alpha against the blink-free version:
  0.263 raw, 0.235 after the Day 2 and 3 steps. Filtering the same blink-free signal and skipping
  the same windows gives 0.235 too, so the leftover is not blinks: it is the band-pass and using
  fewer windows. The gain is small because blinks are rare enough here that they hurt only a
  little in this ratio; they matter more for the single-window numbers on Day 3.

Tests (58 in total, 20 new today): known sine mixtures give theta / alpha = 4 and
(theta + alpha) / beta = 8 as the power math predicts; shares add to 1; scaling changes nothing;
window count and centre times are right; rejected windows become NaN; smoothing is causal
(changing the future leaves the past unchanged), skips NaN, and rejects bad arguments; the
simulated theta really grows over time.

**Limits:** the features follow the drowsiness because I built the simulation that way, so the
correlations show the code works, not that EEG ratios detect drowsiness in people. Real
recordings also have alpha that rises at the start of drowsiness, eyes-closed alpha, and big
differences between people. Day 5 tries a real recording.

## Day 5
Until now every number came from my own simulation. Day 5 prepares the check on a real, public
recording and says honestly what could and could not be done.

**Real data was not analysed.** The plan was PhysioNet's EEG Motor Movement/Imagery set (160 Hz,
64 channels, run 1 = 1 minute eyes open, run 2 = 1 minute eyes closed, channel Oz at the back of
the head, where alpha is strongest). The sandbox that built this project is not allowed to reach
`physionet.org`, so nothing was downloaded and **no real result exists yet**. The code for the
real path is written but has only been tested on files I created myself.

What was built:
- `eeg/edf.py`: a small reader and writer for **EDF**, the file format of most public EEG sets.
  Inside, each channel is a list of 16-bit integers; a straight line (physical and digital
  minimum and maximum from the header) turns them back into microvolts.
- `check_public.py`: tries to download subjects 1 to 10, runs 1 and 2, picks channel Oz, applies
  the Day 2 cleaning (with **60 Hz** mains, because the recordings are from the USA; this
  project's default is 50 Hz) and prints relative alpha for eyes open and closed. If the download
  fails, it runs the same steps on a synthetic stand-in. `python check_public.py` on a machine
  with internet access runs the real check.
- Day 3's artifact detectors are not used here: they assume 250 Hz, and at 160 Hz the 30 to 100 Hz
  muscle band would pass the Nyquist limit of 80 Hz.

Results from `python check_public.py` in the sandbox (**synthetic data**, not a public
recording; 20 recordings of 60 s at 160 Hz, eyes-open alpha 3 and eyes-closed alpha 9 µV RMS as
on Day 1, plus 60 Hz hum of 20 µV and 0.2 Hz drift of 60 µV; every signal was written to an EDF
file and read back):

| Condition | Relative alpha (%), mean (range) |
|-----------|----------------------------------|
| eyes open (simulated) | 25.9 (23.3 to 28.3) |
| eyes closed (simulated) | 66.8 (64.6 to 68.9) |

Eyes closed was higher in 20 of 20 pairs, and the largest rounding error from storing the signal
as 16-bit integers was 0.0076 µV, far below the EEG itself. This shows the file reading, the
60 Hz cleaning and the 160 Hz sampling rate work end to end; it says nothing about real people,
because the difference is built into the simulation.

Tests (64 in total, 6 new today): an EDF round trip keeps values within one step (0.0153 µV), a
partial last second is dropped, values beyond the range and non-EDF files raise errors, files
with different sampling rates are refused, the Oz channel is found among several, and the alpha
value after the file round trip matches the value computed directly.

**Limits:** the reader handles only plain 16-bit EDF with one sampling rate (no EDF+ time gaps).
Real eyes-closed alpha differs a lot between people; some subjects may show a small or no
increase, and that would be an honest result to report on Day 6 and 7. Day 6 will build the
classifier on the data that is actually available.

## Day 6
A classifier turns the Day 4 features into a decision: alert (0) or drowsy (1) for each 8 s window.
`eeg/classify.py` has a logistic regression written in numpy. The trained model is only 3 weights
and a bias, so a microcontroller can run it (Day 7). Inputs are the logs of theta / alpha,
(theta + alpha) / beta and relative beta.

The main question is **how to test it**. Three ways, all on the same data:
1. **Random windows (leaky):** shuffle all windows into 5 folds. Neighbouring windows overlap by
   7 s and the same person is in training and test, so the model may just recognise the person.
2. **Unseen person:** train on 19 people, test on the 20th, 20 times (leave-one-person-out). This
   is what a device sold to new users faces.
3. **Unseen person, versus own baseline:** as 2, but each person's features have the median of
   their first 120 s (assumed alert, the "calibration") subtracted, so the model sees *change from
   this person's normal*. Those 120 s are not scored.

![Classifier](figures/day6_classifier.png)

Results from `python demo_day6.py` (**synthetic data**: 20 simulated people, 360 s each, alert
until 240 s and drowsy after, windows that straddle 240 s dropped). Each person gets random EEG
sizes (theta 1.5 to 3, alpha 1.5 to 6, beta 3 to 6 µV RMS, background 6 to 10) and a random change
when drowsy (theta x1.2 to 3.5, alpha x0.5 to 1.3, beta x0.4 to 0.9). **All ranges are my own
assumptions, not measured from people.** Balanced accuracy = mean of the share of alert and of
drowsy windows that are right, so 50 % is chance:

| Test | Mean | Worst | Median | Best |
|------|------|-------|--------|------|
| random windows, raw features (leaky), 5 folds | 93.9 % | 92.0 % | 93.9 % | 95.2 % |
| unseen person, raw features | 93.0 % | 52.2 % | 99.6 % | 100 % |
| unseen person, versus own baseline | 96.1 % | 58.0 % | 99.2 % | 100 % |
| same, theta / alpha only | 87.4 % | 50.1 % | 97.9 % | 100 % |

What the numbers say, and what they do not:
- **The leak was small here.** I expected the random split to look much better than the unseen-
  person test; it did not (93.9 % against 93.0 %). Ratios of band powers already remove most
  person-to-person size differences, so the model does not need to recognise people. I will not
  claim a big leak that the data does not show. With real recordings it could be larger.
- **The mean hides who fails.** With raw features the median person is at 99.6 % but the worst is
  at 52 %, about chance. The baseline version lifts the mean to 96.1 %, mostly by helping the weak
  people (worst 58 %), and three features beat theta / alpha alone (87.4 %).
- **The failing person is the one who barely changes.** Person 0 got 58.0 %; in the simulation their
  theta grew only x1.24. Correlation between a person's accuracy and their theta growth is 0.48
  (20 people, so rough). No classifier can find a change that is too small compared with the noise.
- The per-window decision is not smoothed, and the baseline assumes the person really was alert
  during calibration. If they were already drowsy, the "change" is measured from the wrong zero.

Tests (76 in total, 12 new today): logistic regression separates far-apart blobs and reaches
the theoretical 80.7 % on two overlapping blobs (distance sqrt(3)), ignores feature scale, rejects
bad input; balanced accuracy gives "always alert" only 50 %; the baseline step removes a
constant offset exactly; window labels, dropped straddling windows and the baseline mask are
right; both test schemes run and score well on easy data; baseline windows are never scored.

**Limits:** everything is simulated with the same tool that generated the features, with one clean
alert-to-drowsy switch. Real drowsiness is gradual, comes with blinks, slow eye movements and
alpha that can rise first, and labels from real people are noisy. 20 people and one random seed
are few, so differences of one or two points are not meaningful. Day 7 puts the 3-weight model
into C and writes the week report.

## Day 7
The whole chain now runs on a microcontroller-style C program: `embedded/eeg_stream.c`. It takes one
sample at a time, uses no `malloc`, one 424-byte state struct and single-precision floats.

**The chain, and why it differs from the Python version.** Python used Welch's method, which needs
an FFT over a whole 4 s segment. A small chip would rather use filters that update on every sample:
a 0.5 Hz high-pass, then one band filter per rhythm (delta, theta, alpha, beta), each made of
second-order Butterworth sections. The squared output is summed for 1 s, and the last 8 s give one
window. From the four band powers the C code computes the same three log-features as Day 6,
subtracts the person's own average over the first 120 s (calibration), and evaluates the logistic
regression (3 weights and a bias, `embedded/eeg_model.h`) to get a probability of "drowsy".

Filters with gentle edges leak a little into the next band, so their numbers are **not** the Welch
numbers. Because of that I did not reuse the Day 6 weights: the model is trained again, on features
produced by the C code itself. Two other changes from Day 6, both so that 1 KB of memory is enough:
the calibration uses the **mean** instead of the median, and an artifact rule replaces Day 3's
detectors: if any sample is more than 70 uV from zero (after the high-pass) the second is marked bad
and the 8 windows that contain it are skipped. Muscle bursts of 10 uV RMS are far below that, so
they are **not** caught.

![Embedded detector](figures/day7_embedded.png)

Results from `python demo_day7.py` (**synthetic data**: the same 20 simulated people as Day 6,
360 s each, alert until 240 s, plus 10 new ones with another random seed; all ranges are my own
assumptions, see `eeg/people.py`). Balanced accuracy, 50 % = chance:

| Check | Result |
|-------|--------|
| C band power against scipy (double precision), 5 people x 360 s | largest relative difference 1.2e-04 |
| unseen person, C features, own baseline (20 people, leave-one-out) | mean 96.3 %, worst 53.5 %, median 99.2 %, best 100 % |
| exported model run in C on 10 **new** simulated people | mean 97.2 %, worst 77.5 %, median 99.8 %, best 100 % |
| C probability against numpy on the same features | largest difference 8.7e-07 |
| blink-free recordings (20 x 120 s) | 0 of 2220 windows wrongly rejected |
| windows containing a 120 uV blink (a blink every 20 s) | 900 of 900 rejected |
| RAM for state / model | 424 bytes / 40 bytes |
| code size, x86-64 on this PC (`-Os`), not a microcontroller | 1731 bytes |

The leave-one-out mean (96.3 %) is close to Day 6 (96.1 %), so moving to cheap filters did not cost
accuracy in this simulation. The worst person is again someone whose simulated change is small. The
10 new people are a better test of the finished program than the 20 training people, but 10 is a
small number, so a difference of a few points means nothing.

**The blink threshold was set after looking at the data.** A 120 uV blink reaches about 92 uV after
the 0.5 Hz high-pass, and the simulated EEG never goes above about 45 uV, so I chose 70. That is why
the blink numbers are perfect. Real EEG has larger swings and blinks of other sizes; this threshold
would need to be set on real recordings.

Tests (94 in total, 18 new today) cover: C against the scipy reference; a sine in each band lands
in the right band; one result per second from second 10; five sampling rates (100 to 1000 Hz); scaling
the signal leaves the features unchanged; calibration then scoring in the right seconds; the C
probability equals numpy's; a blink rejects exactly the windows that contain it; rejected windows
stay out of the baseline; a flat signal gives no NaN; bad sampling rates are refused; the state is
small; and the example program `example_main.c` (reads samples on stdin) gives the same output as the
Python wrapper. I also ran the example once under the address and undefined-behaviour sanitizers;
no problems were reported.

```bash
python demo_day7.py     # trains, rewrites embedded/eeg_model.h, prints the table, draws the figure
cc -std=c99 -O2 -Iembedded embedded/example_main.c embedded/eeg_stream.c -lm -o eeg_demo
```

**Limits:** nothing here has run on a real chip: no ARM compiler, no timing, no power measurement,
and the code size is from a PC. About 50 multiply-adds per sample at 250 Hz is small, but I did not
measure it. The C code has not seen any real EEG. A 1-channel device has no way to remove blinks,
only to skip them, and the model has never been tested on a person who is genuinely getting sleepy.

## Week 02 report
**Question:** can one EEG channel, as in a wearable headband, tell an alert from a drowsy person, and
can the answer be computed on a small chip?

**What was built:** synthetic EEG with known rhythms (Day 1), filters for drift and 50 Hz hum
(Day 2), blink and muscle detection (Day 3), band-power features over time (Day 4), an EDF reader for
public recordings (Day 5), a classifier tested on unseen people (Day 6) and a C version that needs
424 bytes of RAM (Day 7).

**What the numbers say (all synthetic):** on simulated people the pipeline separates alert from
drowsy windows with about 96 to 97 % balanced accuracy on people it has not seen, with a few people
near chance because their simulated change is tiny. The honest result is the pattern, not the
percentage: the percentage comes from my own assumptions.

**What was not shown:** no real EEG was analysed (download blocked on Day 5), so we do not know how
big alpha, theta and beta changes are in real drowsy people, how gradual they are, or how well a
fixed blink threshold works. The first thing to do with internet access is `python check_public.py`.

**What to remember:** relative power and ratios survive a change of electrode gain; a person's own
baseline helps the weak cases; testing on unseen people is the only test that matches the real use;
rejecting artifacts costs data; and a mean accuracy hides the people the model fails on.
