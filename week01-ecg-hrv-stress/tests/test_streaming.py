import numpy as np
import pytest

from hrv.ecg import synthetic_ecg
from hrv.streaming import COMPILER, library, run_stream
from hrv.time_domain import rr_intervals, time_domain_hrv
from hrv.validation import beat_scores

pytestmark = pytest.mark.skipif(COMPILER is None, reason="needs a C compiler")


def after_warmup(times):
    return times[times >= 2.0]


@pytest.mark.parametrize("fs", [200, 250, 360, 500, 1000])
def test_finds_every_beat_after_warmup(fs):
    _, x, truth = synthetic_ecg(duration=60, fs=fs)
    peaks, _, _ = run_stream(x, fs)
    scores = beat_scores(after_warmup(truth), after_warmup(peaks / fs), tolerance=0.1)
    assert scores["missed"] == 0 and scores["extra"] == 0


def test_hrv_close_to_true_values():
    _, x, truth = synthetic_ecg(duration=300, fs=250, hrv_std=0.03)
    peaks, _, values = run_stream(x, 250)
    ref = time_domain_hrv(rr_intervals(after_warmup(truth)))
    assert values["rejected"] == 0
    assert values["intervals"] == peaks.size - 1
    assert abs(values["mean_hr"] - ref["mean_hr"]) < 0.5
    assert abs(values["sdnn"] - ref["sdnn"]) < 1.0
    assert abs(values["rmssd"] - ref["rmssd"]) < 2.0


def test_running_sums_match_batch_formulas():
    _, x, _ = synthetic_ecg(duration=300, fs=250, hrv_std=0.03)
    peaks, _, values = run_stream(x, 250)
    batch = time_domain_hrv(rr_intervals(peaks / 250))  # nothing is rejected here
    for name in batch:
        assert values[name] == pytest.approx(batch[name], abs=0.05)


def test_report_delay_is_short():
    _, x, _ = synthetic_ecg(duration=60, fs=250)
    peaks, reported, _ = run_stream(x, 250)
    delay = (reported - peaks) / 250
    assert delay.min() > 0 and delay.max() < 0.4


def test_amplitude_and_dc_offset_do_not_matter():
    _, x, _ = synthetic_ecg(duration=30, fs=250)
    peaks, _, _ = run_stream(x, 250)
    adc_counts, _, _ = run_stream(500 * x + 2048, 250)
    assert peaks.size > 25
    np.testing.assert_array_equal(peaks, adc_counts)


def test_one_early_beat_is_rejected_not_averaged_in():
    beats = np.arange(0.5, 59.5, 0.85)
    beats[30] -= 0.3  # premature beat: one short and one long interval
    _, x, _ = synthetic_ecg(duration=60, fs=250, beat_times=beats)
    _, _, values = run_stream(x, 250)
    assert values["rejected"] == 2
    assert values["rmssd"] < 10  # about 50 ms if the two intervals were kept


def test_recovers_after_amplitude_drop():
    _, x, truth = synthetic_ecg(duration=60, fs=250, noise=0.01)
    x[30 * 250:] *= 0.3  # electrode contact gets worse
    peaks, _, _ = run_stream(x, 250)
    late = truth[truth > 40]
    assert beat_scores(late, peaks[peaks / 250 > 40] / 250)["sensitivity"] == 1.0


def test_flat_signal_and_bad_sampling_rate():
    peaks, _, values = run_stream(np.zeros(2500), 250)
    assert peaks.size == 0 and values["intervals"] == 0 and values["rmssd"] == 0
    with pytest.raises(ValueError):
        run_stream(np.zeros(10), 50)


def test_state_fits_in_small_ram():
    assert library().hrv_state_size() < 4096
