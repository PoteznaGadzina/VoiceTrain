# DSP Audit and Validation

## Scope and evidence

This audit covers the measurements and alignment helpers in `app/dsp.py`, plus
the application-side resonance normalization and repeatability inputs in
`app/main.py`. Synthetic signals have known construction parameters, but those
parameters are not always recoverable from a sampled waveform (for example,
when the fundamental is absent). Praat-based formant estimates are not an
independent ground truth because VoiceTrain uses Praat Burg for its formant
measurements.

The synthetic suite is reproducible and is run with:

```text
python -m unittest discover -s tests -p test_dsp_validation.py -v
```

The tests cover pitch, HNR/SNR, source-filter resonances, H1-H2 correction,
CPP scale behavior, segmentation, resonance summaries, DTW, settings and
calibration migrations, and strict JSON null handling. A separate local-file
check compares YIN pitch with Praat autocorrelation pitch on six workspace WAV
recordings. That is a cross-algorithm agreement check, not labeled real-speech
ground truth. No external labeled speech corpus was used.

## Measurement audit

### Fundamental frequency (F0)

- **What/calculation:** `librosa.yin` estimates a period by minimizing the
  normalized difference function over candidate lags, then converts the
  selected lag to hertz. `analyze_speech` uses uncentered frames; its defaults
  are a 2048-sample frame and 512-sample hop.
- **Assumptions/valid conditions:** The frame contains enough quasi-periodic
  voiced material, the fundamental is within the configured range, and the
  sample rate and amplitude scale are correct. A missing fundamental can make
  the waveform genuinely periodic at an integer multiple of the source F0;
  that ambiguity cannot be resolved from the waveform alone.
- **Invalidity/limitations:** Out-of-range estimates, low-level frames, or
  frames failing the HNR voicing gate are rejected. YIN can still make octave
  errors on noisy, breathy, creaky, or highly irregular voice. No explicit
  labeled pitch-error model exists.
- **Reliability:** `pitch_reliability` multiplies available periodicity and
  voicing evidence and optionally reduces the result at very low level. It
  returns zero when no voicing evidence exists or pitch is outside the range.
  This score is a quality heuristic, not a probability of correct F0.

### F1/F2/F3 and bandwidth

- **What/calculation:** Praat Burg LPC returns formant pole frequencies and
  bandwidths. Defaults are a 25 ms analysis window, 5 candidate formants,
  5500 Hz ceiling, 50 Hz pre-emphasis, and 20 ms time step. Frequencies are
  retained only within broad configured bands: F1 150–1200 Hz, F2 500–3200 Hz,
  F3 1500–4000 Hz. Bandwidths are retained only when finite and in (0, 1000]
  Hz.
- **Assumptions/valid conditions:** The input is voiced and sufficiently long,
  the ceiling and window suit the speaker and sample rate, and the vocal-tract
  spectrum is adequately represented by an all-pole model. These conditions
  are speaker- and vowel-dependent.
- **Invalidity/limitations:** Missing F1 or F2 invalidates a frame for vowel
  matching; missing bandwidth alone does not invalidate finite frequencies.
  Out-of-band, missing, or non-finite measurements remain null. Burg can
  select the wrong spectral peaks, particularly at high F0, under noise,
  during consonants/transitions, or with an unsuitable ceiling. Broad range
  checks do not prove that a pole is a true formant.
- **Tracks:** Raw tracks retain invalid frames as null. Median smoothing is
  performed only within contiguous finite runs and does not fill gaps.
  Discontinuities are adjacent jumps above default limits of 350/650/900 Hz
  for F1/F2/F3, scaled by elapsed time and reported as diagnostics, not
  automatically removed. Formant reliability checks voicing, F1/F2 presence,
  frequency ordering, broad bandwidths, and low level. It is not an empirically
  calibrated estimate of formant error.

### H1-H2 and vocal-weight proxy

- **What/calculation:** `compute_voice_metrics` obtains H1 and H2 as the
  largest FFT magnitudes in ±15% bands around F0 and 2F0, then reports
  `20 log10(H1/H2)`. The vocal-weight proxy is
  `20 log10(RMS magnitude from max(1.8*F0, 300 Hz) to 2500 Hz / H1)`.
  `compute_corrected_h1_h2` instead interpolates magnitude at F0 and 2F0 and
  subtracts the modeled formant-transfer gain difference, using the supplied
  formant pole frequencies and bandwidths.
- **Assumptions/valid conditions:** The frame is voiced, F0 is reliable, H1/H2
  are spectrally resolvable, and the formant profile is adequate for the
  correction. The proxy also assumes comparable recording and microphone
  conditions.
- **Invalidity/limitations:** Missing/weak harmonics, H2 at or above Nyquist,
  high zero-crossing rate, or missing F1/F2 for correction yield null. The
  vocal-weight quantity is a spectral proxy, not a direct measure of vocal
  fold mass or perceived weight. Uncorrected H1-H2 is not source-only; even
  corrected H1-H2 inherits formant-estimation error and does not correct every
  source/filter or microphone effect.

### HNR and CPP

- **HNR calculation:** Mean-removed autocorrelation is normalized at lags near
  `sample_rate/F0` (±3%). The maximum coefficient `p` is converted to
  `10 log10(p/(1-p))`; `p` is clipped below 1, so values saturate near 40 dB.
  This assumes a reliable F0 and uses a narrow lag neighborhood.
- **HNR limitations/invalidity:** Too-short frames, invalid F0/rate/lag, or
  negligible energy return null. This autocorrelation estimate is not a
  standardized noise decomposition and is biased by periodicity, multiple
  periods, tremor, and noise. It is not a confidence probability.
- **CPP calculation:** The magnitude spectrum is converted to log magnitude,
  inverse-transformed to a real cepstrum, and the largest peak in quefrency
  range 1/500–1/60 s is measured above a fitted linear trend. A relative
  spectral floor makes the calculation scale-invariant for nonzero spectra.
- **CPP limitations/invalidity:** Invalid/zero spectra, invalid sample rate, or
  an unusable quefrency interval return null. This is a basic CPP estimate,
  not standardized CPPS: it has no prescribed smoothing, regression region,
  or validated speech-quality interpretation.

### Spectral centroid / resonance shift

- **What/calculation:** The application computes a magnitude-weighted spectral
  centroid over 300–3500 Hz and expresses its difference from a calibrated
  centroid as `100 * (measured - reference) / reference`. Per-frame reference
  selection uses a sufficiently close calibrated /a/, /i/, or /u/ match; if
  there is no such match, it uses the speaking reference where available.
- **Assumptions/valid conditions:** A positive reference centroid exists and
  recording conditions and processing are sufficiently comparable.
- **Invalidity/limitations:** No frame value is produced without both a
  centroid and usable reference. The normalized centroid is a resonance
  *proxy*, not a direct vocal-tract resonance/formant measurement. It changes
  with vowel articulation, source harmonics, pitch, microphone response,
  distance, and room acoustics. Vowel-specific reference selection reduces
  some articulation confounding but does not eliminate it; unknown vowels use
  the speaking reference and can therefore add variation.

### Vowel classification and segmentation

- **Classification calculation:** F1/F2 distance to each available calibrated
  vowel is the root-mean-square of relative F1 and F2 differences, with
  denominators bounded below by 150 and 500 Hz. The nearest reference is
  rejected if its distance exceeds 0.32, its lead over the next reference is
  below 0.06, or its normalized proximity score is below 0.35. Missing
  references or measurements produce an unknown label.
- **Interpretation:** The returned proximity score is not a probability and
  the references represent one speaker's calibration, not universal phonetic
  boundaries. Three references cannot classify the full vowel inventory.
- **Segmentation calculation:** Speech activity requires configured RMS and
  either the voiced gate (YIN range plus HNR threshold) or a low-ZCR,
  low-spectral-flatness unvoiced frame; regions shorter than 80 ms are dropped
  and gaps up to 80 ms are merged. Vowel candidates require voiced frames,
  finite F1/F2, low ZCR, and at least 60 ms duration. Within candidates,
  persistent calibrated per-frame label changes now split regions; only
  label runs up to 40 ms bracketed by the same label are bridged, and shorter
  runs are not emitted as separate vowel segments. Center values are medians
  over the central 40% of each segment.
- **Limitations:** Activity thresholds are amplitude/noise dependent; quiet
  speech below the RMS gate can be missed, and fricatives/unvoiced consonants
  can be omitted. Without references, continuous candidate vowels remain
  unclassified; with references, rapid coarticulation may be split or remain
  unknown. Segmentation is not phoneme recognition.

### Resonance consistency and drift

- **Consistency calculation:** For finite resonance shifts, the reported
  location is the median and the robust spread is the median absolute
  deviation (MAD), `median(abs(x - median(x)))`. Target percentage is the
  fraction of finite samples inside the configured inclusive range. The
  rolling series is a rolling median over the most recent 12 valid values by
  default.
- **Drift calculation:** Endpoint drift is last minus first finite shift.
  Direction is reported only when its magnitude reaches the threshold (3
  percentage points by default). Stable duration sums intervals whose
  endpoints are each within the threshold of the median and whose positive
  time delta is no more than 1.5 times the typical positive interval.
- **Limitations:** These are descriptive statistics, not clinical or
  production-stability scores. Consistency pools finite frames equally,
  ignoring elapsed time and missing-frame gaps; the rolling window is in
  samples, not seconds. Drift can be dominated by endpoint choice. Normal
  articulation and residual vowel-normalization error can change the
  centroid-based proxy. No labeled natural connected-speech study has
  established a threshold separating articulation from production change.

### MFCC-DTW alignment

- **What/calculation:** Both clips are converted to 13-coefficient MFCC
  sequences (1024-point FFT, 160-sample hop at the default 16 kHz target).
  Feature columns are standardized jointly over both clips. DTW uses
  Euclidean distance normalized by the square root of feature count and
  `librosa.sequence.dtw`; normalized mean path cost is cumulative cost divided
  by path length.
- **Reliability gates:** Non-finite/shape-invalid features and sequences over
  two million pairwise cells are rejected. A result is marked usable only
  when features vary, mean cost is at most 0.8, path and recording-length
  ratios are at most 2, and no run of non-diagonal steps exceeds 30 frames.
  At the default hop, the local-warp limit is about 300 ms. Cost is a distance,
  not a probability. Path length, recording ratio, non-diagonal fraction and
  maximum consecutive warp are returned for inspection.
- **Limitations:** This is global DTW, not phonetic recognition. It includes
  pauses and background audio, forces endpoint-to-endpoint matching, and can
  misalign repeated or acoustically similar material. The numeric thresholds
  are conservative engineering rejection gates, not thresholds validated on
  a corpus. Reliability does not establish that the chosen path is the
  semantically corresponding utterance.
- **Manual alignment:** At least two finite anchors must increase on both
  timelines. Piecewise linear interpolation maps A timestamps to B timestamps;
  times outside anchor bounds map to null. The original measurements are not
  altered.

### Reliability, frame export, and repeatability helpers

- `voice_quality_reliability` combines voiced-frame ratio, optional
  periodicity, and optional low-level penalty. It summarizes available voiced
  material; it is not an acoustic-quality probability.
- `build_frame_measurements` converts non-finite or absent measurements to
  null and preserves timestamps; it does not validate the underlying DSP.
- `group_recordings_by_session` uses explicit session IDs and keeps legacy
  rows separate by recording ID.
- `summarize_repeatability` first takes per-session metric medians, then
  summarizes between-session medians/MAD only within complete matching
  condition signatures (input device, sample rate, processing signature,
  calibration hash) and noise floors within 6 dB. Missing/incomplete metadata
  is excluded from comparable groups. These rules cannot correct unknown
  room, microphone-placement, or speaker-condition changes. Differences are
  descriptive and are not classified as improvement/regression.
- Target profile validation and JSON persistence validate finite ranges and
  names; they do not measure acoustic quantities and are independent of
  calibration data.
- Recording deletion removes the matching JSON metadata sidecar and clears
  that recording from the A/B selections. A regression test verifies both
  files are removed together in the normal-success path.

## Measured validation results

### Synthetic signals

- **F0:** Harmonic signals at 80, 125, 220, and 440 Hz were estimated within
  1 Hz median error. A 100–200 Hz chirp had about 0.31 Hz median absolute
  error and 0.73 Hz maximum error in the recorded probe. The missing-fundamental
  test correctly demonstrated a waveform that repeats at 240 Hz when built
  from only even harmonics of a nominal 120 Hz source.
- **Pitch reliability:** On one 125 Hz harmonic source, adding deterministic
  noise at -10, 0, and 10 dB SNR produced median absolute errors of about
  2.47, 0.44, and 0.044 Hz and mean heuristic scores of about 0.13, 0.51, and
  0.91. This establishes monotonic behavior for this controlled periodic
  source only; it is not speaker-diverse confidence calibration and does not
  cover octave errors or irregular phonation.
- **HNR:** At constructed SNRs of 0, 10, and 20 dB, autocorrelation HNR was
  within 3 dB in the synthetic tests. It saturates near 40 dB and this result
  does not validate breathiness perception.
- **Formants:** At 16 kHz and F0 125 Hz, all-pole source-filter targets gave:

  | Target F1/F2/F3 (Hz) | Measured F1/F2/F3 (Hz) | Absolute errors (Hz) |
  | --- | --- | --- |
  | 700 / 1200 / 2600 | 739 / 1211 / 2007 | 39 / 11 / 593 |
  | 300 / 2300 / 3000 | 373 / 1976 / 2304 | 73 / 324 / 696 |
  | 350 / 900 / 2200 | 409 / 907 / 2034 | 59 / 7 / 166 |

  F1/F2 were within the test's broad 150/400 Hz limits; F3 was not reliably
  recovered in these examples. With modest added noise, formant errors could
  become very large while the heuristic formant-quality score remained high.
  Therefore formant reliability is **not validated as correlated with
  formant error** and must not be interpreted as confidence probability.
- **H1-H2:** Formant-corrected H1-H2 recovered the constructed source ratio
  within 0.1 dB for the tested all-pole signal. This is a controlled single
  configuration, not general voice validation.
- **CPP:** The relative spectral floor made the tested nonzero spectrum
  invariant under amplitude scaling; zero spectra return null. This checks a
  mathematical property, not voice-quality validity.
- **Segmentation:** Stationary white noise did not produce a speech region in
  the synthetic probe. A connected 0.5 s source-filter /a/ followed by a 0.5 s
  /i/ had initially been collapsed into one unknown candidate. The revised
  persistent-label segmentation produces two accepted regions and preserves
  their increasing/decreasing F1/F2 direction; a regression test covers this.
  This synthetic boundary does not represent natural coarticulation.
- **Resonance statistics:** Exact constructed medians, MADs, target
  percentages, and gap-aware stable duration are covered. These tests validate
  the statistics, not whether centroid shift is a valid proxy for vocal-tract
  resonance.
- **DTW:** Identical feature sequences have near-zero cost and are usable;
  2x repeated-speed sequences pass the ratio bound; unrelated random
  features, constant features, >2x duration ratios, and a 40-frame local hold
  are rejected. A constructed 80-frame sequence with a 40-frame hold was
  previously marked usable; the new local-warp gate now rejects it. A synthetic
  speech-like clip with an added pause and moderate time stretch remains
  accepted in the existing audio test. Small added noise can raise cost enough
  to reject an otherwise corresponding clip; this is conservative but may
  reduce coverage.

### Local recording and performance probes

- On six local workspace WAV files, YIN and Praat autocorrelation pitch had
  362 matched voiced frames (nearest frames within 12 ms), median absolute
  difference 4.28 Hz, and 90th percentile difference 134.82 Hz. The large
  upper-tail disagreement was not isolated to a cause in that run; neither
  algorithm is ground truth. This is cross-algorithm agreement only.
  No external labeled speech set or independent Praat formant reference study
  was performed.
- A follow-up against the same six local WAVs using YIN `fmin=65`,
  `fmax=800`, 2048-sample frames, Praat AC at a 10 ms step, and nearest-frame
  matching within 12 ms yielded 365 matched Praat-voiced frames (median
  difference 1.38 Hz, p90 18.95 Hz, p95 137.54 Hz). Changing the YIN hop
  between 256 samples and 12 ms moved p90 only to 17–19 Hz. The earlier
  134.82 Hz p90 was therefore **not reproduced as a p90** with these explicit
  settings; a similar value appears near this run's p95. The prior comparison
  did not preserve enough configuration to identify the exact cause of the
  discrepancy.
- In the follow-up, 31/365 matched frames differed by more than 50 Hz; 10
  were within 5% of an octave ratio, while the others were not simple octave
  errors. A 0.35 YIN heuristic rejected 15/31 of these disagreements and
  accepted the remainder. These comparisons contain Praat-voiced frames only,
  so they cannot measure voicing false negatives. The remaining non-octave
  disagreements may reflect estimator limitations, frame/reference timing,
  or signal ambiguity; without independent pitch labels, those explanations
  cannot be distinguished. Neither estimator is treated as ground truth.
- A prior bounded performance probe measured frame-export conversion for
  1,500 rows/24 additional series at about 2.16 s before and 0.23 s after the
  linear-time conversion change. Warmed DTW on 700×700 feature frames took
  about 0.019 s; its first JIT call took about 1.3 s. A 1,000-row compact
  repeatability summary took about 0.17 s and about 1.54 MB of Python-tracked
  allocations. Forty warmed live DSP updates had 9.41 ms median and 11.05 ms
  p95; first-call initialization took about 2.61 s.
- These are bounded local probes, not prolonged live-practice, audio-device
  switching, sustained memory-leak, or large-history soak tests. PyInstaller
  packaging is validated separately in the release run.

## Corrected issues and remaining limitations

Corrections made during this audit include requiring voicing evidence for
pitch/formant quality scores; rejecting out-of-range pitch and missing F1/F2;
preserving valid formants when bandwidth is unavailable; refusing vowel labels
without calibrated references; distinguishing resonance median from MAD;
using a relative CPP floor; rejecting stationary broadband noise as speech;
retaining nulls for missing measurements; making frame export linear in row
count; avoiding full frame arrays in repeatability summaries; and rejecting
non-informative, excessive-ratio, or pathological local DTW alignments.

Formant estimates remain the largest acoustic uncertainty: the current
reliability heuristic did not track large synthetic formant errors reliably.
Natural connected-speech segmentation, speaker-diverse vowel classification,
CPP/HNR calibration, resonance normalization across articulation and
microphones, confidence/error calibration, and extensive long-duration/device
stability still require labeled, controlled evaluation. No claim of general
measurement accuracy is made.

## Stage 4: independent validation and production readiness

### Dataset provenance and reproducibility

Run the reproducible synthetic benchmark with:

```text
python validation/run_evaluation.py
```

The generator is configured in
[`validation/dataset_manifest.json`](../validation/dataset_manifest.json). The
run writes `dataset_manifest.generated.json` (one entry per generated recording),
`synthetic-evaluation.json`, and pitch/formant calibration SVGs under
`validation/reports/`. Development and evaluation recordings are disjoint by
fundamental-frequency split. The test design includes four F0 values, three
noise levels, three synthetic vowel source-filter profiles, low-pass simulated
device response, unvoiced noise, and a known two-vowel transition. Ground truth
is the oscillator or source-filter generator parameter, not another DSP
algorithm.

There are **no external speech recordings, licenses, hand-reviewed annotations,
or independent natural-speech references** in the available dataset. The
simulated low-pass response is not a physical recording device; the three
isolated source-filter profiles are not speaker- or speaking-style-diverse
speech. Synthetic frame counts below are correlated repeated frames from a
small number of generated recordings and must not be interpreted as an
independent-speaker sample size.

The runner also accepts user-provided external reference recordings through
the `external_recordings` list in the manifest. Each entry documents its
recording ID, audio path, source, license, recording conditions, split,
annotation kind, and annotation method. Pitch segments provide start/end
times, F0, and a voiced label; unvoiced segments use `f0_hz: null`. Formant
segments provide start/end times, vowel labels, and F1/F2/F3 reference
frequencies. Audio paths may be relative to the manifest. Audio is converted
to mono and resampled to 16 kHz for analysis. IDs and resolved audio paths may
not be reused, preventing the same recording from entering both development
and evaluation. Evaluation annotations are never used for threshold selection.
The loader reports invalid or incomplete annotations rather than silently
substituting measurements. Add only references whose provenance, licensing,
and review process are documented; Praat or another single algorithm is not
independent ground truth by itself. The current manifest deliberately contains
no such external entries, so all reported measurements below remain synthetic
or algorithm-agreement checks.
The loader and end-to-end report path were exercised with temporary generated
pitch/formant fixtures to verify schema handling and source/split accounting;
these fixtures are implementation tests, not independent speech-validation
evidence. The final automated unit-test run passed all 42 tests, and the
synthetic evaluation/report generation completed successfully.

### Pitch accuracy

The current benchmark evaluates YIN on 516 voiced synthetic frames at 80, 125,
220, and 440 Hz, with SNRs of 20, 0, and -10 dB. Absolute errors over all
voiced frames were median **0.77 Hz**, mean **58.73 Hz**, RMSE **123.96 Hz**,
p90 **220.76 Hz**, and p95 **351.30 Hz**. The large tail is driven by errors
at high F0 and low SNR: octave-ratio errors were **11.0%** of these frames.
Below are per-range absolute-error summaries:

| Synthetic F0 range | Median (Hz) | Mean (Hz) | RMSE (Hz) | p90 (Hz) | p95 (Hz) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Low (80 Hz) | 0.09 | 0.62 | 1.10 | 1.52 | 2.85 |
| Typical (125 Hz) | 0.17 | 2.12 | 9.24 | 2.03 | 3.65 |
| High (220 Hz) | 107.99 | 63.96 | 90.87 | 146.61 | 146.86 |
| Very high (440 Hz) | 219.96 | 168.23 | 230.47 | 365.96 | 366.65 |

Using the existing 0.35 score threshold as the synthetic voicing decision gave
precision **1.00**, recall **0.67**, and unvoiced-noise false-positive rate
**0.00** on the generated cases. Every -10 dB voiced frame was rejected by the
heuristic gate; the 0 and 20 dB cases were not. These results are specific to
the signal generator. The score is not a calibrated probability.

### F1/F2/F3 accuracy and formant score calibration

Praat Burg estimates were compared with the synthetic source-filter pole
frequencies, over 54 generated recordings per formant. Absolute-error
summaries and rejection outcomes at the existing 0.35 heuristic threshold:

| Formant | Median (Hz) | Mean (Hz) | RMSE (Hz) | p90 (Hz) | p95 (Hz) | Detection failures | False accepts beyond tolerance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| F1 | 274 | 342 | 428 | 703 | 761 | 2/54 | 7 |
| F2 | 678 | 637 | 813 | 1,270 | 1,443 | 0/54 | 10 |
| F3 | 447 | 488 | 622 | 995 | 1,138 | 0/54 | 11 |

The evaluation tolerances are 150 Hz for F1 and 400 Hz for F2/F3; they are
benchmark definitions, not clinically or empirically validated accuracy
standards. The generated examples show errors above 1,000 Hz for F2/F3 and
confirm that the existing profile-level heuristic can accept inaccurate
individual formants. F3 deserves particular caution: its p95 error exceeds
1,100 Hz in this synthetic evaluation. Errors differ substantially by vowel,
F0, SNR, and simulated channel. Per-condition breakdowns are in the JSON report.
The tracker still reports raw and smoothed values separately; smoothing is not
used to claim correctness.

On the development recordings, an exploratory score cutoff of 0.75 was selected
separately for each formant. On the disjoint synthetic evaluation recordings,
it accepted only 3 measurements per formant; precision was 0.67 and recall was
0.14 for the defined tolerance. At the existing cutoff, score distributions
also overlap correct and incorrect results. The calibration sample is too
small and too synthetic to change application thresholds or support
probabilities. The application continues to label these as heuristic scores.
At the existing 0.35 cutoff on held-out synthetic frames, precision/recall
were 0.80/0.86 for F1, 0.60/0.60 for F2, and 0.53/0.50 for F3. These
per-formant evaluation results are not predictions for real speech.

### Reliability visualization and calibration status

`pitch-score-error.svg` and `formant-score-error.svg` plot the observed
within-tolerance fraction by heuristic-score bin, with separate curves by data
origin when reference sources are mixed. `formant-errors.svg` plots median
formant error. These are descriptive calibration plots, not reliability
diagrams for a validated probability model. The JSON report includes score
distributions for in-tolerance/out-of-tolerance observations, false-accept
and unnecessary-rejection counts, development-selected cutoffs, and held-out
results at both exploratory and existing cutoffs, including source-specific
results when external references are supplied.

Pitch score calibration selected 0.00 from only two development recordings.
On the held-out synthetic evaluation set, that cutoff had precision **0.47**,
recall **1.00**, and **137** false accepts among 258 accepted frames. This
underscores that the dataset cannot support a production cutoff. No pitch or
formant score is presented as an error probability.

### Resonance and vowel checks

On this synthetic grid, known-vowel classification accuracy including unknown
as incorrect was **16.7%**, with **83.3%** unknown rejection. Accuracy varied
by F0 range: 22.2% low, 11.1% typical, and 16.7% high. An explicitly
out-of-reference synthetic point was rejected, and the controlled /a/→/i/
transition produced the expected two labels. Formant consistency summaries
and centroid changes across pitch are included in the JSON report.

The fixed synthetic vowel centroid spread across tested F0s was about 99 Hz
for /a/, 314 Hz for /i/, and 165 Hz for /u/. This is an observed change in the
spectral-centroid proxy, not evidence of articulatory change or application
resonance drift. False instability during normal articulation cannot be
measured without reviewed natural connected speech. The three calibrated
references are not established as robust across speakers, speaking styles, or
physical microphones. Results are acoustic measurements only; no
articulatory or perceptual characteristic is inferred.

### DTW ground-truth fixtures

The generated feature benchmark uses known frame correspondences. Identical
features produced zero frame/boundary error to numerical precision. A
two-times-duration repeated sequence had median frame and boundary errors of
0.5 frame and was accepted. An unrelated sequence (normalized cost 1.049) was
rejected. A constructed 40-frame hold was rejected at the existing local-warp
gate (40 consecutive warp steps). This small feature-level fixture does not
measure speech-segment alignment quality; no labeled speech alignment corpus
is present. Normalized DTW cost remains a distance, not a probability.

### Device and runtime checks

The local host exposed audio inputs and outputs. A bounded, non-persisted
open/read/close cycle succeeded on two input devices; open/close with silence
succeeded on two output devices. This is not a sustained switching test, a
physical disconnect/reconnect test, or a full UI capture test. No audio from
these checks was saved.

Recording history is bounded to the configured rolling audio window, plot
histories use bounded deques, and speech segments are capped by the existing
10-second segmentation limit. Application shutdown now waits for alignment
and aligned-playback workers as well as recording-analysis workers, avoiding
destruction of an active `QThread`. Repeated worker shutdown under sustained
processing was not soak-tested.

**Not performed:** one-hour live practice, repeated application-level capture
and dialog soak tests, large-history stress at production scale, microphone
physical disconnection/reconnection, sustained UI/CPU/memory/buffer monitoring,
or shutdown during a long-running audio job. Those tests require prolonged
interactive hardware runs unavailable in this validation session. Existing
bounded local performance measurements above do not substitute for them.

### Diagnostics and packaged-build investigation

Settings now includes a **Diagnostics** tab with audio device enumeration,
selected device indices, backend/dependency availability, active analysis
parameters, calibration status, supported/missing features, and recent
processing errors. Reports can be copied or saved. Missing Praat-Parselmouth
is explicitly reported as disabling F1/F2/F3 and dependent analysis; no
alternative formant backend is silently substituted. Pitch and formant quality
scores are labeled heuristic.

The prior PyInstaller analysis table contains SciPy linear-algebra modules,
and the rebuilt analysis table includes `scipy.signal` and its processing
modules. PyInstaller still reports unresolved Numba-internal and optional
symbols; these are not by themselves proof of a missing runtime dependency.
Neither the warning log nor the generated bundle contains `tbb12.dll`. The
rebuilt one-file executable passed
`VoiceTrain.exe --diagnostic-smoke <report-path>`: packaged YIN estimated
125.02 Hz, SciPy filtering returned finite output, Praat returned three finite
formants, and PyAudio enumerated 46 devices. This verifies the exercised CPU
path, not an optional TBB threading backend or every packaged workflow. No
unsupported hidden imports were added solely to suppress warnings.

### Remaining limitations

This stage adds a reproducible synthetic benchmark and diagnostics, but does
not establish clinical, general-speaker, or production accuracy. Independent
reference speech, manual formant review, labeled pitch/voicing data, and
ground-truth natural alignment data remain absent. Synthetic F0 error is
strongly pitch/noise dependent; F1–F3 errors and heuristic false acceptance
remain substantial. Resonance stability under natural articulation, actual
one-hour resource usage, hardware switching/reconnection, and prolonged worker
lifecycle behavior remain unverified. Do not interpret Praat/YIN agreement,
heuristic scores, vowel proximity, DTW cost, or centroid shifts as ground
truth, confidence probabilities, or direct articulatory/perceptual measures.

## Stage 4.1: DSP remediation and expanded holdout

### Reproducible benchmark and split

The expanded benchmark is generated with:

```text
python validation/run_evaluation.py --output-dir validation/reports/stage41
```

The Stage 4 reports above were preserved. Stage 4.1 artifacts are written
separately under [`validation/reports/stage41/`](../validation/reports/stage41/).
The expanded manifest defines 73 development and 106 evaluation recordings:
additional F0 values, steep/inverse/shallow harmonic tilts, a weak fundamental,
three noise levels, varied durations and leading silence, gradual and abrupt
pitch transitions, and source-filter vowels with varied bandwidths and F0.
Development and evaluation IDs are disjoint. The report gives frame-level
metrics and condition-specific summaries; repeated frames from one synthetic
recording are not independent speakers.

The formant references remain exact source-filter poles, not manually
reviewed human formants. The generator is an impulse-train/all-pole model;
Praat Burg's finite-window LPC poles need not equal those generator poles
under sparse harmonic sampling, noise, and model-order constraints. The
observed errors therefore mix estimator/parameter limitations with a
source-filter-to-formant-reference compatibility limitation. This benchmark
cannot establish natural-speech accuracy.

### Pitch candidate remediation

Frame inspection confirmed the Stage 4 high-F0 failure was not just an
aggregate-statistic artifact: on the earlier fixtures, YIN selected about
110 Hz for 220 Hz and about 220 Hz for 440 Hz in noisy frames. Across the
original Stage 4 held-out 220/440 Hz recordings (258 frames), raw YIN had
median error **108.26 Hz**, RMSE **175.18 Hz**, p95 **365.96 Hz**, and octave
errors on **22.1%** of frames.

The application now compares YIN's candidate with in-range integer
harmonic/subharmonic alternatives using local spectral support. It keeps the
configured pitch range, rejects weak or ambiguous candidates as missing, and
does not force a candidate into a preferred voice range. The 8 dB support
and 4 dB margin are conservative engineering gates, not calibrated
probabilities. The analysis output preserves the selected candidate, score,
margin, and rejection reason. A waveform with an unobservable missing
fundamental remains ambiguous.

On those same Stage 4 evaluation recordings, the new gate returned a
measurement on **92/258 (35.7%)** of frames. Among returned measurements,
median absolute error was **0.27 Hz**, RMSE **0.53 Hz**, p95 **0.80 Hz**, and
octave errors were **0/92**. This is a strong conditional error reduction,
not an overall accuracy claim: **64.3%** of frames were withheld. In the
expanded benchmark, pitch candidate detection failure was **59.1%** overall;
the failure rate was **72.6% at 0 dB** and **99.7% at -10 dB**. The stricter
gate prioritizes rejecting octave ambiguity over coverage and will visibly
leave pitch unavailable on many noisy frames.

| Reference F0 | Accepted frames / coverage | Median error | Mean error | RMSE | p95 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 80 Hz | 66 / 51.2% | 0.024 Hz | 0.085 Hz | 0.189 Hz | 0.505 Hz |
| 125 Hz | 69 / 53.5% | 0.013 Hz | 0.192 Hz | 0.368 Hz | 0.872 Hz |
| 220 Hz | 46 / 35.7% | 0.010 Hz | 0.037 Hz | 0.116 Hz | 0.212 Hz |
| 440 Hz | 46 / 35.7% | 0.761 Hz | 0.725 Hz | 0.741 Hz | 0.804 Hz |

These are only the frames that passed the gate; the JSON report includes
coverage and failure rates by exact F0, range, and SNR. Across all expanded
recordings, the gated set had zero octave errors, while raw YIN had a 17.7%
octave-error frequency. Praat autocorrelation remains an estimator comparator,
not ground truth. Synthetic evidence does not establish suitable rejection
gates for natural speakers or devices.

### Formant validity, parameter investigation, and results

F1, F2, and F3 now have separate heuristic scores, reasons, and validity
tracks. Missing or broad (>500 Hz) bandwidths invalidate that formant rather
than allowing a plausible frequency alone to pass. F1/F2 jointly gate vowel
matching; F3 failure no longer invalidates otherwise usable F1/F2. Raw
frequencies remain distinct from per-formant-valid smoothed tracks; smoothing
does not fill rejected frames. This is a conservative signal-quality rule,
not an empirically calibrated error model.

A development-only Burg sweep favored a 5000 Hz ceiling for several aggregate
synthetic medians, but that change was **not** adopted. It worsened F2 on the
350 Hz evaluation stratum (median error 463 to 515 Hz) and regressed the
existing /i/ fixture at F0=125 Hz from below to above the 400 Hz test
tolerance. The production/default ceiling therefore remains 5500 Hz,
preserving user settings and avoiding a change justified only by one split.
No claim of a general parameter improvement is made.

With the retained 5500 Hz setting, expanded evaluation-only errors were:

| Formant | Median (Hz) | Mean (Hz) | RMSE (Hz) | p90 (Hz) | p95 (Hz) | Overall heuristic rejection | Held-out precision / recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| F1 | 359 | 366 | 438 | 699 | 746 | 52.2% | 0.34 / 0.73 |
| F2 | 534 | 624 | 822 | 1,432 | 1,487 | 73.3% | 0.94 / 0.54 |
| F3 | 360 | 510 | 666 | 1,222 | 1,386 | 77.8% | 0.73 / 0.30 |

Evaluation tolerances remain 150 Hz for F1 and 400 Hz for F2/F3. These results
show that the profile heuristic still falsely accepts many F1 errors, and
F2/F3 raw errors can exceed 1,000 Hz. F3 rejection is frequent and recall is
low. The heuristic score is not a probability; it is not sufficiently
calibrated for accuracy claims or automatic acceptance of every passing
measurement. Per-formant missing states are preferable to silently treating
these tracks as verified.

For context, Stage 4's original 0.35 profile-level score had held-out
precision/recall of 0.80/0.86 (F1), 0.60/0.60 (F2), and 0.53/0.50 (F3).
Stage 4.1's per-formant gates report 0.34/0.73, 0.94/0.54, and 0.73/0.30,
respectively. These are not paired comparisons: Stage 4.1 expanded the heldout
conditions and changed score semantics to per-formant bandwidth validity.
They show the intended conservative rejection trade-off for F2/F3, but F1
remains poorly calibrated and these numbers do not establish improvement.

The controlled connected /a/→/i/ regression still produces two separate
candidate regions. In the current fixture the second region is left unknown
because Praat supplies no F2 bandwidth, so its F2 is rejected rather than
used to force an /i/ label. This deliberately reduces classification coverage.
Across the expanded known-vowel set, classification coverage was **10%**,
accuracy among the 9 accepted labels was **100%**, and unknown rejection was
**90%**. Recall was 20% for /a/, 10% for /i/, and 0% for /u/. The accepted
sample is too small to support precision claims, and no out-of-inventory
natural vowel set was available to measure unknown-vowel false acceptance.

Resonance summaries and target-zone percentages now use only measurements
that pass pitch validity and use calibrated vowel baselines only when their
required formants pass their individual gates. The consistency result reports
the usable-frame percentage as well as the valid-frame count and summary.
Centroid shift remains an acoustic proxy, not an inferred articulatory or
perceptual characteristic.

### Calibration and remaining limitations

On refined synthetic pitch frames, the existing 0.35 voicing heuristic had
precision 1.00 and recall 0.997 on the held-out subset. That subset excludes
frames already rejected by the harmonic gate; it must not be confused with
overall 40.8% pitch acceptance/recall. On held-out formants, precision/recall
at 0.35 were 0.34/0.73 for F1, 0.94/0.54 for F2, and 0.73/0.30 for F3.
No probability calibration is justified. No application reliability
threshold was fitted on the evaluation split.

The final complete unit suite passed **44 tests**. It covers the original
80/125/220/440 Hz cases, low-SNR rejection, missing-fundamental ambiguity,
per-formant bandwidth rejection, formant transitions, and usable-frame
accounting. The expanded synthetic evaluation and calibration plots were
generated under the Stage 4.1 report directory.

Dataset triage found two useful but insufficient resources. The
[LDC TIMIT catalog](https://catalog.ldc.upenn.edu/LDC93S1) describes 16 kHz
microphone speech with hand-verified, time-aligned phonetic and word
transcriptions; access is governed by an LDC user agreement. Those labels do
not provide independently reviewed frame-level F0 or F1/F2/F3 references, so
TIMIT would help activity/segment testing but cannot establish pitch or
formant accuracy. [OpenSLR LibriSpeech](https://www.openslr.org/12) is listed
under CC BY 4.0 and includes read speech and transcripts, but not reference
pitch/formant tracks. Neither corpus was downloaded or added to the manifest:
their current published annotations do not answer the measurement-accuracy
questions, and no new annotations were invented.

No independent licensed speech corpus with suitable reviewed acoustic
references, manually reviewed formant references, natural vowel labels, or
labeled alignment data was available. This stage did
not repeat the one-hour soak, sustained device switching/disconnection, or
packaged executable smoke test; the Stage 4 limitations above still apply.
The high pitch rejection rate and poor F1 reliability are unresolved
production limitations, not evidence that the measurements are accurate
outside the accepted synthetic frames.

## Stage 4.2 — natural-speech references and annotation workflow

The external-recording loader now accepts existing inline JSON annotations or
annotation files listed under `reference_annotations.annotation_sources`.
Use `kind: "pitch_formant"` when the same recording has both acoustic reference
types, and `kind: "segmentation"` for TextGrid-only boundary references.
`python validation/run_evaluation.py --output-dir validation/reports/stage42`
creates `natural-speech-evaluation.json` separately from the synthetic report.
It reports recording and speaker counts, split assignment, pitch and
per-formant error/coverage/rejection summaries, vowel confusion/coverage, and
reviewer disagreement where the required references exist. Per-speaker,
per-vowel, pitch-range, device, and SNR strata are reported only when supported
by labeled observations. Empty groups remain null/zero-count; no results are
filled from Praat, YIN, or synthetic measurements.

### Annotation file formats

- **Praat TextGrid:** import long-format TextGrid files with interval tiers.
  Map tier roles explicitly, for example `speech`, `voicing`, `vowel`, and
  `unknown`, to exact tier names using `tier_roles`. Original tier labels and
  timestamps are retained in the generated manifest. Short-format TextGrids,
  missing mapped tiers, duplicate tier names, and non-interval mapped tiers
  are rejected with an error.
- **Segmentation-only recordings:** use a TextGrid source and map interval
  tiers without adding invented acoustic measurements. Speech, voiced/unvoiced,
  vowel, and unknown/ambiguous tiers are retained separately. Where references
  exist, the natural report compares automatic speech/voicing/vowel candidate
  boundaries by per-recording positive-overlap matching and reports boundary
  error, missed references, and unmatched predictions; it does not call the
  normalized DTW cost a confidence score.
- **CSV:** pitch references use either `start_s,end_s,voiced,f0_hz` or
  `timestamp_s,match_tolerance_s,voiced,f0_hz`. Point pitch annotations require
  an explicit matching tolerance. Formants use
  `start_s,end_s,vowel,f1_hz,f2_hz,f3_hz`, or a timestamp with
  `window_duration_s` (or an explicitly configured
  `default_window_duration_s`). Empty formant cells remain null and are omitted
  from that formant's accuracy denominator; they are not replaced with
  estimates. The importer preserves source rows and does not infer a label for
  a blank vowel.
- Optional `annotation_quality`, `annotation_confidence`,
  `reference_method`, `reviewer_id`, `reviewer_notes`, and
  `review_disagreement` fields are retained. Confidence values are range
  checked but are reviewer annotations, not automatically calibrated
  probabilities. For repeat annotations, provide one row per pseudonymous
  reviewer at the same timestamp/interval. Exact agreement is retained as a
  consensus; differing pitch/voicing labels are excluded from pitch scoring,
  while differing formants are made missing individually. Pairwise reviewer
  disagreement is reported separately from estimator error.

If a corpus contains multiple speakers, every recording must provide a
pseudonymous `speaker_id`, and no speaker may occur in both development and
evaluation. Recording identifiers and speaker identifiers should not contain
personal information. The loader also prevents an audio path from being
reused. The manifest must document source, license/consent, conditions, split,
and annotation method. The imported annotation data remains tied to its source
files and original times.

### Human review procedure

Use Praat or other acoustic software as an inspection and annotation tool, not
as an automatic reference oracle. Reviewers should use the waveform and
spectrum/spectrogram together; inspect candidate formant peaks against the
spectral envelope and mark indistinguishable poles as missing/uncertain.
Annotate voiced and unvoiced regions, speech and vowel boundaries, and mark
ambiguous or out-of-inventory vowels explicitly. Record the method and quality
flag, use pseudonymous reviewer IDs, and retain separate reviewer annotations
before adjudication. Do not silently average disagreements: the importer
retains individual reviewer values, summarizes disagreements, and excludes
unresolved pitch labels from accuracy evaluation. Formant disagreements are
preserved per formant and excluded from that formant's error denominator.

### Stage 4.2 evidence and limitations

The checked-in manifest still contains **zero external recordings**. Therefore
the natural-speech report correctly says `not_evaluated_no_external_references`;
pitch/formant accuracy, speaker/vowel breakdowns, reviewer agreement, and
natural connected-speech resonance are not measured. The report's resonance
and alignment sections remain explicitly not evaluated until manually reviewed
natural phrase boundaries and alignment pairs are supplied. The boundary
evaluator is implemented but has no checked-in natural reference to run on.
No manually reviewed pairwise alignment corpus is present, so automatic MFCC
DTW alignment error and false alignment remain unmeasured.
Natural vowel classification does not borrow synthetic reference centroids;
without natural development references it must remain unknown.

The previously documented TIMIT and LibriSpeech resources provide useful
transcription/segmentation or transcript material, but not the reviewed,
frame-level F0 and F1/F2/F3 references required for acoustic accuracy claims.
No corpus was downloaded and no annotations were fabricated. Synthetic metrics
remain separate from natural-speech results; no production calibration or
natural-speech accuracy claim follows from this importer.

No long-duration live-practice, microphone/playback switching, hardware
disconnection, or packaged-executable runtime test was performed in this
environment. Those hardware-dependent production-readiness items remain open.
