"""
Stage 2 - multi-channel heart-rate tracking.

The rest of the pipeline adapts its filters to the subject's *own* heart rate,
so HR has to be estimated before any beat is detected. Approach (in the spirit
of TROIKA / JOSS spectral peak tracking, Zhang et al. 2015):

1. Short-time spectra (8 s windows, 1 s hop) of every optical channel.
2. Each window is winsorised at +-3 robust SDs so transients (force steps,
   motion spikes) cannot dominate; then harmonic summation: P(f) + 0.5 P(2f) + 0.33 P(3f), so a pulse whose energy
   sits in its harmonics (sharp upstroke, strong dicrotic notch) still votes for
   the right fundamental.
3. Channel fusion: the three sensors sit on the same radial artery, so the cardiac
   peak is common to all of them while most noise is not. Normalised spectra are
   averaged, weighted by each channel's spectral peakiness and valid-sample fraction.
4. Viterbi decoding over windows with a penalty on HR jumps, which gives a smooth
   physiologically plausible track instead of jumping to motion peaks.
"""
from dataclasses import dataclass

import numpy as np

from .preprocess import bandpass


@dataclass
class HRTrack:
    t: np.ndarray           # window centres, s
    hr_bpm: np.ndarray
    confidence: np.ndarray  # 0..1, share of fused spectral power near the chosen HR

    def at(self, t_s):
        """HR (bpm) interpolated at arbitrary times."""
        return np.interp(t_s, self.t, self.hr_bpm)

    def per_sample(self, n, fs):
        return self.at(np.arange(n) / fs)

    @property
    def median_hz(self):
        return float(np.median(self.hr_bpm)) / 60.0


def _acf(seg):
    """Normalised (unbiased) autocorrelation of one window."""
    x = seg - seg.mean()
    n = len(x)
    ac = np.fft.irfft(np.abs(np.fft.rfft(x, 2 * n)) ** 2)[:n]
    return ac / (ac[0] + 1e-12) * n / np.maximum(n - np.arange(n), 1)


def octave_margin(x, fs, hr_bpm, starts, win):
    """
    Median over windows and channels of r(2T) - r(T), T = tracked beat period.
    A pulse with a strong second wave puts most spectral power at 2 x HR, so the spectral
    tracker can lock there; but the signal repeats only once per TRUE beat. Locked at
    2 x HR, r(T) (half a real beat) is low and r(2T) (one real beat) is high: margin > 0.
    Tracked correctly, r(T) >= r(2T): margin <= 0.
    """
    out = []
    for c in range(x.shape[0]):
        for k, s in enumerate(starts):
            ac = _acf(x[c, s:s + win])
            T = fs * 60.0 / hr_bpm[k]
            if 2 * T < win - 1:
                out.append(np.interp(2 * T, np.arange(win), ac) - np.interp(T, np.arange(win), ac))
    return float(np.median(out)) if out else 0.0


def _harmonic_spectrum(seg, fs, freqs, clip_k=3.0, subharmonic_kappa=0.0):
    # winsorise at +-k robust SDs: force steps / motion spikes are broadband and
    # would otherwise flood the spectrum, while the periodic pulse is barely touched
    med = np.median(seg)
    sd = 1.4826 * np.median(np.abs(seg - med)) + 1e-12
    seg = np.clip(seg, med - clip_k * sd, med + clip_k * sd)
    seg = (seg - seg.mean()) * np.hanning(len(seg))
    nfft = int(2 ** np.ceil(np.log2(max(len(seg), fs * 60 / 0.5))))  # ~0.5 bpm bins
    spec = np.abs(np.fft.rfft(seg, nfft)) ** 2
    f = np.fft.rfftfreq(nfft, 1 / fs)
    p = lambda ff: np.interp(ff, f, spec, right=0.0)
    p1, p2 = p(freqs), p(2 * freqs)
    score = p1 + 0.5 * p2 + 0.33 * p(3 * freqs)
    if subharmonic_kappa > 0:
        # Half-rate guard: a candidate at f0/2 collects votes from the true beat at its
        # own 2nd harmonic. Penalise candidates whose own fundamental is very weak
        # (below kappa x their 2nd harmonic). kappa = 1 over-corrects: pulses with a
        # strong reflected wave then lock to 2 x HR (report/experiments/exp8).
        score = score * np.minimum(1.0, p1 / (subharmonic_kappa * p2 + 1e-12))
    return score


def track_heart_rate(signals, fs, valid=None, hr_range=(40, 180), win_s=8.0, step_s=1.0,
                     max_jump_bpm_per_s=8.0, subharmonic_kappa=0.0, octave_check=0.25):
    """
    signals : (C, N) pulsatile signals (any scale; each channel is normalised)
    valid   : (C, N) bool, optional
    subharmonic_kappa : half-rate guard strength, 0 = off (default). 0.25 fixed the simulated
        half-rate lock without harm on unseen subjects, but moved one real 3-sensor session
        the wrong way, so it stays off until checked against an ECG reference.
    octave_check : double-rate guard. If the track's octave_margin exceeds this, the track
        sits on the pulse's second harmonic and is decoded again below 0.75 x its median.
        0 = off. Found on the real wristband (2026-12-11, report/experiments/exp10).
    """
    signals = np.atleast_2d(signals)
    C, N = signals.shape
    valid = np.ones_like(signals, bool) if valid is None else np.atleast_2d(valid)
    x = bandpass(signals, fs, 0.5, min(8.0, 0.45 * fs))

    bpm_grid = np.arange(hr_range[0], hr_range[1] + 0.5, 0.5)
    freqs = bpm_grid / 60.0
    win = int(min(win_s, N / fs) * fs)
    step = int(step_s * fs)
    starts = np.arange(0, N - win + 1, step) if N > win else np.array([0])

    obs = np.zeros((len(starts), len(freqs)))
    for k, s in enumerate(starts):
        fused = np.zeros(len(freqs))
        for c in range(C):
            vfrac = valid[c, s:s + win].mean()
            if vfrac < 0.5:
                continue
            spec = _harmonic_spectrum(x[c, s:s + win], fs, freqs, subharmonic_kappa=subharmonic_kappa)
            tot = spec.sum()
            if tot <= 0:
                continue
            spec /= tot
            peakiness = spec.max() * len(spec)  # 1 = flat, large = one clear peak
            fused += spec * vfrac * np.log1p(peakiness)
        obs[k] = fused / fused.sum() if fused.sum() > 0 else 1.0 / len(freqs)

    hr = bpm_grid[_viterbi(obs, bpm_grid, max_jump_bpm_per_s * step_s)]
    if octave_check > 0 and octave_margin(x, fs, hr, starts, win) > octave_check:
        lower = bpm_grid < 0.75 * np.median(hr)
        if lower.any():
            hr2 = bpm_grid[_viterbi(np.where(lower, obs, obs * 1e-3), bpm_grid, max_jump_bpm_per_s * step_s)]
            if octave_margin(x, fs, hr2, starts, win) < octave_margin(x, fs, hr, starts, win):
                hr = hr2
    band = np.abs(bpm_grid[None, :] - hr[:, None]) <= 4.0
    conf = (obs * band).sum(axis=1)
    centres = (starts + win / 2) / fs
    return HRTrack(centres, hr, conf)


def _viterbi(obs, bpm_grid, sigma):
    """Most likely HR path: log-emission + Gaussian log-transition on HR change."""
    d = bpm_grid[:, None] - bpm_grid[None, :]
    log_trans = -0.5 * (d / sigma) ** 2
    log_obs = np.log(obs + 1e-12)
    score = log_obs[0].copy()
    back = np.zeros(obs.shape, int)
    for k in range(1, len(obs)):
        cand = score[:, None] + log_trans  # prev x next
        back[k] = np.argmax(cand, axis=0)
        score = cand[back[k], np.arange(len(bpm_grid))] + log_obs[k]
    path = np.zeros(len(obs), int)
    path[-1] = int(np.argmax(score))
    for k in range(len(obs) - 1, 0, -1):
        path[k - 1] = back[k, path[k]]
    return path
