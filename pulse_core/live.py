"""
Checks on the live signal before and during a recording.

`pulse_check` answers one question: do the three sites show the same heart? A second
person holding the band, or a sensor facing outwards, puts a different heart rate on
one site, and nothing after that point can repair the recording.
"""
import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt

SKIN_IR = 15000            # IR level below this = nothing on the sensor (skin gives ~50 000)
FSR_RANGE = (50, 16000)    # ADS1115 counts (0.125 mV each); outside = not connected / stuck near full scale


def heart_rate(ir, fs=100.0):
    """(bpm, strength 0..1) of one site from the autocorrelation of ~12-15 s of raw IR."""
    x = np.asarray(ir, float)
    y = sosfiltfilt(butter(3, [0.7, 8.0], "band", fs=fs, output="sos"), x / max(x.mean(), 1.0) - 1)
    sd = np.std(y)
    if sd < 1e-9:
        return np.nan, 0.0
    y = np.clip(y, -3 * sd, 3 * sd)
    n = len(y)
    r = np.correlate(y, y, "full")[n - 1:]
    r = r / r[0] * n / (n - np.arange(n))
    lo, hi = int(fs * 60 / 160), int(fs * 60 / 42)
    k, _ = find_peaks(r[lo:hi])
    if not len(k):
        return np.nan, 0.0
    k = k + lo
    best = k[np.argmax(r[k])]
    first = k[r[k] >= 0.9 * r[best]][0]        # the shortest period that repeats as well as the best one
    return 60.0 * fs / first, float(np.clip(r[first], 0, 1))


def same_rate(a, b, tol=0.08):
    """Equal heart rates, also when one site was read at half or double rate."""
    return any(abs(a * m - b) <= tol * b for m in (0.5, 1.0, 2.0))


def pulse_check(ir, fs=100.0, names=("Vata", "Pitta", "Kapha")):
    """
    ir: (3, N) raw IR. Returns dict(ok, message, bpm, sites=[(name, level, bpm, strength)]).
    ok needs a clear pulse on at least two sites and no clear site that disagrees.
    """
    sites = []
    for name, x in zip(names, ir):
        level = float(np.median(x))
        bpm, strength = heart_rate(x, fs) if level >= SKIN_IR else (np.nan, 0.0)
        sites.append((name, level, bpm, strength))
    out = {"ok": False, "sites": sites, "bpm": np.nan}
    off = [s[0] for s in sites if s[1] < SKIN_IR]
    clear = [s for s in sites if s[3] >= 0.35]
    if off:
        out["message"] = "no skin contact on " + ", ".join(off)
    elif len(clear) < 2:
        out["message"] = "pulse too weak - stay still, or move the sensors onto the artery"
    else:
        ref = max(clear, key=lambda s: s[3])
        odd = [s[0] for s in clear if not same_rate(s[2], ref[2])]
        if odd:
            out["message"] = "two different pulses - nobody else may touch the band, sensors must face the skin"
        else:
            out.update(ok=True, bpm=ref[2], message="same pulse on " + ", ".join(s[0] for s in clear))
    return out


def fsr_status(fsr):
    """Per site 'ok', 'not connected' or 'stuck high' from (3, N) raw ADS1115 counts."""
    med = np.median(np.asarray(fsr, float), axis=1)
    return ["not connected" if m < FSR_RANGE[0] else "stuck high" if m > FSR_RANGE[1] else "ok" for m in med]
