"""
Record a session from the wristband (firmware/nadi_tri_sensor) to CSV, with an
optional live quality monitor.

    python scripts/record_session.py                    # auto-detect port, log until Ctrl+C
    python scripts/record_session.py --monitor          # + live HR / beat quality every 2 s
    python scripts/record_session.py --subject S01 --protocol sweep --duration 90

On connect the board is restarted (unless --no-reset), so the LED auto-gain runs
with the band already on the wrist. Put the band on BEFORE starting.

Files go to data/sessions/<subject>_<protocol>_<YYYYmmdd_HHMMSS>.csv in the
v2 format that pulse_core.io.load_session reads.
"""
import argparse
import os
import sys
import time
from collections import deque
from datetime import datetime

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pulse_core import PipelineState, run_pipeline  # noqa: E402
from pulse_core.io import CHANNELS, from_arrays  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HEADER = "t_us,ir_vata,red_vata,ir_pitta,red_pitta,ir_kapha,red_kapha,fsr_vata,fsr_pitta,fsr_kapha"
USB_HINTS = ("usbserial", "usbmodem", "uart", "ch340", "cp210", "slab", "wchusb")
NO_CONTACT_IR = 5000      # IR DC below this = nothing on the sensor (skin gives ~20 000+)


def find_port():
    import serial.tools.list_ports
    ports = list(serial.tools.list_ports.comports())
    for p in ports:
        if any(h in (p.device + " " + (p.description or "")).lower() for h in USB_HINTS):
            return p.device
    return ports[0].device if ports else None


def contact_line(buf):
    ir = np.median(np.array(buf, float)[-100:, [1, 3, 5]], axis=0)
    off = [CHANNELS[i] for i in range(3) if ir[i] < NO_CONTACT_IR]
    return ("NO SKIN CONTACT on " + ", ".join(off)) if off else ""


def monitor_line(buf, fs, state):
    arr = np.array(buf, float)  # (N, 10)
    ir = arr[:, [1, 3, 5]].T
    fsr = arr[:, [7, 8, 9]].T
    res = run_pipeline(from_arrays(ir, fs, fsr=fsr, channels=CHANNELS), state=state)
    parts = [f"HR {np.median(res.hr_track.hr_bpm):5.1f}"]
    for ch in res.channels:
        f = ch.features
        parts.append(f"{ch.name[:5]}: ok {100 * ch.acceptance:3.0f}% PI {f.get('perfusion_index_pct', np.nan):4.2f}% "
                     f"F {np.median(fsr[CHANNELS.index(ch.name)]):5.0f}")
    return " | ".join(parts)


def record(port=None, subject="anon", protocol="rest", duration=0.0, monitor=False, window=12.0,
           baud=115200, reset=True, out_dir=None):
    """Record one session; returns the CSV path (None if no samples arrived)."""
    import serial
    port = port or find_port()
    if not port:
        sys.exit("No serial port found - is the ESP32 plugged in?")
    out_dir = out_dir or os.path.join(ROOT, "data", "sessions")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{subject}_{protocol}_{datetime.now():%Y%m%d_%H%M%S}.csv")

    ser = serial.Serial(port, baud, timeout=1.0)
    if reset:  # pulse EN: the firmware restarts and re-runs the LED auto-gain on the worn band
        ser.dtr = False
        ser.rts = True
        time.sleep(0.2)
        ser.rts = False
        ser.reset_input_buffer()  # drop lines sent before the restart (old timestamps)
        print(f"Connected to {port}, restarting the board (keep the band on and stay still)...")
    else:
        print(f"Connected to {port}.")
    fs = 100.0
    buf = deque(maxlen=int(window * fs))
    state = PipelineState()
    n = 0
    t0 = last_print = None
    started = not reset  # after a restart, keep data only once the fresh column header arrives
    with open(path, "w") as f:
        f.write(HEADER + "\n")
        try:
            while True:
                line = ser.readline().decode("utf-8", errors="ignore").strip()
                if not line:
                    continue
                if line.startswith("#"):
                    print(line)
                    if line.startswith("# fs="):
                        fs = float(line.split("=")[1])
                        buf = deque(maxlen=int(window * fs))
                    continue
                parts = line.split(",")
                if line.startswith("t_us"):
                    started = True
                    continue
                if not started or len(parts) != 10:
                    continue
                f.write(line + "\n")
                n += 1
                buf.append([float(p) for p in parts])
                now = time.time()
                if t0 is None:  # the clock starts with the first sample, not with the reset
                    t0 = last_print = now
                if now - last_print >= 2.0:
                    last_print = now
                    status = f"[{now - t0:6.1f}s] {n / (now - t0):5.1f} Hz"
                    warn = contact_line(buf)
                    if warn:
                        status += " | " + warn
                    elif monitor and len(buf) == buf.maxlen:
                        try:
                            status += " | " + monitor_line(buf, fs, state)
                        except Exception as e:  # never let the monitor kill the recording
                            status += f" | monitor error: {e}"
                    print(status, flush=True)
                    f.flush()
                if duration and now - t0 >= duration:
                    break
        except KeyboardInterrupt:
            pass
    ser.close()
    print(f"\nSaved {n} samples to {path}")
    return path if n else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--subject", default="anon")
    ap.add_argument("--protocol", default="rest", help="e.g. rest, sweep (pressure calibration), posture")
    ap.add_argument("--duration", type=float, default=0, help="seconds; 0 = until Ctrl+C")
    ap.add_argument("--monitor", action="store_true")
    ap.add_argument("--window", type=float, default=12.0, help="monitor window, s")
    ap.add_argument("--no-reset", action="store_true", help="don't restart the board on connect")
    a = ap.parse_args()
    record(a.port, a.subject, a.protocol, a.duration, a.monitor, a.window, a.baud, not a.no_reset)


if __name__ == "__main__":
    main()
