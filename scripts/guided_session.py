"""
Guided session in the terminal: find the band -> check it -> same pulse on all sites?
-> timed recording -> tridosha estimate. Normally started through ../start.py.
"""
import argparse
import os
import re
import shutil
import sys
import time
from datetime import datetime

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [ROOT, HERE]
from classify_session import classify_file  # noqa: E402
from record_session import HEADER, USB_HINTS  # noqa: E402
from pulse_core.live import fsr_status, pulse_check  # noqa: E402

FS = 100
SITES = ("Vata", "Pitta", "Kapha")
FINGERS = ("index", "middle", "ring")
CHECK_WINDOW = 12 * FS          # samples used for one pulse check
SETTLE_S = 5                    # dropped at the start of every recording


NO_RESULT = ("NO RESULT: the sensors show two different heart rates in this recording.\n"
             "Usually another person was holding the band, or one sensor faces outwards.\n"
             "Fix that and record again.")


class BandError(Exception):
    pass


# ---------------------------------------------------------------- where lines come from
class SerialBand:
    """The real band on a USB serial port."""

    def __init__(self, port):
        import serial
        self.error = serial.SerialException
        try:
            self.ser = serial.Serial(port, 115200, timeout=0.2)
        except serial.SerialException as e:
            raise BandError(f"Cannot open {port}. Close the Arduino Serial Monitor (only one program can use\n"
                            f"the port), or unplug and replug the USB cable.\n({e})")
        self.buf = b""

    def restart(self):
        try:
            self.ser.dtr = False
            self.ser.rts = True
            time.sleep(0.2)
            self.ser.reset_input_buffer()
            self.ser.rts = False
        except (self.error, OSError):
            raise BandError("The band was disconnected. Check the USB cable and start again.")
        self.buf = b""

    def lines(self):
        try:
            self.buf += self.ser.read(max(1, self.ser.in_waiting))
        except (self.error, OSError):
            raise BandError("The band was disconnected. Check the USB cable and start again.")
        *out, self.buf = self.buf.split(b"\n")
        return [b.decode("utf-8", "ignore").strip() for b in out]

    def close(self):
        self.ser.close()


class SimBand:
    """Replays an array of samples as if the band sent it (demo and tests)."""

    def __init__(self, data, speed=1.0):
        self.data, self.speed, self.i = np.asarray(data, int), speed, 0

    def restart(self):
        self.i, self.pending = 0, [f"# sensor {k} OK on mux channel {k}" for k in range(3)] + [HEADER]
        self.t0 = time.time()

    def lines(self):
        out, self.pending = self.pending, []
        time.sleep(0.02)
        due = min(len(self.data), int((time.time() - self.t0) * FS * self.speed))
        if self.i >= len(self.data):
            raise BandError("End of the simulated signal.")
        out += [",".join(map(str, r)) for r in self.data[self.i:due]]
        self.i = max(self.i, due)
        return out

    def close(self):
        pass


def demo_data(seconds=400, seed=2):
    from pulse_core.synth import make_session
    s, _ = make_session(duration_s=seconds, seed=seed, motion_bursts=0, force_events=0, dropouts=False)
    t = (np.arange(s.n_samples) * 1e6 / s.fs).astype(int)
    red = s.red if s.red is not None else 0.6 * s.ir
    cols = [t] + [v for c in range(3) for v in (s.ir[c], red[c])] + list(s.fsr)
    return np.column_stack(cols).round()


# ---------------------------------------------------------------- reading
class Stream:
    """Turns lines into rows (10 numbers) and keeps the start-up messages."""

    def __init__(self, band):
        self.band, self.rows, self.notes, self.last = band, [], [], time.time()

    def start(self, timeout=45):
        """Restart the band and wait for its first data line (it sets the LED brightness first)."""
        self.band.restart()
        self.rows, self.notes, ready, t0 = [], [], False, time.time()
        while time.time() - t0 < timeout:
            for ln in self.band.lines():
                if ln.startswith("#"):
                    self.notes.append(ln)
                    if "TCA9548A not found" in ln:
                        raise BandError("The I2C switch (TCA9548A) does not answer. Check its power and the SDA / SCL wires\n"
                                        "(prototype 1: GPIO 21 / 22, prototype 2: GPIO 26 / 25).")
                elif ln.startswith("t_us"):
                    ready = True
                elif ready:
                    self._add(ln)
            if self.rows:
                self.last = time.time()
                return
        raise BandError("The board is connected but does not send Nadi data. Install the firmware\n"
                        "firmware/nadi_tri_sensor with the Arduino IDE (README, section 6).")

    def _add(self, ln):
        p = ln.split(",")
        if len(p) == 10:
            try:
                self.rows.append([int(v) for v in p])
            except ValueError:
                pass

    def poll(self):
        """Read what has arrived; returns the new rows."""
        n = len(self.rows)
        for ln in self.band.lines():
            if ln and ln[0].isdigit():
                self._add(ln)
        if len(self.rows) > n:
            self.last = time.time()
        elif time.time() - self.last > 4:
            raise BandError("The band stopped sending data. Check the USB cable and start again.")
        return self.rows[n:]

    def ir(self, n):
        return np.array(self.rows[-n:], float)[:, [1, 3, 5]].T

    def fsr(self, n=200):
        return np.array(self.rows[-n:], float)[:, [7, 8, 9]].T


# ---------------------------------------------------------------- terminal helpers
def title(s):
    print(f"\n{s}\n" + "-" * len(s), flush=True)


def ask(prompt, default=""):
    try:
        return input(prompt).strip() or default
    except EOFError:
        return default


def show(line):
    """Overwrite the current line in a terminal; print normally when output goes to a file."""
    if sys.stdout.isatty():
        w = shutil.get_terminal_size().columns - 1
        print("\r" + line[:w].ljust(w), end="", flush=True)
    else:
        print(line, flush=True)


def mmss(s):
    return f"{int(s) // 60}:{int(s) % 60:02d}"


def find_port():
    from serial.tools.list_ports import comports
    found = [p.device for p in comports()
             if any(h in f"{p.device} {p.description or ''}".lower() for h in USB_HINTS)]
    if not found:
        raise BandError("No band found on USB.\n"
                        "  - Use a USB cable that carries data (some only charge).\n"
                        "  - Try another USB socket.\n"
                        "  - Windows: install the 'CP210x' USB driver from Silicon Labs (README, section 7).")
    if len(found) == 1:
        return found[0]
    print("More than one USB serial device found:")
    for i, p in enumerate(found, 1):
        print(f"  {i}. {p}")
    pick = ask("Which one is the band? [1]: ", "1")
    return found[int(pick) - 1] if pick.isdigit() and 1 <= int(pick) <= len(found) else found[0]


# ---------------------------------------------------------------- steps
def report_parts(st):
    """Print which parts answered; returns True when all three pulse sensors did."""
    missing = {int(m.group(1)) for n in st.notes if (m := re.search(r"\[FAIL\] sensor (\d)", n))}
    for i in range(3):
        print(f"  pulse sensor {i + 1} ({FINGERS[i]:6s} = {SITES[i]:5s})  "
              + ("NOT FOUND - check its 4 wires and VIN/GND polarity" if i in missing else "OK"))
    if any("ADS1115 not found" in n for n in st.notes):
        print("  force sensors: ADS1115 NOT FOUND - recording works, force is not used")
        return not missing
    for i, s in enumerate(fsr_status(st.fsr())):
        hint = {"ok": "OK", "not connected": "reads 0 (fine if nothing is pressing it)",
                "stuck high": "stuck high - force will not be used"}[s]
        print(f"  force sensor {i + 1} ({FINGERS[i]:6s})          {hint}")
    return not missing


def wait_for_pulse(st, limit=90):
    """
    Live check until the sites agree three times in a row, or ten times (~10 s) once two
    different pulses were seen: a mixed signal can look fine for a moment.
    """
    need, good, t0, n0, nxt, res = 3, 0, time.time(), len(st.rows), CHECK_WINDOW, None
    while True:
        st.poll()
        have = len(st.rows) - n0
        if have < nxt:
            if have < CHECK_WINDOW:
                if have % 100 < 5:
                    show(f"  measuring... {max(0, (CHECK_WINDOW - have)) // FS + 1:2d} s")
            continue
        nxt = have + FS
        res = pulse_check(st.ir(CHECK_WINDOW), FS, SITES)
        good = good + 1 if res["ok"] else 0
        if res["message"].startswith("two different"):
            need = 10
        rates = "  ".join(f"{n} {b:3.0f}" if q >= 0.35 else f"{n}  --" for n, _, b, q in res["sites"])
        show(f"  {rates}  bpm | {res['message'].split(' - ')[0]}")
        if good >= need or time.time() - t0 > limit:
            print()
            res["ok"] = good >= need
            return res


def record(st, seconds, path):
    """
    Timed recording with a progress line. Returns (samples saved, mixed): mixed = stopped
    because the sites showed two different heart rates for about 20 s.
    """
    want, saved, nxt, info, bad = int(seconds * FS), 0, 0, "", 0
    f = open(path, "w") if path else None
    if f:
        f.write(HEADER + "\n")
    try:
        while saved < want:
            for r in st.poll():
                if saved < want:
                    if f:
                        f.write(",".join(map(str, r)) + "\n")
                    saved += 1
            if saved >= nxt:
                nxt = saved + FS
                if saved >= CHECK_WINDOW and (saved // FS) % 3 == 0:
                    c = pulse_check(st.ir(CHECK_WINDOW), FS, SITES)
                    info = f"heart rate {c['bpm']:.0f}" if c["ok"] else c["message"].split(" - ")[0]
                    bad = bad + 1 if c["message"].startswith("two different") else 0
                k = int(24 * saved / want)
                show(f"  [{'#' * k}{'.' * (24 - k)}] {mmss(saved / FS)} / {mmss(seconds)}   "
                     f"left {mmss((want - saved) / FS)}   {info}")
                if bad >= 7:
                    print()
                    return saved, True
    except KeyboardInterrupt:
        print("\n  Stopped early.")
    except BandError as e:               # keep what was recorded so far
        print(f"\n  PROBLEM: {e}")
    finally:
        if f:
            f.close()
    print()
    return saved, False


def two_people_share(path):
    """Share of a saved recording in which the sites show two different heart rates."""
    a = np.loadtxt(path, delimiter=",", skiprows=1)[:, [1, 3, 5]].T
    checks = [pulse_check(a[:, i:i + CHECK_WINDOW], FS, SITES)["message"]
              for i in range(0, a.shape[1] - CHECK_WINDOW + 1, 6 * FS)]
    return float(np.mean([m.startswith("two different") for m in checks])) if checks else 0.0


def result(path):
    """Print the tridosha estimate, unless two pulses are mixed in the recording."""
    share = two_people_share(path)
    if share > 0.25:
        print(f"\n{NO_RESULT}")
        return False
    out = classify_file(path, skip=SETTLE_S)
    if out.quality == "insufficient":
        return False
    print("\n" + "=" * 62)
    print(f"  ESTIMATE: {out.dominant.upper()}      "
          + "   ".join(f"{d.capitalize()} {out.composition[d]:.0f} %" for d in ("vata", "pitta", "kapha")))
    print(f"  based on {len(out.evidence)} of 4 pulse rules"
          + ("  ->  WEAK, please record again" if len(out.evidence) < 3 else ""))
    print("  Research estimate only. Not validated, not a diagnosis.")
    print("=" * 62)
    return True


def session(st, a, demo=False):
    if demo:
        name = "DEMO"
        print("DEMO: simulated pulse, no band needed. The result means nothing.")
    else:
        name = a.name or ask("Name or code of the person [anon]: ", "anon")
        name = re.sub(r"[^A-Za-z0-9-]+", "-", name).strip("-") or "anon"

    title("Step 1 of 4   Put on the band")
    print("  - Sensors on the thumb side of the wrist, where you can feel the pulse.\n"
          "  - Index sensor nearest the hand; glass side of every sensor on the skin.\n"
          "  - Strap snug but not tight. Rest the arm on a table, palm up.\n"
          "  - From now on nobody else touches the band. Do not talk or move.")
    if not demo:
        ask("  Press Enter when ready... ")

    title("Step 2 of 4   Checking the band")
    print("  starting (about 15 s)...", flush=True)
    st.start()
    t_end = len(st.rows) + 2 * FS
    while len(st.rows) < t_end:
        st.poll()
    report_parts(st)

    title("Step 3 of 4   Same pulse on every sensor?")
    while True:
        res = wait_for_pulse(st, a.check_limit)
        if res["ok"]:
            print(f"  GOOD - {res['message']}, about {res['bpm']:.0f} bpm")
            break
        print(f"  NOT READY: {res['message']}")
        if demo:
            return 1
        pick = ask("  Adjust the band, then press Enter to check again (r = record anyway, q = quit): ").lower()
        if pick == "q":
            return 1
        if pick == "r":
            break
        st.start()                       # the band may have moved: set the LED brightness again

    title(f"Step 4 of 4   Recording {mmss(a.seconds + SETTLE_S)} - keep still (Ctrl+C stops early)")
    folder = os.path.join(ROOT, "data", "demo" if demo else "sessions")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{name}_rest_{datetime.now():%Y%m%d_%H%M%S}.csv")
    n, mixed = record(st, a.seconds + SETTLE_S, path)
    print(f"  saved: {os.path.relpath(path, ROOT)}")
    if mixed:
        print(f"\n{NO_RESULT}")
        return 1
    if n < (30 + SETTLE_S) * FS:
        print("  Too short for a result: at least 30 s are needed, 2 minutes are better.")
        return 1

    title("Result")
    ok = result(path)
    if demo:
        print("\nDEMO: this was a simulated pulse, not a person.")
    return 0 if ok else 1


def check(st):
    print("Starting the band (about 15 s)...", flush=True)
    st.start()
    t0, n0 = time.time(), len(st.rows)
    while time.time() - t0 < 3:
        st.poll()
    rate = (len(st.rows) - n0) / (time.time() - t0)
    title("Parts")
    ok = report_parts(st)
    print(f"  data rate {rate:.0f} per second (should be 100)")
    title("Touch test (30 s): put one finger on each sensor in turn")
    t0, seen = time.time(), set()
    while time.time() - t0 < 30 and len(seen) < 3:
        st.poll()
        on = [i for i, x in enumerate(np.median(st.ir(50), axis=1)) if x > 15000]
        seen.update(on)
        show("  " + "   ".join(f"sensor {i + 1}: {'TOUCHED' if i in on else 'seen' if i in seen else '-'}" for i in range(3)))
    print("\n  " + ("All three sensors see a finger." if len(seen) == 3 else
                    "Not seen: " + ", ".join(f"sensor {i + 1}" for i in range(3) if i not in seen)))
    return 0 if ok and len(seen) == 3 else 1


def main():
    ap = argparse.ArgumentParser(prog="start.py", description="Record one person with the Nadi band and show the result.")
    ap.add_argument("what", nargs="?", default="record", choices=["record", "check", "demo", "result"])
    ap.add_argument("file", nargs="?", help="recording to show again (with 'result')")
    ap.add_argument("--name", help="name or code of the person")
    ap.add_argument("--seconds", type=int, default=120, help="recording length (default 120)")
    ap.add_argument("--port", help="serial port, only if it is not found automatically")
    ap.add_argument("--check-limit", type=int, default=90, help=argparse.SUPPRESS)
    ap.add_argument("--replay", help=argparse.SUPPRESS)              # test: a saved CSV instead of the band
    ap.add_argument("--speed", type=float, default=1.0, help=argparse.SUPPRESS)
    a = ap.parse_args()

    print("NADI BAND")
    if a.what == "result":
        if not a.file or not os.path.exists(a.file):
            sys.exit("Give a recording: python start.py result data/sessions/NAME_rest_....csv")
        sys.exit(0 if result(a.file) else 1)
    band = None
    try:
        if a.what == "demo":
            band = SimBand(demo_data(a.seconds + 200), a.speed)
        elif a.replay:
            band = SimBand(np.loadtxt(a.replay, delimiter=",", skiprows=1), a.speed)
        else:
            port = a.port or find_port()
            print(f"Band found on {port}")
            band = SerialBand(port)
        st = Stream(band)
        code = check(st) if a.what == "check" else session(st, a, demo=a.what == "demo")
    except BandError as e:
        print(f"\nPROBLEM: {e}")
        code = 1
    except KeyboardInterrupt:
        print("\nStopped.")
        code = 1
    finally:
        if band:
            band.close()
    sys.exit(code)


if __name__ == "__main__":
    main()
