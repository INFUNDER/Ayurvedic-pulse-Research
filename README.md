# Nadi Band

A wristband that records the pulse at the three Nadi Pariksha sites (Vata, Pitta,
Kapha) and shows a tridosha estimate in the terminal.

**Printable guide with pictures: [docs/Nadi_Band_Guide.pdf](docs/Nadi_Band_Guide.pdf)**

> **Research prototype.** The dosha result comes from rules based on classical
> descriptions (speed, rhythm, upstroke, strongest finger). It has **not** been
> validated against a vaidya and is **not** a medical diagnosis.

| Step | How often |
|---|---|
| [1. Install Python](#1-install-python) | once |
| [2. Get this project](#2-get-this-project) | once |
| [3. Test the band](#3-test-the-band) | once, or when something seems wrong |
| [4. Record a person](#4-record-a-person) | every person |
| [5. Read the result](#5-read-the-result) | every person |
| [6. Install the firmware](#6-install-the-firmware-only-for-a-new-or-erased-board) | only for a new or erased board |
| [7. If something does not work](#7-if-something-does-not-work) | when needed |

## 1. Install Python

Install Python 3.10 or newer from <https://www.python.org/downloads/>.
On **Windows**, tick **"Add python.exe to PATH"** in the first window of the installer.

## 2. Get this project

Open <https://github.com/INFUNDER/Ayurvedic-pulse-Research>, press the green **Code**
button, choose **Download ZIP**, and unzip it. (Or `git clone` the same address.)

Open a terminal **in that folder**:

- **Windows:** open the folder, click the address bar, type `cmd`, press Enter.
- **Mac:** open Terminal, type `cd ` (with a space), drag the folder into the window, press Enter.

Try the program without the band:

```bash
python start.py demo
```

On a **Mac**, type `python3` instead of `python` in every command here.

The first run takes a few minutes: it installs what it needs into this folder and
needs internet. Later runs start at once and work offline.

## 3. Test the band

Connect the band with a USB **data** cable (some cables only charge). Then:

```bash
python start.py check
```

It lists every sensor as `OK` or `NOT FOUND`, then asks you to touch each sensor with
one finger.

**If any part gets hot, unplug the USB cable at once.** A sensor heats up when its VIN
and GND wires are swapped.

## 4. Record a person

```bash
python start.py
```

The program leads you through four steps:

1. **Put on the band.** Sensors go on the thumb side of the wrist, where the pulse can be
   felt. The index (Vata) sensor is nearest the hand, then middle (Pitta), then ring (Kapha).
   The glass side touches the skin. The strap is snug, not tight. The arm rests on a table.
2. **Checking the band.** Shows which sensors answer.
3. **Same pulse on every sensor?** Recording starts only when the sensors agree on one heart
   rate. If they do not, someone else is touching the band or a sensor faces outwards.
4. **Recording.** The time is shown while it runs:

   ```text
   [############............] 1:02 / 2:05   left 1:02   heart rate 65
   ```

   Sit still and do not talk. `Ctrl+C` stops early; at least 30 seconds are needed.

The result appears by itself. The recording is saved in `data/sessions/`, on this
computer only.

| Command | What it does |
|---|---|
| `python start.py` | record one person and show the result |
| `python start.py --name P01 --seconds 180` | the same, with the name and length given |
| `python start.py check` | test the band |
| `python start.py demo` | try the program without a band |
| `python start.py result data/sessions/FILE.csv` | show a saved recording again |

Use a code such as `P01` instead of a real name if the recordings will be shared.

## 5. Read the result

```text
==============================================================
  ESTIMATE: KAPHA      Vata 20 %   Pitta 32 %   Kapha 48 %
  based on 4 of 4 pulse rules
  Research estimate only. Not validated, not a diagnosis.
==============================================================
```

| Rule | What is measured | Points to |
|---|---|---|
| Vega (speed) | heart rate | fast = Vata, moderate = Pitta, slow = Kapha |
| Tala (rhythm) | how much the time between beats varies | irregular = Vata, steady = Kapha or Pitta |
| Gati (movement) | how quickly each beat rises | sharp = Pitta, slow and broad = Kapha |
| Sthana (place) | which site has the strongest pulse for its pressure | index = Vata, middle = Pitta, ring = Kapha |

- **Two names**, such as `VATA-PITTA`: the top two are within 8 points of each other.
- **`WEAK, please record again`**: only one or two rules could be used.
- **`shape distorted`**: usually that sensor is strapped too tightly. Loosen it and repeat.
- **`NO RESULT`** or **`No estimate`**: the recording was not clean enough. Nothing is guessed.

Record the same person two or three times. The estimate can change between recordings,
mainly with strap pressure.

## 6. Install the firmware (only for a new or erased board)

A band that passes `python start.py check` already has the firmware. Skip this section.

1. Install the Arduino IDE from <https://www.arduino.cc/en/software>.
2. **Settings** (Mac) or **File > Preferences** (Windows) > *Additional boards manager URLs*:
   `https://raw.githubusercontent.com/espressif/arduino-esp32/gh-pages/package_esp32_index.json`
3. **Tools > Board > Boards Manager**: search `esp32`, install **esp32 by Espressif Systems**,
   version **3.3.11**. This is a large download (about 1.7 GB).
4. **Tools > Manage Libraries**: install
   **SparkFun MAX3010x Pulse and Proximity Sensor Library** and **Adafruit ADS1X15**
   (choose *Install all* when asked about dependencies).
5. **File > Open**: `firmware/nadi_tri_sensor/nadi_tri_sensor.ino`.
6. **Tools > Board > esp32 > ESP32 Dev Module**, and **Tools > Port**: the USB port of the band.
7. Press **Upload** (the arrow). If it stops at `Connecting....`, hold the **BOOT** button on
   the ESP32 until the upload starts.
8. Close the Serial Monitor and run `python start.py check`.

The same firmware works on both prototypes; it finds the I2C pins by itself.

| | Prototype 1 | Prototype 2 |
|---|---|---|
| SDA | GPIO 21 | GPIO 26 |
| SCL | GPIO 22 | GPIO 25 |

All other wires are the same: see [docs/Wiring_Map.pdf](docs/Wiring_Map.pdf).
`firmware/hw_check` is a second sketch that prints raw readings of every part, for finding
wiring faults. Upload `nadi_tri_sensor` again afterwards.

## 7. If something does not work

| What you see | What to do |
|---|---|
| `python` is not recognised | Windows: reinstall Python with "Add python.exe to PATH" ticked, or type `py` instead. Mac: type `python3`. |
| `No band found on USB` | Try another cable (it must carry data) and another USB socket. Windows: install the **CP210x** driver from [Silicon Labs](https://www.silabs.com/developer-tools/usb-to-uart-bridge-vcp-drivers). |
| `Cannot open ...` | Close the Arduino Serial Monitor. Only one program can use the port. |
| `does not send Nadi data` | The firmware is missing: section 6. |
| `The I2C switch (TCA9548A) does not answer` | Check its power and its SDA and SCL wires. |
| `pulse sensor N NOT FOUND` | Unplug USB, then check the four wires of that sensor. Make sure VIN and GND are not swapped. |
| `no skin contact on ...` | That sensor does not touch the skin, or faces outwards. |
| `two different pulses` | Nobody else may hold the band. Every glass side must face the wrist. |
| `pulse too weak` | Move the sensors until they sit over the pulse, and keep still. |
| `force sensor N stuck high` | The recording still works. Force and the Sthana rule are left out. Check the 10 kOhm resistor from that input to GND, and that nothing presses the sensor. |
| `reads 0 (fine if nothing is pressing it)` | Normal without pressure. If it stays 0 with the band on, check that force sensor's wires. |

## For developers

```text
start.py                    the one command: sets up .venv, then runs the guided session
scripts/guided_session.py   the four steps in the terminal
scripts/record_session.py   plain recorder with an optional live quality monitor
scripts/classify_session.py recording -> clean beats -> features -> tridosha estimate
scripts/analyze_session.py  figure and feature table for one recording
scripts/train_dosha_model.py  train on labelled sessions (data/dosha_labels_template.csv)
scripts/benchmark_denoising.py, fetch_vitaldb.py   denoiser benchmark
pulse_core/                 the signal pipeline (live.py = checks during a recording)
firmware/nadi_tri_sensor/   ESP32 firmware: 3 x MAX30102 + 3 x FSR at 100 Hz
firmware/hw_check/          wiring test sketch
docs/                       guide and wiring map
```

```text
raw IR -> AC/DC (%) -> heart-rate track f0 -> FSR force cancel -> high-pass 0.5 f0 -> wavelet -> low-pass 8 f0
       -> beat detection -> beat quality gate -> average beat -> features -> tridosha rules
```

Tests: `python tests/test_pipeline.py` (inside `.venv`).
With labelled sessions (a vaidya's V/P/K split or the CCRAS prakriti scale),
`scripts/train_dosha_model.py` writes `models/dosha_model.json`, which then replaces the rules.

Benchmark on 20 synthetic subjects and 6 VitalDB pulses with added noise (mean, moderate / heavy):

| | Fixed band-pass (v1) | This pipeline |
|---|---|---|
| kept beats that are really clean, synthetic | 90 / 83 % | **99.8 / 99.6 %** |
| kept beats that are really clean, VitalDB | 92 / 83 % | **100 / 99.7 %** |
| heart-rate error, synthetic | 4.0 / 5.6 bpm | **0.8 / 0.9 bpm** |
| heart-rate error, VitalDB | 1.0 / 2.5 bpm | **0.4 / 0.5 bpm** |
| beats kept, synthetic | 105 / 107 % (includes false beats) | 88 / 77 % |
| beats kept, VitalDB | 101 / 103 % (includes false beats) | 83 / 67 % |

Method, limits and real-data findings: [RESEARCH.md](RESEARCH.md).
