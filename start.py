"""
Nadi band - the only command you need.

    python start.py                    record one person and show the result
    python start.py check              test the band: which parts answer
    python start.py demo               try the program without a band (simulated pulse)
    python start.py result FILE.csv    show the result of a saved recording again

The first run creates a private Python environment (.venv) in this folder and installs
the packages listed in requirements.txt. That needs internet once; later runs do not.
"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
VENV = os.path.join(ROOT, ".venv")
PY = os.path.join(VENV, "Scripts", "python.exe") if os.name == "nt" else os.path.join(VENV, "bin", "python")
REQ = os.path.join(ROOT, "requirements.txt")
STAMP = os.path.join(VENV, "installed.txt")        # copy of requirements.txt once it is installed


def setup():
    with open(REQ) as f:
        want = f.read()
    if os.path.exists(PY) and os.path.exists(STAMP):
        with open(STAMP) as f:
            if f.read() == want:
                return
    print("First run: setting up (a few minutes, needs internet)...", flush=True)
    if not os.path.exists(PY):
        subprocess.check_call([sys.executable, "-m", "venv", VENV])
    try:
        subprocess.check_call([PY, "-m", "pip", "install", "--quiet", "--disable-pip-version-check", "-r", REQ])
    except subprocess.CalledProcessError:
        sys.exit("\nCould not install the packages. Check the internet connection and run the command again.")
    with open(STAMP, "w") as f:
        f.write(want)
    print("Setup done.\n", flush=True)


if __name__ == "__main__":
    if sys.version_info < (3, 10):
        sys.exit(f"Python 3.10 or newer is needed (this is {sys.version.split()[0]}). Get it from https://www.python.org/downloads/")
    setup()
    child = subprocess.Popen([PY, os.path.join(ROOT, "scripts", "guided_session.py"), *sys.argv[1:]])
    while True:
        try:
            sys.exit(child.wait())
        except KeyboardInterrupt:      # Ctrl+C is for the recording, which then ends normally
            pass
