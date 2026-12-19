# ── KAGGLE APPLIO SETUP + TRAIN ──────────────────────────────────────────────
# Cell 1: Install Applio
# Run once per session. Takes ~3 minutes.

import os, subprocess, sys

APPLIO = "/kaggle/working/Applio"

if not os.path.exists(APPLIO):
    print("Cloning Applio 3.7.2...")
    subprocess.run([
        "git", "clone", "--depth", "1",
        "--branch", "v3.7.2",
        "https://github.com/IAHispano/Applio.git",
        APPLIO
    ], check=True)
else:
    print("Applio already cloned.")

print("Installing prerequisites...")
subprocess.run([
    sys.executable, f"{APPLIO}/core.py", "prerequisites",
    "--pretraineds-v1", "false",
    "--pretraineds-v2", "true",
    "--models",         "true",
    "--exe",            "true",
], cwd=APPLIO, check=True)

print("\n✓ Applio ready.")
