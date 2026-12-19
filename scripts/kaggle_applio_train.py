# ── KAGGLE APPLIO TRAIN WITH PERSISTENT BACKUP ───────────────────────────────
# Cell 2: Prepare dataset, preprocess, extract, train.
# Saves checkpoints to /kaggle/working/ which persists across sessions.

import os, glob, shutil, subprocess, time, threading
from pathlib import Path

APPLIO    = "/kaggle/working/Applio"
MODEL     = "santa_radio"
LOGS      = f"{APPLIO}/logs/{MODEL}"
DATASET   = f"{APPLIO}/assets/datasets/military_radio"
PYTHON    = f"{APPLIO}/.venv/bin/python"
CORE      = f"{APPLIO}/core.py"

# Kaggle persistent output dir — survives session end
SAVE_DIR  = "/kaggle/working/santa_radio_checkpoints"
os.makedirs(DATASET, exist_ok=True)
os.makedirs(LOGS, exist_ok=True)
os.makedirs(SAVE_DIR, exist_ok=True)

# ── Unzip dataset ─────────────────────────────────────────────────────────────
# Upload SantaRadio_Dataset.zip via Kaggle UI (+ Add data → Upload)
# It appears at /kaggle/input/<dataset-name>/SantaRadio_Dataset.zip
zip_search = glob.glob("/kaggle/input/**/SantaRadio_Dataset.zip", recursive=True)
if zip_search:
    zip_path = zip_search[0]
    print(f"Found zip: {zip_path}")
    subprocess.run(['unzip', '-o', zip_path, '-d', DATASET], check=True)
elif os.path.exists("/kaggle/working/SantaRadio_Dataset.zip"):
    subprocess.run(['unzip', '-o',
        "/kaggle/working/SantaRadio_Dataset.zip", '-d', DATASET], check=True)
else:
    print("⚠ Upload SantaRadio_Dataset.zip first (Add data → Upload dataset)")
    raise FileNotFoundError("SantaRadio_Dataset.zip not found")

print("Dataset:", os.listdir(DATASET))

# ── Restore checkpoints if resuming ──────────────────────────────────────────
saved_ckpts = glob.glob(f"{SAVE_DIR}/G_*.pth")
local_ckpts = glob.glob(f"{LOGS}/G_*.pth")
if saved_ckpts and not local_ckpts:
    print(f"Restoring {len(saved_ckpts)} checkpoints...")
    for f in glob.glob(f"{SAVE_DIR}/*.pth"):  shutil.copy(f, LOGS)
    for f in glob.glob(f"{SAVE_DIR}/*.index"): shutil.copy(f, LOGS)
    latest = max(int(Path(p).stem.replace("G_","")) for p in glob.glob(f"{LOGS}/G_*.pth"))
    print(f"Resuming from epoch {latest}")
elif local_ckpts:
    latest = max(int(Path(p).stem.replace("G_","")) for p in local_ckpts)
    print(f"Local checkpoints found. Latest: epoch {latest}")
else:
    print("Starting from epoch 0.")

# ── Preprocess ────────────────────────────────────────────────────────────────
print("\n── Preprocess ──")
subprocess.run([PYTHON, CORE, "preprocess",
    "--model-name",   MODEL,
    "--dataset-path", DATASET,
    "--sample-rate",  "48000",
    "--cpu-cores",    "4",
], cwd=APPLIO, check=True)

# ── Extract ───────────────────────────────────────────────────────────────────
print("\n── Extract ──")
subprocess.run([PYTHON, CORE, "extract",
    "--model-name",     MODEL,
    "--f0-method",      "rmvpe",
    "--cpu-cores",      "4",
    "--gpu",            "0",
    "--sample-rate",    "48000",
    "--embedder-model", "contentvec",
], cwd=APPLIO, check=True)

# ── Index ─────────────────────────────────────────────────────────────────────
print("\n── Index ──")
subprocess.run([PYTHON, CORE, "index",
    "--model-name",      MODEL,
    "--index-algorithm", "Auto",
], cwd=APPLIO, check=True)

print("\n✓ Preprocessing done. Starting training...\n")

# ── Background checkpoint backup ─────────────────────────────────────────────
stop_backup = threading.Event()
def backup_loop():
    last = set()
    while not stop_backup.is_set():
        time.sleep(60)
        pths = set(glob.glob(f"{LOGS}/G_*.pth"))
        for f in pths - last:
            shutil.copy(f, SAVE_DIR)
            d = f.replace("G_", "D_")
            if os.path.exists(d): shutil.copy(d, SAVE_DIR)
        if pths - last:
            idx = f"{LOGS}/{MODEL}.index"
            if os.path.exists(idx): shutil.copy(idx, SAVE_DIR)
            epochs = sorted(int(Path(p).stem.replace("G_","")) for p in pths)
            print(f"  ✓ Saved checkpoints: epochs {epochs}")
        last = pths

threading.Thread(target=backup_loop, daemon=True).start()
print("Checkpoint backup thread running (saves to /kaggle/working/)\n")

# ── Train ─────────────────────────────────────────────────────────────────────
result = subprocess.run([
    PYTHON, CORE, "train",
    "--model-name",         MODEL,
    "--save-every-epoch",   "25",
    "--save-every-weights",
    "--total-epoch",        "1000",
    "--sample-rate",        "48000",
    "--batch-size",         "8",
    "--gpu",                "0",
    "--pretrained",
    "--index-algorithm",    "Auto",
], cwd=APPLIO)

# ── Final save ────────────────────────────────────────────────────────────────
stop_backup.set()
for f in glob.glob(f"{LOGS}/*.pth"):   shutil.copy(f, SAVE_DIR)
for f in glob.glob(f"{LOGS}/*.index"): shutil.copy(f, SAVE_DIR)
print(f"\nAll checkpoints saved to: {SAVE_DIR}")
print("✓ Done." if result.returncode == 0 else f"⚠ Exit code {result.returncode}")
