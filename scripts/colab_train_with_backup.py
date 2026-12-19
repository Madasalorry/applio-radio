# ── TRAIN WITH AUTO DRIVE BACKUP ─────────────────────────────────────────────
# Paste into a Colab cell. Trains santa_radio from scratch (or resumes if
# checkpoints exist in Drive), and backs up to Google Drive every 25 epochs.
# Run AFTER: dataset uploaded, preprocess, feature extraction, index done.

import os, glob, shutil, subprocess, time, threading
from pathlib import Path
from google.colab import drive

# ── Mount Drive ───────────────────────────────────────────────────────────────
print("Mounting Google Drive...")
drive.mount("/content/drive", force_remount=False)

APPLIO    = "/content/Applio"
MODEL     = "santa_radio"
LOGS      = f"{APPLIO}/logs/{MODEL}"
DRIVE_DIR = "/content/drive/MyDrive/santa_radio_ckpts"
BACKUP_EVERY = 25  # epochs between backups (matches save-every-epoch)

os.makedirs(LOGS, exist_ok=True)
os.makedirs(DRIVE_DIR, exist_ok=True)

# ── Restore checkpoints from Drive if /content was wiped ─────────────────────
drive_ckpts = glob.glob(f"{DRIVE_DIR}/G_*.pth")
local_ckpts = glob.glob(f"{LOGS}/G_*.pth")

if drive_ckpts and not local_ckpts:
    print(f"Restoring {len(drive_ckpts)} checkpoints from Drive...")
    for f in glob.glob(f"{DRIVE_DIR}/*.pth"):
        shutil.copy(f, LOGS)
    for f in glob.glob(f"{DRIVE_DIR}/*.index"):
        shutil.copy(f, LOGS)
    print("Restore complete.")
elif local_ckpts:
    latest_epoch = max(int(Path(p).stem.replace("G_","")) for p in local_ckpts)
    print(f"Found {len(local_ckpts)} local checkpoints. Latest: epoch {latest_epoch}")
else:
    print("No checkpoints found — starting from epoch 0.")

# ── Background backup thread ──────────────────────────────────────────────────
stop_backup = threading.Event()

def backup_loop():
    last_backed_up = set()
    while not stop_backup.is_set():
        time.sleep(60)  # check every minute
        pth_files = set(glob.glob(f"{LOGS}/G_*.pth"))
        new_files = pth_files - last_backed_up
        if new_files:
            for f in new_files:
                shutil.copy(f, DRIVE_DIR)
                # also copy matching D_ file
                d_file = f.replace("G_", "D_")
                if os.path.exists(d_file):
                    shutil.copy(d_file, DRIVE_DIR)
            # copy index too
            idx = f"{LOGS}/{MODEL}.index"
            if os.path.exists(idx):
                shutil.copy(idx, DRIVE_DIR)
            last_backed_up = pth_files
            epochs = sorted(int(Path(p).stem.replace("G_","")) for p in pth_files)
            print(f"  ✓ Backed up to Drive: epochs {epochs}")

backup_thread = threading.Thread(target=backup_loop, daemon=True)
backup_thread.start()
print("Drive backup thread started (checks every 60s for new checkpoints).\n")

# ── Start training ────────────────────────────────────────────────────────────
cmd = [
    f"{APPLIO}/.venv/bin/python", f"{APPLIO}/core.py",
    "run-train-script",
    "--model-name",              MODEL,
    "--save-every-epoch",        "25",
    "--save-only-latest",        "false",
    "--save-every-weights",      "true",
    "--total-epoch",             "1000",
    "--sample-rate",             "48000",
    "--batch-size",              "8",
    "--gpu",                     "0",
    "--pitch-guidance",          "true",
    "--pretrained",              "true",
    "--custom-pretrained",       "false",
    "--g-pretrained-path",       "",
    "--d-pretrained-path",       "",
    "--overtraining-detector",   "false",
    "--overtraining-threshold",  "50",
    "--cleanup",                 "false",
    "--cache-data-in-gpu",       "false",
    "--index-algorithm",         "Auto",
]

print("Starting training (1000 epochs)...\n" + "─"*50)
result = subprocess.run(cmd, cwd=APPLIO)

# ── Stop backup thread and do final backup ────────────────────────────────────
stop_backup.set()

print("\nDoing final backup to Drive...")
for f in glob.glob(f"{LOGS}/*.pth"):
    shutil.copy(f, DRIVE_DIR)
for f in glob.glob(f"{LOGS}/*.index"):
    shutil.copy(f, DRIVE_DIR)
print(f"All checkpoints saved to: {DRIVE_DIR}")

if result.returncode == 0:
    print("\n✓ Training completed successfully.")
else:
    print(f"\n⚠  Training exited with code {result.returncode}")
    print("   Checkpoints up to the last save are in Drive — resume by re-running this cell.")
