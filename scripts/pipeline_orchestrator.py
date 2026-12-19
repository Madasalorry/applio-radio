"""
Santa Radio Training Pipeline — Multi-Resource Orchestrator
============================================================
Runs in Colab OR Kaggle. Auto-detects platform.
Loads source audio from Google Drive, saves checkpoints to Drive.
Claude updates this script via GitHub; Kaggle auto-syncs from GitHub.

Architecture:
  Claude (GitHub) → pushes pipeline updates
  Google Drive    → source audio + checkpoint store (shared across platforms)
  Colab           → GPU training, mounts Drive
  Kaggle          → GPU training when available, reads Drive via kagglehub or mount

Run order per session:
  1. Split source WAVs into 8×25s clips (once only)
  2. Run N training rounds of 200 epochs each
  3. Eval after each round, drop weakest clip, resume from best checkpoint
  4. Final cement pass on top-scoring clips only
"""

import os, sys, glob, shutil, subprocess, json, time, threading
from pathlib import Path

# ── Platform detection ────────────────────────────────────────────────────────
ON_KAGGLE = os.path.exists("/kaggle")
ON_COLAB  = "google.colab" in sys.modules or os.path.exists("/content")
PLATFORM  = "kaggle" if ON_KAGGLE else ("colab" if ON_COLAB else "local")
print(f"Platform: {PLATFORM}")

# ── Paths ─────────────────────────────────────────────────────────────────────
if ON_KAGGLE:
    APPLIO    = "/kaggle/working/Applio"
    WORK_DIR  = "/kaggle/working"
    DRIVE_DIR = "/kaggle/working/drive_sync"   # mounted or synced below
elif ON_COLAB:
    APPLIO    = "/content/Applio"
    WORK_DIR  = "/content"
    DRIVE_DIR = "/content/drive/MyDrive/santa_radio"
else:
    APPLIO    = os.path.expanduser("~/Applio")
    WORK_DIR  = os.path.expanduser("~/applio_work")
    DRIVE_DIR = os.path.expanduser("~/applio_drive")

MODEL     = "santa_radio"
LOGS      = f"{APPLIO}/logs/{MODEL}"
DATASET   = f"{APPLIO}/assets/datasets/military_radio"
CLIPS_DIR = f"{WORK_DIR}/clips"           # 8×25s split clips
CKPT_DIR  = f"{DRIVE_DIR}/checkpoints"   # persisted to Drive
EVAL_DIR  = f"{DRIVE_DIR}/eval_results"  # persisted to Drive
STATE_F   = f"{DRIVE_DIR}/pipeline_state.json"  # run history

PYTHON    = f"{APPLIO}/.venv/bin/python"
CORE      = f"{APPLIO}/core.py"

for d in [CLIPS_DIR, CKPT_DIR, EVAL_DIR, LOGS, DATASET]:
    os.makedirs(d, exist_ok=True)

# ── Config ────────────────────────────────────────────────────────────────────
CONFIG = {
    "epochs_per_run":   200,
    "save_every":       10,       # save checkpoint every N epochs (small = more granular eval)
    "clip_length_s":    25,       # seconds per clip
    "clips_per_source": 4,        # 4 clips × 2 sources = 8 total
    "sample_rate":      48000,
    "batch_size":       8,
    "max_runs":         4,        # stop after N runs even if not converged
    "drop_weakest":     True,     # drop lowest-scoring clip after run 1
}


# ── Step 1: Mount Google Drive ────────────────────────────────────────────────
def mount_drive():
    if ON_COLAB:
        from google.colab import drive
        drive.mount("/content/drive", force_remount=False)
        print("✓ Google Drive mounted")
    elif ON_KAGGLE:
        # Kaggle: Drive not directly mountable — use kagglehub or pre-uploaded dataset
        # Checkpoints saved to /kaggle/working/ which persists between sessions
        global CKPT_DIR, EVAL_DIR, STATE_F
        CKPT_DIR = "/kaggle/working/checkpoints"
        EVAL_DIR = "/kaggle/working/eval_results"
        STATE_F  = "/kaggle/working/pipeline_state.json"
        for d in [CKPT_DIR, EVAL_DIR]: os.makedirs(d, exist_ok=True)
        print("✓ Kaggle working dir ready (persistent)")


# ── Step 2: Split source WAVs into 25s clips ──────────────────────────────────
def split_audio():
    """Split each source WAV into CONFIG['clips_per_source'] clips of CONFIG['clip_length_s']s."""
    sources = glob.glob(f"{DATASET}/*.wav")
    if not sources:
        # Try Drive
        drive_wavs = glob.glob(f"{DRIVE_DIR}/sources/*.wav")
        for w in drive_wavs:
            shutil.copy(w, DATASET)
        sources = glob.glob(f"{DATASET}/*.wav")

    if not sources:
        print("⚠ No source WAVs found. Upload SantaRadio_Dataset.zip first.")
        return False

    existing_clips = glob.glob(f"{CLIPS_DIR}/*.wav")
    if len(existing_clips) >= CONFIG["clips_per_source"] * len(sources):
        print(f"✓ {len(existing_clips)} clips already split — skipping")
        return True

    print(f"Splitting {len(sources)} source files into {CONFIG['clip_length_s']}s clips...")
    for src in sources:
        name = Path(src).stem
        dur_r = subprocess.run(
            ["ffprobe","-v","error","-show_entries","format=duration",
             "-of","default=noprint_wrappers=1:nokey=1", src],
            capture_output=True, text=True)
        total = float(dur_r.stdout.strip())
        step = CONFIG["clip_length_s"]
        n = CONFIG["clips_per_source"]
        # Space clips evenly across the track
        starts = [int(i * (total - step) / max(n - 1, 1)) for i in range(n)]
        for i, start in enumerate(starts):
            out = f"{CLIPS_DIR}/{name}_clip{i+1:02d}.wav"
            subprocess.run([
                "ffmpeg", "-y", "-i", src,
                "-ss", str(start), "-t", str(step),
                "-ar", str(CONFIG["sample_rate"]), "-ac", "1",
                out
            ], capture_output=True, check=True)
            print(f"  {Path(out).name} (start={start}s)")

    clips = glob.glob(f"{CLIPS_DIR}/*.wav")
    print(f"✓ {len(clips)} clips created")
    # Copy clips to dataset dir for Applio
    for c in clips:
        shutil.copy(c, DATASET)
    return True


# ── Step 3: Load/save pipeline state ─────────────────────────────────────────
def load_state():
    if os.path.exists(STATE_F):
        with open(STATE_F) as f:
            return json.load(f)
    return {"run": 0, "best_epoch": None, "best_score": None,
            "dropped_clips": [], "history": []}

def save_state(state):
    with open(STATE_F, "w") as f:
        json.dump(state, f, indent=2)
    # Also copy to Drive checkpoints dir
    shutil.copy(STATE_F, CKPT_DIR)


# ── Step 4: Restore checkpoints from Drive ───────────────────────────────────
def restore_checkpoints():
    local = glob.glob(f"{LOGS}/G_*.pth")
    saved = glob.glob(f"{CKPT_DIR}/G_*.pth")
    if saved and not local:
        print(f"Restoring {len(saved)} checkpoints from Drive...")
        for f in glob.glob(f"{CKPT_DIR}/*.pth"):   shutil.copy(f, LOGS)
        for f in glob.glob(f"{CKPT_DIR}/*.index"): shutil.copy(f, LOGS)
        latest = max(int(Path(p).stem.replace("G_","")) for p in glob.glob(f"{LOGS}/G_*.pth"))
        print(f"✓ Resumed from epoch {latest}")
        return latest
    elif local:
        latest = max(int(Path(p).stem.replace("G_","")) for p in local)
        print(f"✓ Local checkpoints found, latest epoch {latest}")
        return latest
    return 0


# ── Step 5: Backup checkpoint to Drive ───────────────────────────────────────
def start_backup_thread():
    stop = threading.Event()
    def loop():
        last = set()
        while not stop.is_set():
            time.sleep(45)
            pths = set(glob.glob(f"{LOGS}/G_*.pth"))
            for f in pths - last:
                shutil.copy(f, CKPT_DIR)
                d = f.replace("G_","D_")
                if os.path.exists(d): shutil.copy(d, CKPT_DIR)
            if pths - last:
                idx = f"{LOGS}/{MODEL}.index"
                if os.path.exists(idx): shutil.copy(idx, CKPT_DIR)
                epochs = sorted(int(Path(p).stem.replace("G_","")) for p in pths)
                print(f"  ✓ Drive backup: epochs {epochs[-3:]}")  # show last 3
            last = pths
    t = threading.Thread(target=loop, daemon=True)
    t.start()
    return stop


# ── Step 6: Train one round ───────────────────────────────────────────────────
def train_round(total_epochs):
    stop = start_backup_thread()
    result = subprocess.run([
        PYTHON, CORE, "train",
        "--model-name",         MODEL,
        "--save-every-epoch",   str(CONFIG["save_every"]),
        "--save-every-weights",
        "--total-epoch",        str(total_epochs),
        "--sample-rate",        str(CONFIG["sample_rate"]),
        "--batch-size",         str(CONFIG["batch_size"]),
        "--gpu",                "0",
        "--pretrained",
        "--index-algorithm",    "Auto",
    ], cwd=APPLIO)
    stop.set()
    # Final backup
    for f in glob.glob(f"{LOGS}/*.pth"):   shutil.copy(f, CKPT_DIR)
    for f in glob.glob(f"{LOGS}/*.index"): shutil.copy(f, CKPT_DIR)
    return result.returncode


# ── Step 7: Evaluate all checkpoints ─────────────────────────────────────────
def evaluate():
    try:
        import librosa
        import numpy as np
        from scipy.signal import welch
    except ImportError:
        subprocess.run(["pip","install","-q","librosa","scipy"], check=True)
        import librosa, numpy as np
        from scipy.signal import welch

    test_wav = f"{EVAL_DIR}/test_input.wav"
    source   = glob.glob(f"{DATASET}/military_radio_yt*.wav")
    if not source:
        source = glob.glob(f"{DATASET}/*.wav")
    if not source:
        print("⚠ No source WAV for eval test clip"); return None, None

    subprocess.run(["ffmpeg","-y","-i",source[0],"-ss","5","-t","10",test_wav],
                   capture_output=True)

    checkpoints = sorted(glob.glob(f"{LOGS}/G_*.pth"),
        key=lambda p: int(Path(p).stem.replace("G_","")))

    if not checkpoints:
        print("⚠ No checkpoints to evaluate"); return None, None

    orig, sr = librosa.load(test_wav, sr=None, mono=True)

    def metrics(y, sr):
        sc  = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))
        ro  = float(np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr, roll_percent=0.85)))
        zcr = float(np.mean(librosa.feature.zero_crossing_rate(y)))
        rms = float(np.sqrt(np.mean(y**2)))
        _, psd = welch(y, fs=sr, nperseg=1024)
        nf  = float(np.percentile(psd, 10))
        bw  = float(np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr)))
        return dict(sc=sc, ro=ro, zcr=zcr, rms=rms, nf=nf, bw=bw)

    ref = metrics(orig, sr)
    idx = f"{LOGS}/{MODEL}.index"

    results = []
    for ckpt in checkpoints:
        epoch = Path(ckpt).stem.replace("G_","")
        out   = f"{EVAL_DIR}/out_{epoch}.wav"
        cmd   = [
            PYTHON, CORE, "infer",
            "--pitch","0","--filter-radius","3",
            "--index-rate","0.75" if os.path.exists(idx) else "0.0",
            "--volume-envelope","1","--protect","0.5","--hop-length","128",
            "--f0-method","rmvpe","--input-path",test_wav,"--output-path",out,
            "--pth-path",ckpt,"--index-path",idx if os.path.exists(idx) else "",
            "--output-format","wav","--embedder-model","contentvec",
            "--clean-audio","true","--clean-strength","0.7",
            "--f0-autotune","false","--sid","0",
        ]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if r.returncode != 0 or not os.path.exists(out):
            continue
        conv, sr2 = librosa.load(out, sr=None, mono=True)
        m = metrics(conv, sr2)
        def nd(a,b): return abs(a-b)/(abs(a)+1e-8)
        score = round(
            nd(ref["sc"],m["sc"])*0.20 + nd(ref["ro"],m["ro"])*0.25 +
            nd(ref["zcr"],m["zcr"])*0.15 + nd(ref["rms"],m["rms"])*0.10 +
            nd(ref["nf"],m["nf"])*0.20 + nd(ref["bw"],m["bw"])*0.10, 4)
        results.append({"epoch":epoch,"score":score,"checkpoint":ckpt})
        print(f"  Epoch {epoch:>5}: {score:.4f}")

    if not results:
        return None, None

    ranked = sorted(results, key=lambda x: x["score"])
    best   = ranked[0]

    print(f"\n✓ BEST: Epoch {best['epoch']}  Score {best['score']:.4f}")

    # Save best to Drive
    best_pth = f"{CKPT_DIR}/BEST_epoch{best['epoch']}_{MODEL}.pth"
    shutil.copy(best["checkpoint"], best_pth)
    if os.path.exists(idx):
        shutil.copy(idx, f"{CKPT_DIR}/BEST_{MODEL}.index")

    with open(f"{EVAL_DIR}/ranking.json","w") as f:
        json.dump({"best":best,"ranked":ranked}, f, indent=2)

    return best["epoch"], best["score"]


# ── Step 8: Drop weakest clip (after run 1) ───────────────────────────────────
def drop_weakest_clip(state):
    """Remove the clip that contributes least (shortest, lowest energy) from dataset."""
    clips = glob.glob(f"{DATASET}/*_clip*.wav")
    if len(clips) <= 4:
        print("Too few clips to drop any — skipping")
        return
    # Score by RMS energy — lowest energy clip is weakest training signal
    try:
        import librosa, numpy as np
        scores = []
        for c in clips:
            y, sr = librosa.load(c, sr=None, mono=True)
            scores.append((float(np.sqrt(np.mean(y**2))), c))
        scores.sort()
        weakest = scores[0][1]
        print(f"Dropping weakest clip: {Path(weakest).name} (rms={scores[0][0]:.4f})")
        os.remove(weakest)
        state["dropped_clips"].append(Path(weakest).name)
    except Exception as e:
        print(f"Could not drop clip: {e}")


# ── MAIN PIPELINE ─────────────────────────────────────────────────────────────
def run_pipeline():
    print("\n" + "="*60)
    print("SANTA RADIO TRAINING PIPELINE")
    print("="*60)

    mount_drive()
    state = load_state()
    print(f"Pipeline state: run {state['run']}, best epoch {state['best_epoch']}")

    if not split_audio():
        return

    # Preprocess + extract (always re-run to pick up any dropped clips)
    print("\n── Preprocess ──")
    subprocess.run([PYTHON, CORE, "preprocess",
        "--model-name", MODEL, "--dataset-path", DATASET,
        "--sample-rate", str(CONFIG["sample_rate"]), "--cpu-cores", "4"],
        cwd=APPLIO, check=True)

    print("\n── Extract ──")
    subprocess.run([PYTHON, CORE, "extract",
        "--model-name", MODEL, "--f0-method", "rmvpe",
        "--cpu-cores", "4", "--gpu", "0",
        "--sample-rate", str(CONFIG["sample_rate"]),
        "--embedder-model", "contentvec"],
        cwd=APPLIO, check=True)

    print("\n── Index ──")
    subprocess.run([PYTHON, CORE, "index",
        "--model-name", MODEL, "--index-algorithm", "Auto"],
        cwd=APPLIO, check=True)

    # Training loop
    for run_n in range(state["run"], CONFIG["max_runs"]):
        print(f"\n{'='*60}")
        print(f"RUN {run_n + 1} of {CONFIG['max_runs']} — epochs +{CONFIG['epochs_per_run']}")
        print('='*60)

        base_epoch = restore_checkpoints()
        target_epoch = base_epoch + CONFIG["epochs_per_run"]

        exit_code = train_round(target_epoch)
        print(f"Training exit code: {exit_code}")

        print(f"\n── Evaluating run {run_n + 1} ──")
        best_epoch, best_score = evaluate()

        state["run"] = run_n + 1
        state["best_epoch"] = best_epoch
        state["best_score"] = best_score
        state["history"].append({
            "run": run_n + 1,
            "target_epoch": target_epoch,
            "best_epoch": best_epoch,
            "best_score": best_score
        })
        save_state(state)

        # Drop weakest clip after run 1 to focus subsequent runs
        if run_n == 0 and CONFIG["drop_weakest"]:
            print("\n── Dropping weakest clip for run 2 ──")
            drop_weakest_clip(state)
            # Re-preprocess with updated clip set
            subprocess.run([PYTHON, CORE, "preprocess",
                "--model-name", MODEL, "--dataset-path", DATASET,
                "--sample-rate", str(CONFIG["sample_rate"]), "--cpu-cores","4"],
                cwd=APPLIO, check=True)

        print(f"\n✓ Run {run_n+1} complete. Best so far: epoch {best_epoch}, score {best_score}")

    print("\n" + "="*60)
    print("PIPELINE COMPLETE")
    print(f"Best checkpoint: epoch {state['best_epoch']}  score {state['best_score']}")
    print(f"Download from: {CKPT_DIR}/BEST_epoch{state['best_epoch']}_{MODEL}.pth")
    print("="*60)


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__" or True:
    run_pipeline()
