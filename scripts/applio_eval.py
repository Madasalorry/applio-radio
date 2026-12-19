"""
Applio Checkpoint Evaluation Script — santa_radio
Run in a Colab cell after training finishes and Train Index is complete.
Ranks all saved checkpoints best→worst using radio-character-aware metrics,
then copies the best .pth + .index to the user's Mac via Remote Control.
"""

import os, subprocess, glob, json
from pathlib import Path

# ── Config ───────────────────────────────────────────────────────────────────
MODEL_NAME  = "santa_radio"
APPLIO_PATH = "/content/Applio"
LOGS_PATH   = f"{APPLIO_PATH}/logs/{MODEL_NAME}"
OUTPUT_PATH = f"{APPLIO_PATH}/eval_results"
TEST_WAV    = f"{OUTPUT_PATH}/test_input.wav"
REPORT_PATH = f"{OUTPUT_PATH}/checkpoint_report.json"
# Mac destination (via Remote Control — adjust if path differs)
MAC_DEST    = "/Users/Howie/ApplioWork/models/santa_radio"

os.makedirs(OUTPUT_PATH, exist_ok=True)

# ── Step 1: Install libraries ─────────────────────────────────────────────────
print("Installing libraries...")
subprocess.run(['pip', 'install', '-q', 'librosa', 'numpy', 'scipy'], check=True)
import librosa
import numpy as np
from scipy.signal import welch

# ── Step 2: Create 10-second test clip ───────────────────────────────────────
print("Creating test clip...")
source = f"{APPLIO_PATH}/assets/datasets/military_radio/military_radio_yt.wav"
subprocess.run([
    'ffmpeg', '-y', '-i', source,
    '-ss', '30', '-t', '10',
    TEST_WAV
], capture_output=True)
print(f"Test clip ready: {TEST_WAV}")

# ── Step 3: Find all checkpoints ─────────────────────────────────────────────
checkpoints = sorted(
    glob.glob(f"{LOGS_PATH}/G_*.pth"),
    key=lambda p: int(Path(p).stem.replace('G_', ''))
)
print(f"\nFound {len(checkpoints)} checkpoints:")
for c in checkpoints:
    print(f"  {Path(c).name}")

# ── Step 4: Load source audio for reference metrics ──────────────────────────
orig, sr_orig = librosa.load(TEST_WAV, sr=None, mono=True)

def radio_metrics(y, sr):
    """
    Returns a dict of audio metrics weighted for military radio character.
    Lower combined score = closer match to source radio character.
    """
    # 1. Spectral centroid — tonal centre
    sc = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))

    # 2. Spectral roll-off at 85% — how much high-freq energy is preserved
    #    Radio audio has a characteristic roll-off around 3-4kHz
    ro = float(np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr, roll_percent=0.85)))

    # 3. Zero crossing rate — articulation / consonant clarity
    zcr = float(np.mean(librosa.feature.zero_crossing_rate(y)))

    # 4. RMS energy — volume consistency
    rms = float(np.sqrt(np.mean(y**2)))

    # 5. Noise floor — radio static character
    #    Use Welch PSD, measure energy in low-amplitude region (noise bed)
    freqs, psd = welch(y, fs=sr, nperseg=1024)
    noise_floor = float(np.percentile(psd, 10))  # 10th percentile = noise bed

    # 6. Spectral bandwidth — spread of energy (narrow = more telephone-like)
    bw = float(np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr)))

    return {"sc": sc, "ro": ro, "zcr": zcr, "rms": rms, "noise_floor": noise_floor, "bw": bw}

ref = radio_metrics(orig, sr_orig)
print(f"\nReference metrics: {json.dumps({k: round(v,4) for k,v in ref.items()}, indent=2)}")

# ── Step 5: Inference + score each checkpoint ─────────────────────────────────
results = []
index_path = f"{LOGS_PATH}/{MODEL_NAME}.index"
if not os.path.exists(index_path):
    print(f"\nWARNING: Index not found at {index_path}")
    print("Run 'Train Index' in Applio UI first for best results.")
    index_path = ""  # will skip index

for ckpt in checkpoints:
    epoch = Path(ckpt).stem.replace('G_', '')
    out_wav = f"{OUTPUT_PATH}/out_epoch_{epoch}.wav"
    print(f"\n── Epoch {epoch} ──")

    # Build inference command
    cmd = [
        f"{APPLIO_PATH}/.venv/bin/python",
        f"{APPLIO_PATH}/core.py",
        "run-convert-script",
        "--pitch", "0",
        "--filter-radius", "3",
        "--index-rate", "0.75" if index_path else "0.0",
        "--volume-envelope", "1",
        "--protect", "0.5",
        "--hop-length", "128",
        "--f0-method", "rmvpe",
        "--input-path", TEST_WAV,
        "--output-path", out_wav,
        "--pth-path", ckpt,
        "--index-path", index_path,
        "--output-format", "wav",
        "--embedder-model", "contentvec",
        "--clean-audio", "true",
        "--clean-strength", "0.7",
        "--export-format", "WAV",
        "--f0-autotune", "false",
        "--f0-autotune-strength", "1.0",
        "--resample-sr", "0",
        "--sid", "0"
    ]

    r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)

    if r.returncode != 0 or not os.path.exists(out_wav):
        print(f"  FAILED: {r.stderr[-300:]}")
        results.append({"epoch": epoch, "score": None, "error": True})
        continue

    # Score the output
    conv, sr_conv = librosa.load(out_wav, sr=None, mono=True)
    met = radio_metrics(conv, sr_conv)

    # Normalised differences from reference (lower = closer to source character)
    def ndiff(a, b):
        return abs(a - b) / (abs(a) + 1e-8)

    sc_diff    = ndiff(ref["sc"],          met["sc"])
    ro_diff    = ndiff(ref["ro"],          met["ro"])          # radio roll-off
    zcr_diff   = ndiff(ref["zcr"],         met["zcr"])
    rms_diff   = ndiff(ref["rms"],         met["rms"])
    noise_diff = ndiff(ref["noise_floor"], met["noise_floor"]) # noise character
    bw_diff    = ndiff(ref["bw"],          met["bw"])          # bandwidth

    # Weighted score — emphasise radio-character metrics
    score = round(
        sc_diff    * 0.20 +
        ro_diff    * 0.25 +  # roll-off most important for radio character
        zcr_diff   * 0.15 +
        rms_diff   * 0.10 +
        noise_diff * 0.20 +  # noise floor important for radio feel
        bw_diff    * 0.10,
        4
    )

    results.append({
        "epoch":      epoch,
        "score":      score,
        "sc_diff":    round(sc_diff, 4),
        "ro_diff":    round(ro_diff, 4),
        "zcr_diff":   round(zcr_diff, 4),
        "rms_diff":   round(rms_diff, 4),
        "noise_diff": round(noise_diff, 4),
        "bw_diff":    round(bw_diff, 4),
        "output":     out_wav,
        "checkpoint": ckpt,
        "error":      False
    })
    print(f"  Score: {score:.4f} | Roll-off: {ro_diff:.3f} | Noise: {noise_diff:.3f} | SC: {sc_diff:.3f}")

# ── Step 6: Rank and report ───────────────────────────────────────────────────
valid  = [r for r in results if not r.get("error") and r["score"] is not None]
ranked = sorted(valid, key=lambda x: x["score"])

print("\n" + "="*55)
print("CHECKPOINT RANKING — best to worst (radio character)")
print("="*55)
for i, r in enumerate(ranked[:10]):  # top 10
    print(f"  #{i+1:2d}  Epoch {r['epoch']:>6}  Score: {r['score']:.4f}"
          f"  Roll-off: {r['ro_diff']:.3f}  Noise: {r['noise_diff']:.3f}")

best = ranked[0] if ranked else None
if best:
    best_pth   = best["checkpoint"]
    best_index = f"{LOGS_PATH}/{MODEL_NAME}.index"
    print(f"\n✓ BEST: Epoch {best['epoch']}  Score {best['score']:.4f}")
    print(f"  PTH:   {best_pth}")
    print(f"  INDEX: {best_index}")

# Save JSON report
with open(REPORT_PATH, 'w') as f:
    json.dump({"best_epoch": best["epoch"] if best else None,
               "ranked": ranked, "all": results,
               "reference_metrics": ref}, f, indent=2)
print(f"\nReport saved: {REPORT_PATH}")

# ── Step 7: Copy best files to Mac via scp ────────────────────────────────────
# NOTE: This requires the Mac to be reachable. If Remote Control is active
# in Claude, the user can run this block separately on their Mac terminal.
if best:
    print("\n── Saving best checkpoint locally (download from Colab file panel) ──")
    # Copy best pth to a clearly named file for easy download
    best_named = f"{OUTPUT_PATH}/BEST_epoch{best['epoch']}_{MODEL_NAME}.pth"
    subprocess.run(['cp', best_pth, best_named])
    if os.path.exists(best_index):
        subprocess.run(['cp', best_index, f"{OUTPUT_PATH}/BEST_{MODEL_NAME}.index"])
    print(f"  → Download from Colab: {OUTPUT_PATH}/")
    print(f"  → BEST_epoch{best['epoch']}_{MODEL_NAME}.pth")
    print(f"  → BEST_{MODEL_NAME}.index")
    print(f"\n  Save to Mac: {MAC_DEST}/")
