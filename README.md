# applio-radio

Applio 3.7.2 RVC training for the **santa_radio** military radio voice model.
Used in GenKill Ep3 audio production.

## Structure

```
notebooks/
  santa_radio_training.ipynb  — Kaggle notebook (3 cells: install, train, eval)
scripts/
  kaggle_applio_setup.py      — Cell 1: install Applio
  kaggle_applio_train.py      — Cell 2: preprocess + train + backup
  applio_eval.py              — Cell 3: checkpoint evaluation
  colab_train_with_backup.py  — Colab version (Google Drive backup)
dataset/
  SantaRadio_Dataset.zip      — Upload to Kaggle as a dataset (see below)
```

## Kaggle Setup

1. Create notebook at kaggle.com/code → set accelerator **GPU P100**
2. Add data → Upload dataset → upload `SantaRadio_Dataset.zip`, name: `santa-radio-dataset`
3. Link this repo: notebook settings → Link GitHub → `Madasalorry/applio-radio`
4. Open `notebooks/santa_radio_training.ipynb`
5. Run Cell 1 (install ~3 min), Cell 2 (train ~4–6 hrs), Cell 3 (eval)

## Checkpoints

Saved to `/kaggle/working/santa_radio_checkpoints/` — persists between sessions.
Every 25 epochs. Best checkpoint identified by Cell 3 (eval).

## Dataset

- `military_radio_yt.wav` — YouTube military radio (48kHz mono)
- `genkill_ep3_radio.wav` — GenKill Ep3 radio track (48kHz mono)

## Model target

Military radio voice character: narrow bandwidth, noise floor, spectral roll-off ~3–4kHz.
