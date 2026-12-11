# Colorectal Cancer Histopathology Classification — Hybrid CNN + Quantum ML

Research prototype for **tumor vs. non-tumor classification** using NCT-CRC-HE-100K and independent CRC-VAL-HE-7K validation.

## Status
**The pipeline is complete; the models have not been trained yet.** No accuracy claims are made until a full run's `results/metrics.json` is published below. Not for clinical use.

## Experiments
1. Fine-tune ImageNet-pretrained ResNet50 for binary classification (TUM vs. eight other tissue categories).
2. Extract 2048-dimensional CNN features and reduce them to four PCA components.
3. Compare logistic regression against a simulated four-qubit variational quantum classifier (PennyLane), both trained on the same stratified subset.
4. Evaluate CNN, PCA+logistic regression and PCA+VQC on the independent CRC-VAL-HE-7K set: accuracy, precision, recall, specificity, F1, ROC-AUC with **95% bootstrap confidence intervals**, ROC curves, confusion matrices and **Grad-CAM** heatmaps.

## Datasets
NCT-CRC-HE-100K and CRC-VAL-HE-7K come from Zenodo record 1214456. The quickest way to get them is `python download_data.py --data data`, which downloads the Hugging Face mirror (`1aurent/NCT-CRC-HE`) and writes the images unchanged into the layout below. Downloading the zip files from Zenodo directly also works but is often much slower. Do **not** commit dataset images or model checkpoints.

Expected structure:
```
data/
  NCT-CRC-HE-100K/
    ADI/ BACK/ DEB/ LYM/ MUC/ MUS/ NORM/ STR/ TUM/
  CRC-VAL-HE-7K/
    ADI/ BACK/ DEB/ LYM/ MUC/ MUS/ NORM/ STR/ TUM/
```

## How to run

**Easiest: Google Colab.** Open `notebooks/run_on_colab.ipynb` in Colab, choose a T4 GPU runtime and run the cells in order. The notebook downloads the datasets, runs a quick smoke test, then the full pipeline, and shows the results.

**Locally (GPU recommended):**
```bash
pip install -r requirements.txt
python pipeline.py --data data --output results --epochs 8
```

For a quick smoke test, use `--max-train 200 --max-external 100 --epochs 1 --quantum-train-limit 40 --quantum-epochs 1`.

Pretrained ResNet50 weights are downloaded on first use. Quantum simulation is slow, so the VQC (and, for a fair comparison, logistic regression) is trained on a stratified subset of training features (`--quantum-train-limit`, default 2000).

## Outputs (`results/`)
| File | Contents |
|---|---|
| `metrics.json` | All metrics per model, with 95% bootstrap CIs |
| `roc.png`, `confusion_*.png` | ROC curves and confusion matrices on CRC-VAL-HE-7K |
| `gradcam.png` | Grad-CAM heatmaps on external tumour patches |
| `run_info.json` | Library versions, GPU, and run times |
| `config.json` | Arguments used for the run |
| `predictions.npz`, `*.pt`, `*.joblib` | Predictions and model files (not committed) |

## Results
_Pending a full run._

| Model (CRC-VAL-HE-7K) | Accuracy | ROC-AUC | F1 |
|---|---|---|---|
| ResNet50 (fine-tuned) | – | – | – |
| PCA + logistic regression | – | – | – |
| PCA + VQC (simulated) | – | – | – |

## Research limitations
- Patch-level labels are not equivalent to patient-level diagnosis.
- Potential stain/scanner/site shift must be assessed.
- Independent validation does not guarantee patient-level separation without dataset provenance checks.
- Quantum advantage is **not established**; compare accuracy, runtime and uncertainty against strong classical baselines.
- Binary TUM vs. other-tissue classification does not distinguish all colorectal cancer subtypes.

## Files
- `pipeline.py`: training and evaluation
- `download_data.py`: downloads both datasets into `data/`
- `analysis/eda.py`: dataset decoding, integrity checks and exploratory analysis
- `notebooks/run_on_colab.ipynb`: end-to-end run on Google Colab
- `docs/RESEARCH_WORKFLOW.md`: research workflow and planned improvements
- `requirements.txt`: Python dependencies

## Attribution
Dataset: Kather et al., NCT-CRC-HE-100K / CRC-VAL-HE-7K. Follow the dataset's citation and license terms.

Research prototype by Md Nazmussakib.
