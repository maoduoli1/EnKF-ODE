# EKODE-GNN: Ensemble Kalman ODE Graph Neural Networks for Epilepsy Surgery Outcome Prediction

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Official implementation of **EKODE-GNN**, a unified framework for joint epileptogenic zone (EZ) localization and surgical outcome prediction from stereo-electroencephalography (SEEG) recordings.

## Overview

EKODE-GNN addresses four critical challenges in applying graph neural networks to clinical epilepsy data:

1. **Non-stationary noise** → Ensemble Kalman Filter (EnKF) with learned Kalman gain before ODE integration
2. **SOZ--EZ annotation gap** → Bidirectional Confident Learning correcting false positives and false negatives
3. **Extreme class imbalance (EZ:NEZ ≈ 1:9)** → Dynamic Balanced Prototypes with graph perturbation
4. **Sample-to-patient aggregation** → EZ-Aware Graph Readout with progressive probability injection

### Architecture

```
SEEG → Spatiotemporal Graph (CCM nodes + wPLI edges)
  → CNN Encoder → TCA → EnKF → ODE Diffusion → Onset Pooling
  → [Node Branch: DBP → EZ Localization]
  → [Graph Branch: EAGR → Outcome Prediction]
```

## Key Results (46 patients, 134 seizure segments, 5-fold CV)

| Metric | Value |
|--------|-------|
| Patient-Level AUC | 0.830 ± 0.172 |
| Balanced Accuracy | 0.745 ± 0.128 |
| Specificity | 0.840 ± 0.150 |
| Sensitivity | 0.650 ± 0.122 |

Controlled ablation confirms independent component contributions. EnKF removal causes the largest decline (ΔP-AUC = −0.138).

## Installation

```bash
git clone https://github.com/maoduoli1/EnKF-ODE.git
cd EnKF-ODE
pip install -r requirements.txt
```

**Requirements:** PyTorch ≥ 1.13, torchdiffeq, scikit-learn, pandas, numpy, tqdm

## Quick Start

```bash
# Full model training (5-fold CV)
python bi_train_outcome_ablation.py --ablation full

# Component ablation (all 7 configurations)
python bi_train_outcome_ablation.py --ablation all

# Feature ablation (5 configurations)
python bi_train_feature_ablation.py --ablation all

# Edge type ablation (wPLI vs CCM)
python bi_train_edge_ablation.py --mode all
```

## Repository Structure

| File | Description |
|------|-------------|
| `DCGRN_ODE_Outcome_v4.py` | EKODE-GNN model (EnKF + ODE + DBP + EAGR) |
| `DCGRN_ODE.py` | Base ODE/DiffusionConv modules |
| `bi_train_outcome_ablation.py` | Component ablation experiments |
| `bi_train_feature_ablation.py` | Input feature ablation experiments |
| `bi_train_edge_ablation.py` | Edge type ablation (wPLI vs CCM) |
| `uniimb_modules.py` | Dynamic Balanced Prototypes (ICLR 2026) |
| `soft_label_utils.py` | Bidirectional Confident Learning |
| `dataset_outcome_graph.py` | SEEG graph dataset loader |
| `dataset_ccm_graph.py` | CCM graph construction utilities |

## Data

The model expects SEEG data organized as:
- **Node features**: 6D vectors from CCM (4 dims) + FOOOF spectral parameterization (2 dims)
- **Edge features**: 5-band wPLI functional connectivity matrices
- **Labels**: Node-level EZ/NEZ binary labels + Patient-level Engel I vs II-IV outcomes

## Citation

```bibtex
@article{yan2025ekode,
  title={EKODE-GNN: EZ-Aware Spatiotemporal Graph Networks with Confident Label
         Refinement for Preoperative Drug-Resistant Epilepsy Surgery Outcome Prediction},
  author={Yan, Zibo and Luo, Qiuchen and Wang, Tiancheng and Chan, Sixian and
          Wang, Yalin and Chen, Wei and Hu, Bin},
  journal={IEEE Trans. Biomed. Eng.},
  year={2025},
  note={Under review}
}
```

## License

MIT License. See [LICENSE](LICENSE) for details.
