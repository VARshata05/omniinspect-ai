# OmniInspect-AI

OmniInspect-AI is a hybrid defect inspection and industrial anomaly detection system designed for CPU-only edge and laptop deployments. It combines a YOLO known-defect detection branch, a PatchCore anomaly detection branch, condition-aware multimodal fusion, and a 3-way triage engine (Accept / Reject / Review), evaluated systematically under illumination shift scenarios on MVTec AD.

## System Architecture

```mermaid
flowchart TD
    Input[Incoming Inspection Image] --> Cond[Condition Estimator: Illumination & Contrast]
    Input --> YOLO[YOLO Branch: Known Defect Detection]
    Input --> PC[PatchCore Branch: Feature & Anomaly Scoring]
    
    YOLO --> Fusion[Condition-Aware Fusion Layer]
    PC --> Fusion
    Cond --> Fusion
    
    Fusion --> Triage[3-Way Triage Engine]
    Triage -->|Score < Tau_Accept & Low Ambiguity| Accept[ACCEPT: Verified Normal]
    Triage -->|Score >= Tau_Reject| Reject[REJECT: Defective]
    Triage -->|Borderline Score OR Shift Uncertainty| Review[REVIEW: Human Expert Queue]
```

## Repository Structure

```text
omniinspect/
├── configs/
│   └── config.yaml             # Single source of truth: seeds, categories, partitions, thresholds
├── data/                       # Dataset directory (e.g. MVTec AD)
├── splits/                     # Leak-free split definitions generated once by scripts/make_splits.py
├── results/                    # Experiment runs, evaluation metrics, confusion matrices
├── src/
│   ├── data/                   # Dataset loaders and split integrity validators
│   ├── shifts/                 # Deterministic illumination shift transforms
│   ├── patchcore_branch/       # PatchCore anomaly branch (ResNet/WideResNet backbones)
│   ├── yolo_branch/            # YOLO known-defect detector branch
│   ├── features/               # Feature extraction and representation modules
│   ├── fusion/                 # Condition-aware adaptive fusion
│   ├── triage/                 # 3-way decision logic (Accept / Reject / Review)
│   ├── eval/                   # Metrics calculation (AUROC, PRO, review load, latency)
│   └── app/                    # Streamlit visual dashboard
├── scripts/
│   ├── make_splits.py          # Deterministic split generation script
│   └── evaluate.py             # Full evaluation pipeline across illumination shifts
├── tests/
│   └── test_smoke.py           # Verification and smoke tests
├── requirements.txt            # Pinned CPU dependencies
└── README.md
```

## Quick Start

### 1. Environment Setup
```powershell
# Create and activate virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1

# Install pinned dependencies
pip install -r requirements.txt
```

### 2. Run Smoke Tests
```powershell
pytest tests/test_smoke.py -v
```

### 3. Generate Leak-Free Splits
```powershell
python scripts/make_splits.py --category bottle
```

