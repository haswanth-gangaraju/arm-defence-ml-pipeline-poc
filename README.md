# Advanced Resource Managers — Senior ML Engineer (SC Cleared) POC

**Role:** Senior Machine Learning Engineer (SC Cleared) | **Rate:** £75-79/hr (~£600-632/day) | **Bristol** | 6 months | Outside IR35

## What This Demonstrates

End-to-end Defence ML pipeline covering all core requirements in the ARM JD:

| JD Requirement | POC Component |
|---|---|
| NLP model development | `NLPEntityExtractor` — BERT-style NER, confidence threshold, batch processing, audit trail |
| Computer Vision anomaly detection | `CVAnomalyDetector` — YOLO-style detection, NMS, IoU, active learning queue |
| Predictive analytics | `GradientBoostingPredictor` — SHAP attribution, CI, model card, feature importance |
| MLOps governance + model lifecycle | `MLflowGovernanceRegistry` — approval gate, REGISTERED→STAGING→PRODUCTION, rollback, audit log |
| Drift detection + automated retraining | `PSIDriftDetector` — PSI calculation, STABLE/WARNING/DRIFTED, retraining callback |
| Secure ML pipeline (SC clearance) | `SecureMLPipelineOrchestrator` — clearance gate, failure propagation, execution audit trail |

## Architecture

```
src/
  defence_ml_pipeline.py        # All pipeline components
tests/
  test_defence_ml_pipeline.py   # 63 tests across 6 test classes
conftest.py
requirements.txt
```

## Key Components

### NLPEntityExtractor (BERT-style NER)
- Confidence-threshold filtering with audit trail
- Entity types: PERSON, ORGANISATION, LOCATION, DATE, EQUIPMENT, UNKNOWN
- Batch processing, per-document entity count reporting

### CVAnomalyDetector (YOLO-style)
- Non-maximum suppression (NMS) with configurable IoU threshold
- Active learning queue for low-confidence detections
- Anomaly classes: SURFACE_DEFECT, STRUCTURAL_ANOMALY, FOREIGN_OBJECT, CALIBRATION_ERROR

### GradientBoostingPredictor
- Linear ensemble prediction with 95% confidence intervals
- SHAP-style per-feature attribution values
- Governance-compliant model card with validation metrics

### MLflowGovernanceRegistry
- Governance approval gate: REGISTERED → approve_for_staging → STAGING → PRODUCTION
- Auto-archives previous production on promotion
- Rollback to most recent archived version
- Full audit log of all stage transitions

### PSIDriftDetector
- PSI < 0.10: STABLE | 0.10–0.25: WARNING | ≥0.25: DRIFTED
- Retraining callback triggered on DRIFTED status
- Multi-feature batch drift checking

### SecureMLPipelineOrchestrator
- SC clearance check per step — fails step and skips downstream if clearance absent
- Exception handling with error capture
- Execution audit trail with step-level status

## Running Tests

```bash
pip install -r requirements.txt
pytest tests/ -v
```

Expected: **63 tests passing**
