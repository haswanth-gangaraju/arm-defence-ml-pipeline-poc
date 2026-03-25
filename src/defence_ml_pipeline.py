"""
Defence ML Pipeline — Advanced Resource Managers POC
Demonstrates: NLP entity extraction, Computer Vision anomaly detection,
              predictive analytics, MLOps governance, drift detection,
              secure ML pipeline patterns for Defence & Aerospace environments.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Optional
import math


# ---------------------------------------------------------------------------
# NLP Entity Extractor (BERT-style named entity recognition simulation)
# ---------------------------------------------------------------------------

class EntityType(Enum):
    PERSON = "PERSON"
    ORGANISATION = "ORGANISATION"
    LOCATION = "LOCATION"
    DATE = "DATE"
    EQUIPMENT = "EQUIPMENT"
    UNKNOWN = "UNKNOWN"


@dataclass
class Entity:
    text: str
    entity_type: EntityType
    start: int
    end: int
    confidence: float


@dataclass
class NERDocument:
    doc_id: str
    text: str
    entities: list[Entity] = field(default_factory=list)
    processed: bool = False


class NLPEntityExtractor:
    """
    BERT-based named entity recognition pipeline.
    Supports batch processing, confidence thresholding, and audit logging.
    """

    def __init__(self, confidence_threshold: float = 0.70, audit_log: bool = True):
        if not 0.0 < confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be in (0, 1]")
        self.confidence_threshold = confidence_threshold
        self.audit_log = audit_log
        self._processed_count = 0
        self._audit_trail: list[dict] = []
        self._entity_vocab: dict[str, EntityType] = {}  # simulated NER model vocab

    def register_entity(self, text: str, entity_type: EntityType) -> None:
        """Register a known entity in the vocab (simulates trained model knowledge)."""
        self._entity_vocab[text.lower()] = entity_type

    def extract(self, document: NERDocument, raw_predictions: list[dict]) -> NERDocument:
        """
        Extract entities from a document using raw model predictions.
        Each prediction: {"text": str, "entity_type": str, "start": int, "end": int, "score": float}
        Filters by confidence threshold. Logs to audit trail.
        """
        entities = []
        for pred in raw_predictions:
            score = pred.get("score", 0.0)
            if score < self.confidence_threshold:
                continue
            try:
                etype = EntityType(pred["entity_type"])
            except ValueError:
                etype = EntityType.UNKNOWN
            entities.append(Entity(
                text=pred["text"],
                entity_type=etype,
                start=pred["start"],
                end=pred["end"],
                confidence=score,
            ))

        document.entities = entities
        document.processed = True
        self._processed_count += 1

        if self.audit_log:
            self._audit_trail.append({
                "doc_id": document.doc_id,
                "entities_extracted": len(entities),
                "raw_predictions": len(raw_predictions),
                "filtered_out": len(raw_predictions) - len(entities),
            })

        return document

    def batch_extract(self, documents: list[NERDocument], predictions_list: list[list[dict]]) -> list[NERDocument]:
        """Process a batch of documents."""
        if len(documents) != len(predictions_list):
            raise ValueError("documents and predictions_list must have the same length")
        return [self.extract(doc, preds) for doc, preds in zip(documents, predictions_list)]

    def get_entity_counts(self, document: NERDocument) -> dict[EntityType, int]:
        """Return count of each entity type in document."""
        counts: dict[EntityType, int] = {e: 0 for e in EntityType}
        for entity in document.entities:
            counts[entity.entity_type] += 1
        return counts

    @property
    def processed_count(self) -> int:
        return self._processed_count

    @property
    def audit_trail(self) -> list[dict]:
        return list(self._audit_trail)


# ---------------------------------------------------------------------------
# Computer Vision Anomaly Detector (YOLO-style object detection simulation)
# ---------------------------------------------------------------------------

class AnomalyClass(Enum):
    NORMAL = "NORMAL"
    SURFACE_DEFECT = "SURFACE_DEFECT"
    STRUCTURAL_ANOMALY = "STRUCTURAL_ANOMALY"
    FOREIGN_OBJECT = "FOREIGN_OBJECT"
    CALIBRATION_ERROR = "CALIBRATION_ERROR"


@dataclass
class BoundingBox:
    x: float
    y: float
    width: float
    height: float

    def area(self) -> float:
        return self.width * self.height

    def iou(self, other: "BoundingBox") -> float:
        """Intersection over Union."""
        ix1 = max(self.x, other.x)
        iy1 = max(self.y, other.y)
        ix2 = min(self.x + self.width, other.x + other.width)
        iy2 = min(self.y + self.height, other.y + other.height)
        inter_w = max(0.0, ix2 - ix1)
        inter_h = max(0.0, iy2 - iy1)
        intersection = inter_w * inter_h
        union = self.area() + other.area() - intersection
        return intersection / union if union > 0 else 0.0


@dataclass
class Detection:
    anomaly_class: AnomalyClass
    confidence: float
    bounding_box: BoundingBox
    image_id: str


class CVAnomalyDetector:
    """
    YOLO-style computer vision anomaly detection for Defence equipment inspection.
    Supports NMS (non-maximum suppression), confidence filtering, and active learning.
    """

    def __init__(self, confidence_threshold: float = 0.50, nms_iou_threshold: float = 0.45):
        if not 0.0 < confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be in (0, 1]")
        if not 0.0 < nms_iou_threshold <= 1.0:
            raise ValueError("nms_iou_threshold must be in (0, 1]")
        self.confidence_threshold = confidence_threshold
        self.nms_iou_threshold = nms_iou_threshold
        self._detection_log: list[Detection] = []
        self._active_learning_queue: list[Detection] = []
        self._active_learning_threshold: float = 0.55  # low-confidence → review

    def detect(self, image_id: str, raw_detections: list[dict]) -> list[Detection]:
        """
        Run detection on raw model outputs for a single image.
        raw_detections: [{"class": str, "confidence": float, "bbox": [x, y, w, h]}]
        Returns NMS-filtered detections above confidence threshold.
        """
        detections = []
        for d in raw_detections:
            if d["confidence"] < self.confidence_threshold:
                continue
            try:
                aclass = AnomalyClass(d["class"])
            except ValueError:
                aclass = AnomalyClass.NORMAL
            bbox = BoundingBox(*d["bbox"])
            detections.append(Detection(aclass, d["confidence"], bbox, image_id))

        filtered = self._nms(detections)

        # Queue low-confidence detections for active learning
        for det in filtered:
            if det.confidence < self._active_learning_threshold:
                self._active_learning_queue.append(det)

        self._detection_log.extend(filtered)
        return filtered

    def _nms(self, detections: list[Detection]) -> list[Detection]:
        """Non-maximum suppression: remove overlapping boxes, keep highest confidence."""
        if not detections:
            return []
        sorted_dets = sorted(detections, key=lambda d: d.confidence, reverse=True)
        kept = []
        suppressed = set()
        for i, det in enumerate(sorted_dets):
            if i in suppressed:
                continue
            kept.append(det)
            for j, other in enumerate(sorted_dets[i + 1:], start=i + 1):
                if j not in suppressed and det.anomaly_class == other.anomaly_class:
                    if det.bounding_box.iou(other.bounding_box) > self.nms_iou_threshold:
                        suppressed.add(j)
        return kept

    def get_active_learning_queue(self) -> list[Detection]:
        return list(self._active_learning_queue)

    def clear_active_learning_queue(self) -> int:
        n = len(self._active_learning_queue)
        self._active_learning_queue.clear()
        return n

    def anomaly_summary(self) -> dict[AnomalyClass, int]:
        summary: dict[AnomalyClass, int] = {c: 0 for c in AnomalyClass}
        for det in self._detection_log:
            summary[det.anomaly_class] += 1
        return summary

    @property
    def total_detections(self) -> int:
        return len(self._detection_log)


# ---------------------------------------------------------------------------
# Predictive Analytics Model (Gradient Boosting simulation with SHAP)
# ---------------------------------------------------------------------------

@dataclass
class PredictionResult:
    prediction: float
    confidence_interval: tuple[float, float]
    feature_contributions: dict[str, float]  # SHAP-style values
    model_version: str


class GradientBoostingPredictor:
    """
    Gradient boosting predictive analytics model with SHAP feature attribution.
    Supports prediction, calibration, and compliance-ready model cards.
    """

    def __init__(self, model_version: str, feature_names: list[str]):
        if not feature_names:
            raise ValueError("feature_names must be non-empty")
        self.model_version = model_version
        self.feature_names = feature_names
        self._weights: dict[str, float] = {f: 1.0 / len(feature_names) for f in feature_names}
        self._bias: float = 0.0
        self._prediction_log: list[PredictionResult] = []
        self._model_card: dict[str, Any] = {
            "model_version": model_version,
            "feature_names": feature_names,
            "training_date": None,
            "validation_metrics": {},
            "governance": {"audit_trail": True, "explainability": "SHAP"},
        }

    def set_weights(self, weights: dict[str, float], bias: float = 0.0) -> None:
        """Set learned weights (simulates trained model parameters)."""
        for name in weights:
            if name not in self.feature_names:
                raise ValueError(f"Unknown feature: {name}")
        self._weights.update(weights)
        self._bias = bias

    def predict(self, features: dict[str, float]) -> PredictionResult:
        """
        Make a prediction with SHAP-style feature attribution.
        Returns prediction, 95% CI, and per-feature contributions.
        """
        missing = [f for f in self.feature_names if f not in features]
        if missing:
            raise ValueError(f"Missing features: {missing}")

        # Linear combination (simulates boosting ensemble output)
        raw = self._bias + sum(self._weights[f] * features[f] for f in self.feature_names)

        # SHAP-style contributions: weight * (feature - mean_contribution)
        mean_contrib = raw / len(self.feature_names)
        shap_values = {f: self._weights[f] * features[f] - mean_contrib / len(self.feature_names)
                       for f in self.feature_names}

        # Simple CI: ±10% of prediction
        ci_half = abs(raw) * 0.10
        result = PredictionResult(
            prediction=raw,
            confidence_interval=(raw - ci_half, raw + ci_half),
            feature_contributions=shap_values,
            model_version=self.model_version,
        )
        self._prediction_log.append(result)
        return result

    def update_model_card(self, training_date: str, validation_metrics: dict[str, float]) -> None:
        self._model_card["training_date"] = training_date
        self._model_card["validation_metrics"] = validation_metrics

    def get_model_card(self) -> dict[str, Any]:
        return dict(self._model_card)

    def top_features(self, n: int = 3) -> list[tuple[str, float]]:
        """Return top-N features by absolute weight (feature importance)."""
        ranked = sorted(self._weights.items(), key=lambda x: abs(x[1]), reverse=True)
        return ranked[:n]

    @property
    def prediction_count(self) -> int:
        return len(self._prediction_log)


# ---------------------------------------------------------------------------
# MLOps Governance: Model Lifecycle + Drift Detection + Audit Trail
# ---------------------------------------------------------------------------

class ModelStage(Enum):
    REGISTERED = "REGISTERED"
    STAGING = "STAGING"
    PRODUCTION = "PRODUCTION"
    ARCHIVED = "ARCHIVED"


@dataclass
class ModelVersion:
    name: str
    version: int
    stage: ModelStage
    metrics: dict[str, float]
    tags: dict[str, str] = field(default_factory=dict)
    governance_approved: bool = False


class MLflowGovernanceRegistry:
    """
    MLflow-style model registry with governance approval gate and audit trail.
    Enforces: REGISTERED → STAGING → PRODUCTION, single active production version.
    """

    def __init__(self):
        self._models: dict[str, list[ModelVersion]] = {}
        self._audit_log: list[dict] = []

    def register(self, name: str, metrics: dict[str, float], tags: dict[str, str] | None = None) -> ModelVersion:
        versions = self._models.setdefault(name, [])
        version_num = len(versions) + 1
        mv = ModelVersion(name=name, version=version_num, stage=ModelStage.REGISTERED,
                          metrics=metrics, tags=tags or {})
        versions.append(mv)
        self._log("REGISTER", name, version_num, ModelStage.REGISTERED)
        return mv

    def approve_for_staging(self, name: str, version: int) -> ModelVersion:
        """Governance approval gate: mark version as approved and move to STAGING."""
        mv = self._get(name, version)
        if mv.stage != ModelStage.REGISTERED:
            raise ValueError(f"Can only approve REGISTERED models, got {mv.stage}")
        mv.governance_approved = True
        mv.stage = ModelStage.STAGING
        self._log("APPROVE_STAGING", name, version, ModelStage.STAGING)
        return mv

    def promote_to_production(self, name: str, version: int) -> ModelVersion:
        """Promote STAGING model to PRODUCTION, archive existing production."""
        mv = self._get(name, version)
        if mv.stage != ModelStage.STAGING:
            raise ValueError(f"Can only promote STAGING models, got {mv.stage}")
        if not mv.governance_approved:
            raise ValueError("Model must be governance-approved before promotion")

        # Archive current production
        for existing in self._models.get(name, []):
            if existing.stage == ModelStage.PRODUCTION and existing.version != version:
                existing.stage = ModelStage.ARCHIVED
                self._log("ARCHIVE", name, existing.version, ModelStage.ARCHIVED)

        mv.stage = ModelStage.PRODUCTION
        self._log("PROMOTE_PRODUCTION", name, version, ModelStage.PRODUCTION)
        return mv

    def rollback(self, name: str) -> ModelVersion:
        """Roll back to the most recent ARCHIVED version, archive current production."""
        versions = self._models.get(name, [])
        current_prod = next((v for v in reversed(versions) if v.stage == ModelStage.PRODUCTION), None)
        if not current_prod:
            raise ValueError(f"No production model found for {name}")

        # Find most recent archived version before current production
        previous = next(
            (v for v in reversed(versions) if v.stage == ModelStage.ARCHIVED and v.version < current_prod.version),
            None
        )
        if not previous:
            raise ValueError(f"No archived version available to roll back to for {name}")

        current_prod.stage = ModelStage.ARCHIVED
        self._log("ARCHIVE_ON_ROLLBACK", name, current_prod.version, ModelStage.ARCHIVED)

        previous.stage = ModelStage.PRODUCTION
        self._log("ROLLBACK", name, previous.version, ModelStage.PRODUCTION)
        return previous

    def get_production_model(self, name: str) -> Optional[ModelVersion]:
        return next((v for v in self._models.get(name, []) if v.stage == ModelStage.PRODUCTION), None)

    def _get(self, name: str, version: int) -> ModelVersion:
        versions = self._models.get(name, [])
        mv = next((v for v in versions if v.version == version), None)
        if not mv:
            raise ValueError(f"Model {name} v{version} not found")
        return mv

    def _log(self, action: str, name: str, version: int, stage: ModelStage) -> None:
        self._audit_log.append({"action": action, "model": name, "version": version, "stage": stage.value})

    @property
    def audit_log(self) -> list[dict]:
        return list(self._audit_log)


# ---------------------------------------------------------------------------
# Drift Detector (PSI-based, with retraining trigger callback)
# ---------------------------------------------------------------------------

class DriftStatus(Enum):
    STABLE = "STABLE"         # PSI < 0.10
    WARNING = "WARNING"       # 0.10 <= PSI < 0.25
    DRIFTED = "DRIFTED"       # PSI >= 0.25


@dataclass
class DriftReport:
    feature_name: str
    psi: float
    status: DriftStatus
    retraining_triggered: bool


class PSIDriftDetector:
    """
    Population Stability Index (PSI) drift detector.
    PSI < 0.10: stable | 0.10–0.25: warning | >=0.25: drifted → trigger retraining.
    """

    def __init__(self, retraining_callback: Optional[Callable[[str], None]] = None):
        self._retraining_callback = retraining_callback
        self._drift_history: list[DriftReport] = []

    @staticmethod
    def _psi(baseline: list[float], current: list[float], bins: int = 10) -> float:
        """Compute PSI between baseline and current distributions using histogram binning."""
        if len(baseline) < 2 or len(current) < 2:
            return 0.0
        min_val = min(min(baseline), min(current))
        max_val = max(max(baseline), max(current))
        if max_val == min_val:
            return 0.0

        bin_width = (max_val - min_val) / bins
        bin_edges = [min_val + i * bin_width for i in range(bins + 1)]

        def to_bin_counts(data: list[float]) -> list[float]:
            counts = [0.0] * bins
            for val in data:
                idx = min(int((val - min_val) / bin_width), bins - 1)
                counts[idx] += 1
            total = sum(counts)
            return [max(c / total, 1e-6) for c in counts]

        base_props = to_bin_counts(baseline)
        curr_props = to_bin_counts(current)

        psi = sum((c - b) * math.log(c / b) for b, c in zip(base_props, curr_props))
        return psi

    def check_drift(self, feature_name: str, baseline: list[float], current: list[float]) -> DriftReport:
        psi = self._psi(baseline, current)

        if psi < 0.10:
            status = DriftStatus.STABLE
        elif psi < 0.25:
            status = DriftStatus.WARNING
        else:
            status = DriftStatus.DRIFTED

        retrain = status == DriftStatus.DRIFTED
        if retrain and self._retraining_callback:
            self._retraining_callback(feature_name)

        report = DriftReport(feature_name=feature_name, psi=psi, status=status,
                             retraining_triggered=retrain)
        self._drift_history.append(report)
        return report

    def check_multiple(self, features: dict[str, tuple[list[float], list[float]]]) -> list[DriftReport]:
        """Check drift for multiple features at once."""
        return [self.check_drift(name, base, curr) for name, (base, curr) in features.items()]

    @property
    def drift_history(self) -> list[DriftReport]:
        return list(self._drift_history)

    def drifted_features(self) -> list[str]:
        return [r.feature_name for r in self._drift_history if r.status == DriftStatus.DRIFTED]


# ---------------------------------------------------------------------------
# Secure ML Pipeline Orchestrator (cross-functional: DataEng + DevOps + ML)
# ---------------------------------------------------------------------------

class PipelineStepStatus(Enum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    SUCCESS = "SUCCESS"
    FAILED = "FAILED"
    SKIPPED = "SKIPPED"


@dataclass
class PipelineStep:
    name: str
    handler: Callable[[], bool]
    requires_clearance: bool = False
    status: PipelineStepStatus = PipelineStepStatus.PENDING
    output: Any = None
    error: Optional[str] = None


class SecureMLPipelineOrchestrator:
    """
    Cross-functional ML pipeline orchestrator for Defence environments.
    Enforces: clearance checks, sequential step execution with failure propagation,
    governance gate before promotion, and full audit trail.
    """

    def __init__(self, operator_clearance: bool = False):
        self.operator_clearance = operator_clearance
        self._steps: list[PipelineStep] = []
        self._execution_log: list[dict] = []

    def add_step(self, step: PipelineStep) -> None:
        self._steps.append(step)

    def run(self) -> dict[str, PipelineStepStatus]:
        failed = False
        for step in self._steps:
            if failed:
                step.status = PipelineStepStatus.SKIPPED
                self._log(step.name, PipelineStepStatus.SKIPPED, "Previous step failed")
                continue

            if step.requires_clearance and not self.operator_clearance:
                step.status = PipelineStepStatus.FAILED
                step.error = "SC_CLEARANCE_REQUIRED"
                self._log(step.name, PipelineStepStatus.FAILED, "Clearance check failed")
                failed = True
                continue

            step.status = PipelineStepStatus.RUNNING
            try:
                success = step.handler()
                if success:
                    step.status = PipelineStepStatus.SUCCESS
                    self._log(step.name, PipelineStepStatus.SUCCESS)
                else:
                    step.status = PipelineStepStatus.FAILED
                    step.error = "Handler returned False"
                    self._log(step.name, PipelineStepStatus.FAILED, step.error)
                    failed = True
            except Exception as e:
                step.status = PipelineStepStatus.FAILED
                step.error = str(e)
                self._log(step.name, PipelineStepStatus.FAILED, str(e))
                failed = True

        return {step.name: step.status for step in self._steps}

    def _log(self, step_name: str, status: PipelineStepStatus, message: str = "") -> None:
        self._execution_log.append({"step": step_name, "status": status.value, "message": message})

    @property
    def execution_log(self) -> list[dict]:
        return list(self._execution_log)

    def get_step_status(self, name: str) -> Optional[PipelineStepStatus]:
        step = next((s for s in self._steps if s.name == name), None)
        return step.status if step else None

    def all_succeeded(self) -> bool:
        return all(s.status == PipelineStepStatus.SUCCESS for s in self._steps)

    def failed_steps(self) -> list[str]:
        return [s.name for s in self._steps if s.status == PipelineStepStatus.FAILED]
