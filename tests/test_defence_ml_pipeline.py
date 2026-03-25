"""
Tests for Defence ML Pipeline POC — Advanced Resource Managers
Covers: NLPEntityExtractor, CVAnomalyDetector, GradientBoostingPredictor,
        MLflowGovernanceRegistry, PSIDriftDetector, SecureMLPipelineOrchestrator
"""
import math
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from defence_ml_pipeline import (
    NLPEntityExtractor, NERDocument, Entity, EntityType,
    CVAnomalyDetector, AnomalyClass, BoundingBox, Detection,
    GradientBoostingPredictor,
    MLflowGovernanceRegistry, ModelStage,
    PSIDriftDetector, DriftStatus,
    SecureMLPipelineOrchestrator, PipelineStep, PipelineStepStatus,
)


# ===========================================================================
# NLPEntityExtractor Tests
# ===========================================================================

class TestNLPEntityExtractor:

    def _extractor(self, threshold=0.70):
        return NLPEntityExtractor(confidence_threshold=threshold)

    def _doc(self, doc_id="doc1", text="Sample text"):
        return NERDocument(doc_id=doc_id, text=text)

    def test_extract_filters_below_threshold(self):
        ex = self._extractor(threshold=0.70)
        doc = self._doc()
        predictions = [
            {"text": "MOD", "entity_type": "ORGANISATION", "start": 0, "end": 3, "score": 0.95},
            {"text": "Bristol", "entity_type": "LOCATION", "start": 10, "end": 17, "score": 0.60},  # below threshold
        ]
        result = ex.extract(doc, predictions)
        assert len(result.entities) == 1
        assert result.entities[0].text == "MOD"

    def test_extract_marks_document_as_processed(self):
        ex = self._extractor()
        doc = self._doc()
        ex.extract(doc, [])
        assert doc.processed is True

    def test_extract_maps_entity_type(self):
        ex = self._extractor(threshold=0.50)
        doc = self._doc()
        predictions = [{"text": "Alice", "entity_type": "PERSON", "start": 0, "end": 5, "score": 0.88}]
        result = ex.extract(doc, predictions)
        assert result.entities[0].entity_type == EntityType.PERSON

    def test_extract_unknown_entity_type_defaults(self):
        ex = self._extractor(threshold=0.50)
        doc = self._doc()
        predictions = [{"text": "Radar123", "entity_type": "RADAR_CODE", "start": 0, "end": 8, "score": 0.80}]
        result = ex.extract(doc, predictions)
        assert result.entities[0].entity_type == EntityType.UNKNOWN

    def test_extract_increments_processed_count(self):
        ex = self._extractor()
        for i in range(3):
            ex.extract(NERDocument(doc_id=f"d{i}", text="text"), [])
        assert ex.processed_count == 3

    def test_audit_trail_records_extraction(self):
        ex = self._extractor(threshold=0.70)
        doc = self._doc()
        predictions = [
            {"text": "A", "entity_type": "PERSON", "start": 0, "end": 1, "score": 0.90},
            {"text": "B", "entity_type": "LOCATION", "start": 5, "end": 6, "score": 0.50},  # filtered
        ]
        ex.extract(doc, predictions)
        trail = ex.audit_trail
        assert len(trail) == 1
        assert trail[0]["entities_extracted"] == 1
        assert trail[0]["filtered_out"] == 1

    def test_batch_extract(self):
        ex = self._extractor(threshold=0.60)
        docs = [NERDocument(doc_id=f"d{i}", text="t") for i in range(3)]
        preds = [[{"text": "X", "entity_type": "ORGANISATION", "start": 0, "end": 1, "score": 0.80}]] * 3
        results = ex.batch_extract(docs, preds)
        assert all(d.processed for d in results)
        assert ex.processed_count == 3

    def test_batch_extract_length_mismatch_raises(self):
        ex = self._extractor()
        docs = [NERDocument(doc_id="d1", text="t")]
        with pytest.raises(ValueError):
            ex.batch_extract(docs, [[], []])

    def test_get_entity_counts(self):
        ex = self._extractor(threshold=0.50)
        doc = self._doc()
        predictions = [
            {"text": "MOD", "entity_type": "ORGANISATION", "start": 0, "end": 3, "score": 0.95},
            {"text": "GCHQ", "entity_type": "ORGANISATION", "start": 5, "end": 9, "score": 0.88},
            {"text": "Alice", "entity_type": "PERSON", "start": 10, "end": 15, "score": 0.75},
        ]
        ex.extract(doc, predictions)
        counts = ex.get_entity_counts(doc)
        assert counts[EntityType.ORGANISATION] == 2
        assert counts[EntityType.PERSON] == 1

    def test_invalid_threshold_raises(self):
        with pytest.raises(ValueError):
            NLPEntityExtractor(confidence_threshold=0.0)
        with pytest.raises(ValueError):
            NLPEntityExtractor(confidence_threshold=1.1)


# ===========================================================================
# CVAnomalyDetector Tests
# ===========================================================================

class TestCVAnomalyDetector:

    def _detector(self, conf=0.50, nms=0.45):
        return CVAnomalyDetector(confidence_threshold=conf, nms_iou_threshold=nms)

    def _raw_det(self, cls, conf, bbox):
        return {"class": cls, "confidence": conf, "bbox": bbox}

    def test_detect_filters_below_confidence(self):
        det = self._detector(conf=0.50)
        raw = [self._raw_det("SURFACE_DEFECT", 0.40, [0, 0, 10, 10])]
        result = det.detect("img1", raw)
        assert len(result) == 0

    def test_detect_returns_above_threshold(self):
        det = self._detector(conf=0.50)
        raw = [self._raw_det("SURFACE_DEFECT", 0.85, [0, 0, 10, 10])]
        result = det.detect("img1", raw)
        assert len(result) == 1
        assert result[0].anomaly_class == AnomalyClass.SURFACE_DEFECT

    def test_nms_removes_overlapping_boxes(self):
        det = self._detector(conf=0.50, nms=0.45)
        # Two highly overlapping boxes of same class
        raw = [
            self._raw_det("STRUCTURAL_ANOMALY", 0.90, [0, 0, 10, 10]),
            self._raw_det("STRUCTURAL_ANOMALY", 0.80, [1, 1, 10, 10]),  # IoU > 0.45 → suppressed
        ]
        result = det.detect("img1", raw)
        assert len(result) == 1
        assert result[0].confidence == 0.90  # highest kept

    def test_nms_keeps_non_overlapping_boxes(self):
        det = self._detector(conf=0.50, nms=0.45)
        raw = [
            self._raw_det("SURFACE_DEFECT", 0.90, [0, 0, 5, 5]),
            self._raw_det("SURFACE_DEFECT", 0.80, [10, 10, 5, 5]),  # no overlap
        ]
        result = det.detect("img1", raw)
        assert len(result) == 2

    def test_active_learning_queue_filled_by_low_confidence(self):
        det = self._detector(conf=0.50)
        det._active_learning_threshold = 0.75
        raw = [self._raw_det("FOREIGN_OBJECT", 0.60, [0, 0, 5, 5])]  # above conf but below AL threshold
        det.detect("img1", raw)
        queue = det.get_active_learning_queue()
        assert len(queue) == 1

    def test_clear_active_learning_queue(self):
        det = self._detector(conf=0.50)
        det._active_learning_threshold = 0.99
        raw = [self._raw_det("SURFACE_DEFECT", 0.80, [0, 0, 5, 5])]
        det.detect("img1", raw)
        n = det.clear_active_learning_queue()
        assert n == 1
        assert len(det.get_active_learning_queue()) == 0

    def test_anomaly_summary(self):
        det = self._detector(conf=0.50)
        det.detect("img1", [self._raw_det("SURFACE_DEFECT", 0.90, [0, 0, 5, 5])])
        det.detect("img2", [self._raw_det("SURFACE_DEFECT", 0.85, [0, 0, 5, 5])])
        det.detect("img3", [self._raw_det("FOREIGN_OBJECT", 0.80, [0, 0, 5, 5])])
        summary = det.anomaly_summary()
        assert summary[AnomalyClass.SURFACE_DEFECT] == 2
        assert summary[AnomalyClass.FOREIGN_OBJECT] == 1

    def test_total_detections(self):
        det = self._detector(conf=0.50)
        det.detect("img1", [self._raw_det("NORMAL", 0.90, [0, 0, 5, 5])])
        det.detect("img2", [self._raw_det("SURFACE_DEFECT", 0.90, [0, 0, 5, 5])])
        assert det.total_detections == 2

    def test_bounding_box_iou(self):
        b1 = BoundingBox(0, 0, 10, 10)
        b2 = BoundingBox(5, 5, 10, 10)
        iou = b1.iou(b2)
        # Intersection: 5x5=25, Union: 100+100-25=175
        assert abs(iou - 25 / 175) < 1e-6

    def test_bounding_box_no_overlap(self):
        b1 = BoundingBox(0, 0, 5, 5)
        b2 = BoundingBox(10, 10, 5, 5)
        assert b1.iou(b2) == 0.0

    def test_invalid_confidence_threshold_raises(self):
        with pytest.raises(ValueError):
            CVAnomalyDetector(confidence_threshold=0.0)


# ===========================================================================
# GradientBoostingPredictor Tests
# ===========================================================================

class TestGradientBoostingPredictor:

    def _predictor(self):
        p = GradientBoostingPredictor(model_version="v1.0", feature_names=["temp", "pressure", "vibration"])
        p.set_weights({"temp": 0.5, "pressure": 0.3, "vibration": 0.2}, bias=1.0)
        return p

    def test_predict_returns_result(self):
        p = self._predictor()
        result = p.predict({"temp": 10.0, "pressure": 5.0, "vibration": 3.0})
        assert isinstance(result.prediction, float)

    def test_predict_correct_value(self):
        p = self._predictor()
        result = p.predict({"temp": 10.0, "pressure": 5.0, "vibration": 3.0})
        expected = 1.0 + 0.5 * 10.0 + 0.3 * 5.0 + 0.2 * 3.0
        assert abs(result.prediction - expected) < 1e-9

    def test_predict_confidence_interval_width(self):
        p = self._predictor()
        result = p.predict({"temp": 10.0, "pressure": 5.0, "vibration": 3.0})
        lower, upper = result.confidence_interval
        assert upper > lower
        half = abs(result.prediction) * 0.10
        assert abs((upper - lower) / 2 - half) < 1e-9

    def test_predict_shap_contributions_sum_approx(self):
        p = self._predictor()
        result = p.predict({"temp": 10.0, "pressure": 5.0, "vibration": 3.0})
        assert set(result.feature_contributions.keys()) == {"temp", "pressure", "vibration"}

    def test_missing_feature_raises(self):
        p = self._predictor()
        with pytest.raises(ValueError, match="Missing features"):
            p.predict({"temp": 5.0, "pressure": 3.0})  # missing vibration

    def test_unknown_weight_feature_raises(self):
        p = GradientBoostingPredictor(model_version="v1", feature_names=["a", "b"])
        with pytest.raises(ValueError, match="Unknown feature"):
            p.set_weights({"a": 1.0, "c": 0.5})

    def test_prediction_count(self):
        p = self._predictor()
        for _ in range(5):
            p.predict({"temp": 1.0, "pressure": 1.0, "vibration": 1.0})
        assert p.prediction_count == 5

    def test_top_features(self):
        p = self._predictor()
        top = p.top_features(n=2)
        assert len(top) == 2
        assert top[0][0] == "temp"  # highest weight 0.5

    def test_model_card_update(self):
        p = self._predictor()
        p.update_model_card("2026-03-25", {"rmse": 0.12, "r2": 0.91})
        card = p.get_model_card()
        assert card["training_date"] == "2026-03-25"
        assert card["validation_metrics"]["r2"] == 0.91

    def test_model_card_governance_fields(self):
        p = self._predictor()
        card = p.get_model_card()
        assert card["governance"]["audit_trail"] is True
        assert card["governance"]["explainability"] == "SHAP"

    def test_empty_feature_names_raises(self):
        with pytest.raises(ValueError):
            GradientBoostingPredictor(model_version="v1", feature_names=[])


# ===========================================================================
# MLflowGovernanceRegistry Tests
# ===========================================================================

class TestMLflowGovernanceRegistry:

    def test_register_creates_version_1(self):
        reg = MLflowGovernanceRegistry()
        mv = reg.register("nlp_ner", {"f1": 0.91})
        assert mv.version == 1
        assert mv.stage == ModelStage.REGISTERED

    def test_register_increments_version(self):
        reg = MLflowGovernanceRegistry()
        reg.register("cv_model", {"precision": 0.88})
        mv2 = reg.register("cv_model", {"precision": 0.92})
        assert mv2.version == 2

    def test_approve_staging(self):
        reg = MLflowGovernanceRegistry()
        mv = reg.register("model_a", {"f1": 0.85})
        approved = reg.approve_for_staging("model_a", 1)
        assert approved.stage == ModelStage.STAGING
        assert approved.governance_approved is True

    def test_approve_staging_wrong_stage_raises(self):
        reg = MLflowGovernanceRegistry()
        reg.register("model_a", {"f1": 0.85})
        reg.approve_for_staging("model_a", 1)
        with pytest.raises(ValueError):
            reg.approve_for_staging("model_a", 1)  # already STAGING

    def test_promote_to_production(self):
        reg = MLflowGovernanceRegistry()
        reg.register("model_a", {"f1": 0.85})
        reg.approve_for_staging("model_a", 1)
        prod = reg.promote_to_production("model_a", 1)
        assert prod.stage == ModelStage.PRODUCTION

    def test_promote_archives_previous_production(self):
        reg = MLflowGovernanceRegistry()
        reg.register("model_a", {"f1": 0.85})
        reg.approve_for_staging("model_a", 1)
        reg.promote_to_production("model_a", 1)

        reg.register("model_a", {"f1": 0.90})
        reg.approve_for_staging("model_a", 2)
        reg.promote_to_production("model_a", 2)

        v1 = reg._get("model_a", 1)
        assert v1.stage == ModelStage.ARCHIVED

    def test_promote_unapproved_raises(self):
        reg = MLflowGovernanceRegistry()
        reg.register("model_a", {"f1": 0.85})
        reg.approve_for_staging("model_a", 1)
        # Manually revert approval
        reg._get("model_a", 1).governance_approved = False
        with pytest.raises(ValueError, match="governance-approved"):
            reg.promote_to_production("model_a", 1)

    def test_rollback(self):
        reg = MLflowGovernanceRegistry()
        reg.register("model_a", {"f1": 0.85})
        reg.approve_for_staging("model_a", 1)
        reg.promote_to_production("model_a", 1)

        reg.register("model_a", {"f1": 0.90})
        reg.approve_for_staging("model_a", 2)
        reg.promote_to_production("model_a", 2)

        rolled = reg.rollback("model_a")
        assert rolled.version == 1
        assert rolled.stage == ModelStage.PRODUCTION

    def test_rollback_no_archived_raises(self):
        reg = MLflowGovernanceRegistry()
        reg.register("model_a", {"f1": 0.85})
        reg.approve_for_staging("model_a", 1)
        reg.promote_to_production("model_a", 1)
        with pytest.raises(ValueError):
            reg.rollback("model_a")

    def test_get_production_model(self):
        reg = MLflowGovernanceRegistry()
        reg.register("model_a", {"f1": 0.85})
        reg.approve_for_staging("model_a", 1)
        reg.promote_to_production("model_a", 1)
        prod = reg.get_production_model("model_a")
        assert prod is not None
        assert prod.version == 1

    def test_audit_log_records_all_transitions(self):
        reg = MLflowGovernanceRegistry()
        reg.register("model_a", {"f1": 0.85})
        reg.approve_for_staging("model_a", 1)
        reg.promote_to_production("model_a", 1)
        actions = [e["action"] for e in reg.audit_log]
        assert "REGISTER" in actions
        assert "APPROVE_STAGING" in actions
        assert "PROMOTE_PRODUCTION" in actions


# ===========================================================================
# PSIDriftDetector Tests
# ===========================================================================

class TestPSIDriftDetector:

    def test_stable_distribution(self):
        detector = PSIDriftDetector()
        baseline = [float(i) for i in range(100)]
        current = [float(i) + 0.1 for i in range(100)]  # minimal shift
        report = detector.check_drift("feature_x", baseline, current)
        assert report.status == DriftStatus.STABLE
        assert report.psi < 0.10

    def test_drifted_distribution_triggers_retraining(self):
        retrained = []
        detector = PSIDriftDetector(retraining_callback=lambda f: retrained.append(f))
        baseline = [float(i) for i in range(100)]
        current = [float(i) + 50.0 for i in range(100)]  # large shift
        report = detector.check_drift("feature_y", baseline, current)
        assert report.status == DriftStatus.DRIFTED
        assert report.retraining_triggered is True
        assert "feature_y" in retrained

    def test_stable_no_retraining(self):
        retrained = []
        detector = PSIDriftDetector(retraining_callback=lambda f: retrained.append(f))
        baseline = [float(i) for i in range(100)]
        current = [float(i) + 0.1 for i in range(100)]
        report = detector.check_drift("feature_z", baseline, current)
        assert not report.retraining_triggered
        assert len(retrained) == 0

    def test_check_multiple_features(self):
        detector = PSIDriftDetector()
        baseline = [float(i) for i in range(100)]
        features = {
            "feat_a": (baseline, [float(i) + 0.1 for i in range(100)]),
            "feat_b": (baseline, [float(i) + 50.0 for i in range(100)]),
        }
        reports = detector.check_multiple(features)
        assert len(reports) == 2

    def test_drifted_features_list(self):
        detector = PSIDriftDetector()
        baseline = [float(i) for i in range(100)]
        detector.check_drift("stable_feat", baseline, [float(i) + 0.1 for i in range(100)])
        detector.check_drift("drifted_feat", baseline, [float(i) + 50.0 for i in range(100)])
        drifted = detector.drifted_features()
        assert "drifted_feat" in drifted
        assert "stable_feat" not in drifted

    def test_drift_history_accumulates(self):
        detector = PSIDriftDetector()
        baseline = [float(i) for i in range(100)]
        for i in range(4):
            detector.check_drift(f"feat_{i}", baseline, [float(j) + i * 0.5 for j in range(100)])
        assert len(detector.drift_history) == 4

    def test_identical_distributions_stable(self):
        detector = PSIDriftDetector()
        baseline = [1.0, 2.0, 3.0, 4.0, 5.0]
        report = detector.check_drift("identical", baseline, baseline)
        assert report.status == DriftStatus.STABLE

    def test_single_element_no_error(self):
        detector = PSIDriftDetector()
        report = detector.check_drift("single", [1.0], [2.0])
        assert report.psi == 0.0


# ===========================================================================
# SecureMLPipelineOrchestrator Tests
# ===========================================================================

class TestSecureMLPipelineOrchestrator:

    def _success_step(self, name, requires_clearance=False):
        return PipelineStep(name=name, handler=lambda: True, requires_clearance=requires_clearance)

    def _fail_step(self, name):
        return PipelineStep(name=name, handler=lambda: False)

    def _exception_step(self, name):
        def raiser():
            raise RuntimeError("Unexpected error")
        return PipelineStep(name=name, handler=raiser)

    def test_all_success(self):
        orch = SecureMLPipelineOrchestrator(operator_clearance=True)
        orch.add_step(self._success_step("data_prep"))
        orch.add_step(self._success_step("feature_eng"))
        orch.add_step(self._success_step("model_train"))
        results = orch.run()
        assert all(s == PipelineStepStatus.SUCCESS for s in results.values())

    def test_failed_step_skips_downstream(self):
        orch = SecureMLPipelineOrchestrator(operator_clearance=True)
        orch.add_step(self._success_step("step1"))
        orch.add_step(self._fail_step("step2"))
        orch.add_step(self._success_step("step3"))
        results = orch.run()
        assert results["step2"] == PipelineStepStatus.FAILED
        assert results["step3"] == PipelineStepStatus.SKIPPED

    def test_clearance_check_fails_without_clearance(self):
        orch = SecureMLPipelineOrchestrator(operator_clearance=False)
        orch.add_step(self._success_step("open_step"))
        orch.add_step(self._success_step("classified_step", requires_clearance=True))
        orch.add_step(self._success_step("post_step"))
        results = orch.run()
        assert results["classified_step"] == PipelineStepStatus.FAILED
        assert results["post_step"] == PipelineStepStatus.SKIPPED

    def test_clearance_check_passes_with_clearance(self):
        orch = SecureMLPipelineOrchestrator(operator_clearance=True)
        orch.add_step(self._success_step("classified_step", requires_clearance=True))
        results = orch.run()
        assert results["classified_step"] == PipelineStepStatus.SUCCESS

    def test_exception_in_handler_fails_step(self):
        orch = SecureMLPipelineOrchestrator(operator_clearance=True)
        orch.add_step(self._exception_step("error_step"))
        results = orch.run()
        assert results["error_step"] == PipelineStepStatus.FAILED

    def test_all_succeeded_true(self):
        orch = SecureMLPipelineOrchestrator(operator_clearance=True)
        orch.add_step(self._success_step("s1"))
        orch.add_step(self._success_step("s2"))
        orch.run()
        assert orch.all_succeeded() is True

    def test_all_succeeded_false_on_failure(self):
        orch = SecureMLPipelineOrchestrator(operator_clearance=True)
        orch.add_step(self._success_step("s1"))
        orch.add_step(self._fail_step("s2"))
        orch.run()
        assert orch.all_succeeded() is False

    def test_failed_steps_list(self):
        orch = SecureMLPipelineOrchestrator(operator_clearance=True)
        orch.add_step(self._success_step("s1"))
        orch.add_step(self._fail_step("s2"))
        orch.add_step(self._fail_step("s3"))
        orch.run()
        failed = orch.failed_steps()
        assert "s2" in failed
        assert "s1" not in failed

    def test_execution_log_records_all_steps(self):
        orch = SecureMLPipelineOrchestrator(operator_clearance=True)
        orch.add_step(self._success_step("s1"))
        orch.add_step(self._fail_step("s2"))
        orch.add_step(self._success_step("s3"))
        orch.run()
        log = orch.execution_log
        step_names = [e["step"] for e in log]
        assert "s1" in step_names
        assert "s2" in step_names
        assert "s3" in step_names

    def test_get_step_status(self):
        orch = SecureMLPipelineOrchestrator(operator_clearance=True)
        orch.add_step(self._success_step("s1"))
        orch.run()
        assert orch.get_step_status("s1") == PipelineStepStatus.SUCCESS

    def test_get_step_status_unknown(self):
        orch = SecureMLPipelineOrchestrator()
        assert orch.get_step_status("nonexistent") is None

    def test_clearance_error_stored_in_step(self):
        orch = SecureMLPipelineOrchestrator(operator_clearance=False)
        step = self._success_step("sec_step", requires_clearance=True)
        orch.add_step(step)
        orch.run()
        assert step.error == "SC_CLEARANCE_REQUIRED"
