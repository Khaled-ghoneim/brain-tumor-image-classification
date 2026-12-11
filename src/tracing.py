"""Privacy-conscious MLflow tracing for classifier and segmentation inference."""

from __future__ import annotations

import atexit
import logging
import socket

import mlflow
import numpy as np
from mlflow.entities import SpanType
from PIL import Image

from src.modeling.inference import predict_single
from src.modeling.modality import predict_modality
from src.modeling.segmentation.flair import MODEL_ID, segment_flair_slice


LOGGER = logging.getLogger(__name__)
TRACKING_URI = "http://127.0.0.1:5001"
EXPERIMENT_ID = "1"


def configure_tracing() -> None:
    """Bind this app to the explicitly requested existing tracking destination."""
    mlflow.set_tracking_uri(TRACKING_URI)
    try:
        # MLflow's HTTP client retries connection failures with backoff. Probe
        # first so a stopped local tracking server does not hold up Flask.
        with socket.create_connection(("127.0.0.1", 5001), timeout=0.5):
            pass
        experiment = mlflow.set_experiment(experiment_id=EXPERIMENT_ID)
        if str(experiment.experiment_id) != EXPERIMENT_ID:
            raise RuntimeError(
                f"MLflow resolved experiment {experiment.experiment_id}, expected {EXPERIMENT_ID}"
            )
    except Exception:
        # The web demo should still start if the optional tracking server is
        # stopped. Individual traced operations already fall back to plain
        # inference when opening a span fails.
        LOGGER.warning(
            "MLflow tracking is unavailable at %s (experiment %s); inference can run without traces",
            TRACKING_URI,
            EXPERIMENT_ID,
            exc_info=True,
        )
        return
    LOGGER.info(
        "MLflow tracing configured for %s, experiment %s",
        TRACKING_URI,
        EXPERIMENT_ID,
    )


def traced_prediction(preprocessed_image: np.ndarray, pipeline: str = "cnn"):
    """Run classifier inference and trace safe operational metadata only.

    Scan pixels, filenames, account identifiers, predicted labels, and confidence
    values are deliberately excluded from trace inputs and outputs.
    """
    result = None
    prediction_started = False
    try:
        with mlflow.start_span(
            name="brain_tumor_classifier.inference",
            span_type=SpanType.CHAIN,
        ) as span:
            span.set_inputs(
                {
                    "pipeline": pipeline,
                    "image_shape": list(preprocessed_image.shape),
                    "image_dtype": str(preprocessed_image.dtype),
                }
            )
            prediction_started = True
            result = predict_single(preprocessed_image, pipeline=pipeline)
            span.set_outputs(
                {
                    "status": "completed",
                    "clinical_result_redacted": True,
                }
            )
    except Exception:
        if prediction_started and result is None:
            raise
        if result is not None:
            LOGGER.warning("MLflow trace finalization failed; keeping inference result", exc_info=True)
            return result
        LOGGER.warning("MLflow tracing unavailable; running inference without a trace", exc_info=True)
        return predict_single(preprocessed_image, pipeline=pipeline)
    return result


def traced_modality_prediction(image_path: str):
    """Predict CT/MRI while keeping filenames and predicted labels out of traces."""
    result = None
    operation_started = False
    try:
        with mlflow.start_span(
            name="brain_scan_modality.inference",
            span_type=SpanType.CHAIN,
        ) as span:
            span.set_inputs({"task": "ct_vs_mri", "source_path_excluded": True})
            operation_started = True
            result = predict_modality(image_path)
            span.set_outputs(
                {
                    "status": "completed",
                    "prediction_excluded": True,
                    "confidence_excluded": True,
                }
            )
    except Exception:
        if operation_started and result is None:
            raise
        if result is not None:
            LOGGER.warning("MLflow trace finalization failed; keeping modality result", exc_info=True)
            return result
        LOGGER.warning("MLflow tracing unavailable; running modality inference without a trace", exc_info=True)
        return predict_modality(image_path)
    return result


def traced_flair_segmentation(image: Image.Image) -> np.ndarray:
    """Trace FLAIR mask inference without recording the scan or predicted mask."""
    result = None
    operation_started = False
    try:
        with mlflow.start_span(
            name="brain_tumor_segmentation.flair_slice",
            span_type=SpanType.CHAIN,
        ) as span:
            span.set_inputs(
                {
                    "model_id": MODEL_ID,
                    "input_width": int(image.width),
                    "input_height": int(image.height),
                    "input_mode": image.mode,
                    "image_pixels_excluded": True,
                }
            )
            operation_started = True
            result = segment_flair_slice(image)
            span.set_outputs(
                {
                    "status": "completed",
                    "predicted_mask_excluded": True,
                    "mask_width": int(result.shape[1]),
                    "mask_height": int(result.shape[0]),
                }
            )
    except Exception:
        if operation_started and result is None:
            raise
        if result is not None:
            LOGGER.warning("MLflow trace finalization failed; keeping segmentation result", exc_info=True)
            return result
        LOGGER.warning("MLflow tracing unavailable; running segmentation without a trace", exc_info=True)
        return segment_flair_slice(image)
    return result


def flush_traces() -> None:
    """Flush queued trace exports during graceful process shutdown."""
    try:
        mlflow.flush_trace_async_logging()
    except Exception:
        LOGGER.warning("Could not flush MLflow trace exports during shutdown", exc_info=True)


atexit.register(flush_traces)
