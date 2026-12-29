"""Hybrid sign language translation layer (dataset I/O, classifiers, spotting, temporal decoder)."""

from sign_vision.translation.catalog import (
    IDLE_LABEL,
    IRAQI_SIGN_CATALOG,
    SignKind,
    SignSpec,
    get_sign_spec,
    list_sign_labels,
)
from sign_vision.translation.classifier import (
    BaseSignClassifier,
    SequenceBuffer,
    SequenceSignClassifier,
    SignPrediction,
    StaticSignClassifier,
    load_sign_classifier,
)
from sign_vision.translation.sequence_trainer import (
    SequenceModelTrainer,
    augment_sequence_clip,
    extract_temporal_pyramid_features,
)
from sign_vision.translation.dataset import (
    REST_LABEL,
    SequenceDatasetStore,
    StaticDatasetStore,
    build_static_csv_header,
    load_sequence_dataset,
    load_static_dataset,
    save_sequence_clip,
)
from sign_vision.translation.decoder import (
    DecoderEvent,
    SentenceBuilder,
    SpeechHook,
    TemporalSignDecoder,
)
from sign_vision.translation.iraqi_live import (
    IraqiSignRecognizer,
    LiveSignState,
)
from sign_vision.translation.spotter import (
    CaptureMode,
    ClipQualityReport,
    HybridSignSpotter,
    SpottedClip,
    SpotterEvent,
    SpotterState,
    evaluate_clip_quality,
    interpolate_short_gaps,
    is_in_signing_zone,
    resample_sequence,
)

__all__ = [
    "IDLE_LABEL",
    "IRAQI_SIGN_CATALOG",
    "SignKind",
    "SignSpec",
    "get_sign_spec",
    "list_sign_labels",
    "REST_LABEL",
    "StaticDatasetStore",
    "SequenceDatasetStore",
    "build_static_csv_header",
    "load_static_dataset",
    "save_sequence_clip",
    "load_sequence_dataset",
    "SignPrediction",
    "BaseSignClassifier",
    "StaticSignClassifier",
    "SequenceBuffer",
    "SequenceSignClassifier",
    "load_sign_classifier",
    "SequenceModelTrainer",
    "augment_sequence_clip",
    "extract_temporal_pyramid_features",
    "DecoderEvent",
    "TemporalSignDecoder",
    "SentenceBuilder",
    "SpeechHook",
    "IraqiSignRecognizer",
    "LiveSignState",
    "CaptureMode",
    "SpotterState",
    "ClipQualityReport",
    "SpottedClip",
    "SpotterEvent",
    "HybridSignSpotter",
    "interpolate_short_gaps",
    "resample_sequence",
    "evaluate_clip_quality",
    "is_in_signing_zone",
]
