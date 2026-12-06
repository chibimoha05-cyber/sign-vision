"""Unit and integration tests for the hybrid sign language translation layer."""

from __future__ import annotations

from pathlib import Path
import time
import numpy as np
import pytest

from sign_vision.schema import SCHEMA_VERSION, TOTAL_FEATURE_DIM
from sign_vision.translation import (
    REST_LABEL,
    DecoderEvent,
    SentenceBuilder,
    SequenceBuffer,
    SequenceDatasetStore,
    SequenceSignClassifier,
    SignPrediction,
    SpeechHook,
    StaticDatasetStore,
    StaticSignClassifier,
    TemporalSignDecoder,
    load_sequence_dataset,
    load_static_dataset,
    save_sequence_clip,
)


def _make_synthetic_clusters(
    labels: list[str],
    samples_per_class: int = 30,
    seed: int = 123,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    X_list = []
    y_list = []
    prototypes: dict[str, np.ndarray] = {}

    for idx, label in enumerate(labels):
        proto = np.zeros(TOTAL_FEATURE_DIM, dtype=np.float32)
        proto[1] = 1.0
        if label == REST_LABEL:
            proto[78:154] = 0.02
        else:
            offset = (idx + 1) * 0.65
            proto[78:154] = rng.uniform(-0.35, 0.35, size=76).astype(np.float32) + offset
            proto[78:81] = 0.0
        prototypes[label] = proto

        for _ in range(samples_per_class):
            sample = proto.copy()
            sample[78:154] += rng.normal(0.0, 0.03, size=76).astype(np.float32)
            sample[78:81] = 0.0
            X_list.append(sample)
            y_list.append(label)

    return np.stack(X_list, axis=0).astype(np.float32), np.asarray(y_list, dtype=str), prototypes


def test_static_dataset_csv_roundtrip(tmp_path: Path) -> None:
    """Verifies static CSV + manifest save/load round-trip with shape (N, 154) and Arabic labels."""
    csv_file = tmp_path / "signs.csv"
    labels = ["HELLO", "مرحباً", REST_LABEL]
    X_orig, y_orig, _ = _make_synthetic_clusters(labels, samples_per_class=10)

    store = StaticDatasetStore(csv_file)
    store.save_samples(X_orig, y_orig, backend="tasks")

    assert csv_file.exists()
    assert store.manifest_path.exists()

    X_loaded, y_loaded, meta = load_static_dataset(csv_file)
    assert X_loaded.shape == (30, TOTAL_FEATURE_DIM)
    assert X_loaded.dtype == np.float32
    assert y_loaded.shape == (30,)
    assert meta["schema_version"] == SCHEMA_VERSION
    assert meta["feature_dim"] == 182
    assert meta["primary_backend"] == "tasks"
    assert meta["label_counts"] == {"HELLO": 10, REST_LABEL: 10, "مرحباً": 10}
    np.testing.assert_allclose(X_loaded, X_orig, atol=1e-5)
    assert y_loaded.tolist() == y_orig.tolist()


def test_static_dataset_skips_no_hand_unless_rest_or_allowed(tmp_path: Path) -> None:
    """Verifies active-hand gating for normal signs while allowing _REST_ samples without hands."""
    csv_file = tmp_path / "gate.csv"
    zero_vec = np.zeros(TOTAL_FEATURE_DIM, dtype=np.float32)

    store = StaticDatasetStore(csv_file)
    with store:
        assert store.append_sample("HELLO", zero_vec, timestamp_ms=10.0, allow_no_hand=False) is False
        assert store.append_sample(REST_LABEL, zero_vec, timestamp_ms=20.0, allow_no_hand=False) is True
        assert store.append_sample("HELLO", zero_vec, timestamp_ms=30.0, allow_no_hand=True) is True

    X_loaded, y_loaded, _ = load_static_dataset(csv_file)
    assert X_loaded.shape == (2, 182)
    assert y_loaded.tolist() == [REST_LABEL, "HELLO"]


def test_dynamic_sequence_npz_roundtrip(tmp_path: Path) -> None:
    """Verifies dynamic sequence .npz save/load round-trip returning shape (N, 30, 182)."""
    seq_dir = tmp_path / "sequences"
    rng = np.random.default_rng(99)
    ts = np.arange(30, dtype=np.float64) * 33.3

    clip_a = rng.normal(0.0, 0.2, size=(30, TOTAL_FEATURE_DIM)).astype(np.float32)
    clip_b = rng.normal(0.5, 0.2, size=(30, TOTAL_FEATURE_DIM)).astype(np.float32)

    p1 = save_sequence_clip(seq_dir, "مرحباً", clip_a, ts, backend="tasks", recorded_fps=30.0, clip_id="c01")
    store = SequenceDatasetStore(seq_dir)
    p2 = store.save_clip("THANK_YOU", clip_b, ts, backend="tasks", recorded_fps=30.0, clip_id="c02")

    assert p1.exists() and p2.exists()

    X_seq, y_seq, meta = load_sequence_dataset(seq_dir, expected_seq_len=30)
    assert X_seq.shape == (2, 30, 182)
    assert X_seq.dtype == np.float32
    assert meta["schema_version"] == SCHEMA_VERSION
    assert meta["seq_len"] == 30
    assert meta["feature_dim"] == 182
    assert meta["primary_backend"] == "tasks"
    assert set(y_seq.tolist()) == {"مرحباً", "THANK_YOU"}


def test_static_classifier_train_persist_zero_hand_and_backend_guard(tmp_path: Path) -> None:
    """Verifies StaticSignClassifier training accuracy, persistence, zero-hand fast-path, and backend shift guard."""
    labels = ["HELLO", "YES", "مرحباً", REST_LABEL]
    X, y, prototypes = _make_synthetic_clusters(labels, samples_per_class=35, seed=7)

    clf = StaticSignClassifier()
    report = clf.fit(X, y, model_type="auto", trained_backend="tasks", test_size=0.25, random_state=42)

    assert report["val_accuracy"] >= 0.95
    assert report["val_macro_f1"] >= 0.95
    assert report["selected_model_type"] in ("mlp", "rf")

    bundle_dir = clf.save(tmp_path / "sign_classifier")
    assert (bundle_dir / "model.joblib").exists()
    assert (bundle_dir / "metadata.json").exists()

    reloaded = StaticSignClassifier.load(bundle_dir)
    assert reloaded.feature_dim == 182
    assert reloaded.schema_version == SCHEMA_VERSION
    assert reloaded.trained_backend == "tasks"
    assert set(reloaded.labels) == set(labels)

    for lbl in labels:
        pred = reloaded.predict_frame(prototypes[lbl])
        assert pred.label == lbl
        assert pred.confidence >= 0.70
        assert pred.is_rest is (lbl == REST_LABEL)

    zero_hand = np.zeros(TOTAL_FEATURE_DIM, dtype=np.float32)
    rest_pred = reloaded.predict_frame(zero_hand)
    assert rest_pred.label == REST_LABEL
    assert rest_pred.confidence == 1.0
    assert rest_pred.is_rest is True
    assert rest_pred.inference_latency_ms == 0.0

    reloaded.validate_runtime_compatibility("tasks", allow_backend_mismatch=False)

    with pytest.warns(UserWarning, match="Z=0"):
        with pytest.raises(ValueError, match="allow_backend_mismatch"):
            reloaded.validate_runtime_compatibility("rtmpose", allow_backend_mismatch=False)

    with pytest.warns(UserWarning, match="Z=0"):
        reloaded.validate_runtime_compatibility("rtmpose", allow_backend_mismatch=True)

    with pytest.raises(ValueError, match="Feature dimension mismatch"):
        reloaded.validate_runtime_compatibility("tasks", feature_dim=144)

    with pytest.raises(ValueError, match="Schema version mismatch"):
        reloaded.validate_runtime_compatibility("tasks", schema_version="v2_144")


def test_sequence_buffer_and_classifier_adapter() -> None:
    """Verifies rolling SequenceBuffer `(T, 154)` readiness and SequenceSignClassifier hook."""
    buf = SequenceBuffer(seq_len=5, feature_dim=TOTAL_FEATURE_DIM)
    assert not buf.is_ready

    for i in range(4):
        buf.push(np.full(TOTAL_FEATURE_DIM, float(i), dtype=np.float32))
    assert not buf.is_ready
    assert buf.as_array(pad=True).shape == (5, 182)

    buf.push(np.full(TOTAL_FEATURE_DIM, 4.0, dtype=np.float32))
    assert buf.is_ready
    arr = buf.as_array()
    assert arr.shape == (5, 182)
    assert arr[0, 0] == 0.0
    assert arr[-1, 0] == 4.0

    class DummySeqClassifier(SequenceSignClassifier):
        def predict_sequence(self, sequence: np.ndarray) -> SignPrediction:
            return SignPrediction(
                label="WAVE",
                confidence=0.95,
                top_k=[("WAVE", 0.95)],
                is_rest=False,
                inference_latency_ms=0.5,
            )

    seq_clf = DummySeqClassifier(seq_len=3)
    active_vec = np.zeros(TOTAL_FEATURE_DIM, dtype=np.float32)
    active_vec[1] = 1.0

    assert seq_clf.predict_frame(active_vec).is_rest is True
    assert seq_clf.predict_frame(active_vec).is_rest is True
    pred3 = seq_clf.predict_frame(active_vec)
    assert pred3.label == "WAVE"
    assert pred3.is_rest is False


def test_temporal_decoder_rejects_flicker_commits_once_and_rearms() -> None:
    """Verifies anti-flicker rejection, single commit on 20-frame hold, and rest re-arming."""
    decoder = TemporalSignDecoder(
        window_size=7,
        min_confidence=0.72,
        min_hold_frames=6,
        release_frames=4,
    )

    def _pred(label: str, conf: float = 0.95) -> SignPrediction:
        is_rest = label == REST_LABEL
        return SignPrediction(
            label=label,
            confidence=conf,
            top_k=[(label, conf)] if not is_rest else [],
            is_rest=is_rest,
            inference_latency_ms=0.1,
        )

    flicker_stream = [
        _pred("HELLO", 0.92),
        _pred(REST_LABEL, 1.0),
        _pred("YES", 0.90),
        _pred(REST_LABEL, 1.0),
        _pred("HELLO", 0.95),
        _pred(REST_LABEL, 1.0),
    ]
    for idx, p in enumerate(flicker_stream):
        ev = decoder.update(p, timestamp_ms=idx * 33.0)
        assert ev.committed_token is None

    decoder.reset()

    commits: list[str] = []
    for idx in range(20):
        ev = decoder.update(_pred("HELLO", 0.95), timestamp_ms=(idx + 1) * 33.0)
        if ev.committed_token is not None:
            commits.append(ev.committed_token)

    assert commits == ["HELLO"], f"Expected exactly 1 commit over 20-frame hold, got {commits}"

    for idx in range(4):
        ev = decoder.update(_pred(REST_LABEL, 1.0), timestamp_ms=(25 + idx) * 33.0)
        assert ev.committed_token is None
    assert ev.state == "IDLE"

    second_commits: list[str] = []
    for idx in range(10):
        ev = decoder.update(_pred("HELLO", 0.95), timestamp_ms=(35 + idx) * 33.0)
        if ev.committed_token is not None:
            second_commits.append(ev.committed_token)

    assert second_commits == ["HELLO"], f"Expected re-armed commit after rest release, got {second_commits}"


def test_sentence_builder_arabic_utf8_and_speech_hook() -> None:
    """Verifies Arabic UTF-8 token assembly, backspace/clear controls, and non-blocking SpeechHook."""
    builder = SentenceBuilder(mode="word")
    builder.append("مرحباً")
    builder.append("شكراً")
    assert builder.get_text() == "مرحباً شكراً"

    removed = builder.backspace()
    assert removed == "شكراً"
    assert builder.get_text() == "مرحباً"

    builder.append("CLEAR")
    assert builder.get_text() == ""

    letter_builder = SentenceBuilder(mode="letter")
    for ch in ("H", "I", "SPACE", "A"):
        letter_builder.append(ch)
    assert letter_builder.get_text() == "HI A"

    spoken: list[str] = []
    with SpeechHook(speaker_fn=spoken.append, enabled=True) as hook:
        assert hook.is_available is True
        assert hook.speak("مرحباً") is True
        deadline = time.perf_counter() + 2.0
        while not spoken and time.perf_counter() < deadline:
            time.sleep(0.02)

    assert spoken == ["مرحباً"]


def test_translator_caption_bar_roi_arabic_and_font_cache() -> None:
    """Verifies Arabic ROI caption rendering caches fonts and never modifies pixels above the bar."""
    import importlib.util

    app_path = Path(__file__).resolve().parent.parent / "examples" / "translator_app.py"
    spec = importlib.util.spec_from_file_location("translator_app_mod", app_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    mod._FONT_CACHE.clear()
    rng = np.random.default_rng(42)
    base_frame = rng.integers(20, 220, size=(480, 640, 3), dtype=np.uint8)
    upper_snapshot = base_frame[: 480 - 112, :].copy()

    event = DecoderEvent(
        committed_token=None,
        candidate_label="مرحباً",
        candidate_confidence=0.94,
        candidate_progress=0.65,
        state="HOLDING",
    )

    out1 = mod.render_translator_caption_bar(base_frame.copy(), event, "مرحباً شكراً", 30.0, 15.0)
    assert out1.shape == (480, 640, 3)
    np.testing.assert_array_equal(out1[: 480 - 112, :], upper_snapshot)
    assert not np.array_equal(out1[480 - 112 :, :], base_frame[480 - 112 :, :])

    cache_size_after_first = len(mod._FONT_CACHE)
    assert cache_size_after_first >= 2
    cached_font_20 = mod._get_unicode_font(20)
    cached_font_26 = mod._get_unicode_font(26)

    out2 = mod.render_translator_caption_bar(base_frame.copy(), event, "مرحباً شكراً", 30.0, 15.0)
    assert len(mod._FONT_CACHE) == cache_size_after_first
    assert mod._get_unicode_font(20) is cached_font_20
    assert mod._get_unicode_font(26) is cached_font_26
    np.testing.assert_array_equal(out2[: 480 - 112, :], upper_snapshot)
