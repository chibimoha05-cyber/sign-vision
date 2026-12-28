"""Iraqi Sign Language sign catalog definitions for capture and live recognition."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Tuple

IDLE_LABEL = "_IDLE_"

SignKind = Literal["static", "dynamic", "idle"]


@dataclass(frozen=True, slots=True)
class SignSpec:
    """Metadata specification for a single sign class."""

    label: str
    name_ar: str
    name_en: str
    kind: SignKind
    min_hands: int
    uses_face: bool
    recommended_clips: int = 25
    hint_en: str = ""
    hint_ar: str = ""


IRAQI_SIGN_CATALOG: Tuple[SignSpec, ...] = (
    SignSpec(
        label="STOP",
        name_ar="توقف",
        name_en="Stop",
        kind="static",
        min_hands=1,
        uses_face=False,
        recommended_clips=25,
        hint_en="Open palm facing forward (hold firmly or slight halt motion)",
        hint_ar="كف مفتوح للأمام بوضعية التوقف",
    ),
    SignSpec(
        label="WATER",
        name_ar="الماء",
        name_en="Water",
        kind="dynamic",
        min_hands=1,
        uses_face=True,
        recommended_clips=25,
        hint_en="Thumb/index shape touching cheek or chin with slight tap",
        hint_ar="الإبهام والسبابة قرب الخد أو الذقن بحركة خفيفة",
    ),
    SignSpec(
        label="HELLO",
        name_ar="مرحباً",
        name_en="Hello",
        kind="dynamic",
        min_hands=1,
        uses_face=False,
        recommended_clips=25,
        hint_en="Open palm waving side-to-side near shoulder/head",
        hint_ar="كف مفتوح يلوّح يميناً ويساراً قرب الكتف",
    ),
    SignSpec(
        label="STANDING",
        name_ar="الوقوف",
        name_en="Standing",
        kind="dynamic",
        min_hands=2,
        uses_face=False,
        recommended_clips=25,
        hint_en="Both flat palms moving upward in front of torso",
        hint_ar="اليدان ممدودتان تتحركان للأعلى أمام الصدر",
    ),
    SignSpec(
        label="SITTING",
        name_ar="الجلوس",
        name_en="Sitting",
        kind="dynamic",
        min_hands=2,
        uses_face=False,
        recommended_clips=25,
        hint_en="Both flat palms moving downward in front of torso",
        hint_ar="اليدان ممدودتان تتحركان للأسفل أمام الصدر",
    ),
    SignSpec(
        label="HEAT",
        name_ar="الحر",
        name_en="Heat",
        kind="dynamic",
        min_hands=2,
        uses_face=True,
        recommended_clips=25,
        hint_en="One hand wipes forehead while other fans near chest",
        hint_ar="يد تمسح الجبهة والأخرى تهوّي أمام الصدر",
    ),
    SignSpec(
        label="COLD",
        name_ar="البرد",
        name_en="Cold",
        kind="dynamic",
        min_hands=2,
        uses_face=False,
        recommended_clips=25,
        hint_en="Arms crossed hugging chest/shoulders with shiver motion",
        hint_ar="الذراعان متقاطعتان على الصدر مع حركة ارتجاف",
    ),
    SignSpec(
        label="SLEEP",
        name_ar="النوم",
        name_en="Sleep",
        kind="static",
        min_hands=2,
        uses_face=True,
        recommended_clips=25,
        hint_en="Palms pressed together against tilted cheek",
        hint_ar="الكفان مضمومتان على الخد مع إمالة الرأس",
    ),
    SignSpec(
        label="BATHROOM",
        name_ar="الحمام",
        name_en="Bathroom",
        kind="dynamic",
        min_hands=1,
        uses_face=False,
        recommended_clips=25,
        hint_en="Closed hand / wrist shake in front of upper chest",
        hint_ar="حركة اليد/القبضة بهزّة أمام أعلى الصدر",
    ),
    SignSpec(
        label="THANK_YOU",
        name_ar="شكراً",
        name_en="Thank You",
        kind="dynamic",
        min_hands=2,
        uses_face=True,
        recommended_clips=25,
        hint_en="Open palms moving forward and outward from chin/chest",
        hint_ar="الكفان المفتوحتان تتحركان للأمام من أسفل الذقن",
    ),
    SignSpec(
        label="FOOD",
        name_ar="الأكل",
        name_en="Food",
        kind="dynamic",
        min_hands=1,
        uses_face=True,
        recommended_clips=25,
        hint_en="Pinched fingertips tapping toward the mouth",
        hint_ar="أطراف الأصابع مضمومة تتجه نحو الفم",
    ),
    SignSpec(
        label="HELP",
        name_ar="المساعدة",
        name_en="Help",
        kind="dynamic",
        min_hands=2,
        uses_face=False,
        recommended_clips=25,
        hint_en="Closed fist resting on open opposite palm moving upward",
        hint_ar="قبضة على كف مفتوح وتتحركان معاً للأعلى",
    ),
    SignSpec(
        label=IDLE_LABEL,
        name_ar="سكون / حركات عادية",
        name_en="Idle / Non-Sign",
        kind="idle",
        min_hands=0,
        uses_face=False,
        recommended_clips=35,
        hint_en="Natural resting, hand transitions, or random non-sign motion",
        hint_ar="وضع السكون أو حركات عادية غير إشارية لتقليل الإنذارات الكاذبة",
    ),
)

_CATALOG_BY_LABEL: Dict[str, SignSpec] = {spec.label: spec for spec in IRAQI_SIGN_CATALOG}


def get_sign_spec(label: str) -> Optional[SignSpec]:
    """Returns the canonical `SignSpec` for `label` (case-insensitive for ASCII IDs)."""
    if label in _CATALOG_BY_LABEL:
        return _CATALOG_BY_LABEL[label]
    upper = label.strip().upper()
    return _CATALOG_BY_LABEL.get(upper)


def list_sign_labels(include_idle: bool = True) -> List[str]:
    """Returns ordered canonical sign labels from the Iraqi Sign Language catalog."""
    return [spec.label for spec in IRAQI_SIGN_CATALOG if include_idle or spec.kind != "idle"]
