"""Response-side emotion cues and approved tone frames.

Emotion may shape delivery and pacing, never service facts or consequential
actions. Missing, conflicting or low-confidence cues fall back to neutral.
"""
import json
import os
from pathlib import Path
import re

from ..recognition import LABELS, runtime_dir, uses_av

NEGATIVE_LABELS = ("anger", "disgust", "fear", "sadness")
NEGATIVE_CATEGORIES = {"frustration", "anxiety", "sadness"}
SPEECH_SUPPORTED = ("anger", "joy", "neutral", "sadness")
DEFAULT_SPEECH_TEMPERATURE = 1.0
DEFAULT_SPEECH_THRESHOLD = 0.5
DEFAULT_SPEECH_CONFLICT_THRESHOLD = 0.6
DEFAULT_SPEECH_CALIBRATION = (
    Path(__file__).resolve().parents[2] / "models/research/speech_calibration.json")

LABEL_CATEGORY = {
    "anger": "frustration",
    "disgust": "frustration",
    "fear": "anxiety",
    "joy": "positive",
    "neutral": "neutral",
    "sadness": "sadness",
    "surprise": "neutral",
}

TONE_PHRASES = {
    "frustration": (
        "I’m sorry this has been frustrating.",
        "I understand this has taken a lot of effort.",
    ),
    "confusion": (
        "Let’s take this one step at a time.",
        "No problem — let’s make this simpler.",
    ),
    "anxiety": (
        "I’ll keep this clear and take it step by step.",
        "I’ll explain what to check next without guessing.",
    ),
    "sadness": (
        "I’m sorry this has caused trouble.",
        "I’m sorry to hear this has been difficult.",
    ),
}
APPROVED_PREFIXES = frozenset(phrase for phrases in TONE_PHRASES.values() for phrase in phrases)

EXPLICIT = {
    "frustration": re.compile(
        r"\b(?:frustrat\w*|annoy\w*|angry|furious|fed up|sick of|upset|ridiculous|"
        r"unacceptable|terrible|worst|hate|waste of time)\b", re.I),
    "anxiety": re.compile(
        r"\b(?:worried|worry|anxious|nervous|scared|afraid|panic\w*|urgent|emergency)\b", re.I),
    "sadness": re.compile(
        r"\b(?:sad|disappointed|heartbroken|let down|miserable)\b", re.I),
    "confusion": re.compile(
        r"\b(?:confus\w*|don't understand|do not understand|not sure|unclear|"
        r"what do you mean|say that again|no idea|which one)\b", re.I),
    "positive": re.compile(
        r"\b(?:thank(?:s| you)|appreciate|great|helpful|relieved|happy|glad|"
        r"perfect|that worked|works now|fixed it)\b", re.I),
}
PRIORITY = ("frustration", "anxiety", "sadness", "confusion", "positive")
NO_STYLE_ACTIONS = {"ticket", "resolve", "relay", "check_in", "acknowledge", "decline"}


def explicit_category(text):
    for name in PRIORITY:
        if EXPLICIT[name].search(text or ""):
            return name
    return None


def calibrate_text_only(distribution, neutral_weight=0.4):
    """Keep a lone text classifier conservative on terse support phrasing."""
    if not distribution or len(distribution) != len(LABELS):
        return distribution
    index = LABELS.index("neutral")
    return [
        (1.0 - neutral_weight) * float(value) + (neutral_weight if i == index else 0.0)
        for i, value in enumerate(distribution)
    ]


def _speech_calibration_path(path=None):
    if path is not None:
        return Path(path)
    override = os.getenv("EMPATH_SPEECH_CALIBRATION", "").strip()
    if override:
        if override.lower() in ("off", "0", "false", "no"):
            return None
        return Path(override)
    directory = runtime_dir()
    return directory/"speech_calibration.json" if uses_av(directory) else DEFAULT_SPEECH_CALIBRATION


def load_speech_calibration(path=None):
    """Load fitted speech temperature and gating thresholds with safe defaults."""
    fallback = {
        "temperature": DEFAULT_SPEECH_TEMPERATURE,
        "supported_labels": list(SPEECH_SUPPORTED),
        "threshold": DEFAULT_SPEECH_THRESHOLD,
        "conflict_threshold": DEFAULT_SPEECH_CONFLICT_THRESHOLD,
        "enabled": True,
    }
    target = _speech_calibration_path(path)
    if target is None:
        return {**fallback, "enabled": False}
    try:
        data = json.loads(target.read_text())
        temperature = float(data["temperature"])
        threshold = float(data.get("threshold", DEFAULT_SPEECH_THRESHOLD))
        conflict = float(data.get("conflict_threshold", DEFAULT_SPEECH_CONFLICT_THRESHOLD))
        supported = tuple(data.get("supported_labels", SPEECH_SUPPORTED))
        if not 0.05 <= temperature <= 100:
            raise ValueError("Invalid speech temperature")
        if not 0.25 < threshold <= 1.0 or not 0.5 <= conflict <= 1.0:
            raise ValueError("Invalid speech threshold")
        if sorted(supported) != sorted(SPEECH_SUPPORTED):
            raise ValueError("Unsupported speech label")
        return {
            "temperature": temperature,
            "supported_labels": list(supported),
            "threshold": threshold,
            "conflict_threshold": conflict,
            "enabled": True,
        }
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
        return fallback


def calibrate_speech(distribution, *, temperature=None, supported=None):
    """Temperature-scale speech probabilities over the supported IEMOCAP classes."""
    if not distribution or len(distribution) != len(LABELS):
        return distribution
    if temperature is None or supported is None:
        calibration = load_speech_calibration()
        if temperature is None:
            temperature = calibration["temperature"]
        if supported is None:
            supported = calibration["supported_labels"]
    indices = [LABELS.index(name) for name in supported if name in LABELS]
    mass = sum(max(0.0, float(distribution[i])) for i in indices)
    result = [0.0] * len(LABELS)
    if mass <= 0.0:
        return result
    scaled = []
    for i in indices:
        probability = max(0.0, float(distribution[i])) / mass
        scaled.append((i, max(probability, 1e-12) ** (1.0 / float(temperature))))
    total = sum(value for _, value in scaled)
    for i, value in scaled:
        result[i] = value / total
    return result


def _read_speech(distribution, calibration):
    """Read supported speech classes; the caller applies speech-specific thresholds."""
    if not distribution or len(distribution) != len(LABELS):
        return None, 0.0, "neutral", 0.0, 0.0
    indices = [LABELS.index(name) for name in calibration["supported_labels"]
               if name in LABELS]
    if not indices:
        return None, 0.0, "neutral", 0.0, 0.0
    top = max(indices, key=lambda i: float(distribution[i]))
    label = LABELS[top]
    probability = float(distribution[top])
    negative_score = sum(
        float(distribution[LABELS.index(name)]) for name in NEGATIVE_LABELS)
    if label == "anger":
        category = "frustration"
    elif label == "sadness":
        category = "sadness"
    elif label == "joy":
        category = "positive"
    else:
        category = "neutral"
    return label, probability, category, min(1.0, probability), negative_score


def _read_cue(distribution, intent=None, explicit=None):
    """Return peak label, probability, mapped category, confidence and negative mass."""
    if not distribution or len(distribution) != len(LABELS):
        return None, 0.0, "neutral", 0.0, 0.0
    label, probability, margin = _peak(distribution)
    if not label:
        return None, 0.0, "neutral", 0.0, 0.0
    negative_score = sum(
        float(distribution[LABELS.index(name)]) for name in NEGATIVE_LABELS)
    if probability >= 0.50 and margin >= 0.12:
        category = LABEL_CATEGORY.get(label, "neutral")
        if label == "surprise" and (intent == "explain" or explicit == "confusion"):
            category = "confusion"
        confidence = min(1.0, probability)
    else:
        category = "neutral"
        confidence = min(0.4, probability * 0.5)
    return label, probability, category, confidence, negative_score


def _peak(distribution):
    if not distribution or len(distribution) != len(LABELS):
        return None, 0.0, 0.0
    values = sorted(((float(p), label) for p, label in zip(distribution, LABELS)), reverse=True)
    top, label = values[0]
    second = values[1][0] if len(values) > 1 else 0.0
    return label, top, top - second


def derive_emotion_state(text, *, row=None, distribution=None, intent=None,
                         history=None, failures=0, repeat=False):
    """Combine available cues conservatively for answer styling only.

    Text is the primary model cue. Speech can
    reinforce a negative primary cue, or conflict with it when confidently
    positive; speech alone never creates a tone or an earlier human offer.
    """
    history = history or []
    explicit = explicit_category(text)
    modalities = []
    if explicit:
        modalities.append("explicit")
    primary_name, primary = None, None
    speech_distribution = None
    fused_distribution = None
    if distribution is not None:
        primary_name, primary = "text", distribution
    elif row:
        features = row.get("features") or {}
        for name in ("text", "speech", "face"):
            if features.get(name):
                modalities.append(name)
        if row.get("gnn"):
            modalities.append("gnn")
        if row.get("fusion"):
            modalities.append("fusion")
        if features.get("text"):
            primary_name, primary = "text", features["text"]
        fused_distribution = row.get("gnn") or row.get("fusion") or row.get("mean")
        if features.get("speech"):
            calibration = load_speech_calibration()
            speech_distribution = (
                features["speech"] if not calibration["enabled"] else
                calibrate_speech(
                    features["speech"], temperature=calibration["temperature"],
                    supported=calibration["supported_labels"]))

    if primary is not None:
        label, _, category, confidence, negative_score = _read_cue(
            primary, intent=intent, explicit=explicit)
    else:
        label, category, confidence, negative_score = None, "neutral", 0.0, 0.0
    model_peak = label
    model_category = category
    model_confidence = confidence
    primary_negative = category in NEGATIVE_CATEGORIES

    # A fused score may reinforce a negative primary cue but cannot create one.
    if fused_distribution is not None and primary_negative:
        _, _, fused_category, _, fused_negative = _read_cue(
            fused_distribution, intent=intent, explicit=explicit)
        if fused_category in NEGATIVE_CATEGORIES:
            model_confidence = min(1.0, model_confidence + 0.03)
            negative_score = max(negative_score, fused_negative)

    speech_agrees_negative = False
    speech_effect = "absent" if speech_distribution is None else "ignored"
    if speech_distribution is not None and primary_negative and not explicit:
        _, _, speech_category, speech_confidence, speech_negative = _read_speech(
            speech_distribution, calibration)
        if (speech_category == "positive"
                and speech_confidence >= calibration["conflict_threshold"]):
            # A confident opposite speech signal is a true conflict.
            model_category = "neutral"
            speech_effect = "conflict"
            model_confidence = min(model_confidence, 0.40)
        elif (speech_category in NEGATIVE_CATEGORIES
              and speech_confidence >= calibration["threshold"]):
            speech_agrees_negative = True
            speech_effect = "reinforced"
            model_confidence = min(1.0, model_confidence + 0.05)
            negative_score = max(negative_score, speech_negative)
        # Neutral or low-confidence speech never vetoes a negative primary cue.
    # When the primary cue is not negative, speech is ignored: it never adds tone.

    label = "neutral"
    final_confidence = model_confidence
    if explicit:
        label = explicit
        final_confidence = 0.90 if model_category == explicit else 0.80
    elif model_category in NEGATIVE_CATEGORIES or model_category == "positive":
        if model_confidence >= 0.45:
            label = model_category
            final_confidence = model_confidence
    elif intent == "explain":
        label = "confusion"
        final_confidence = max(final_confidence, 0.65)
        modalities.append("wording")

    if label in NEGATIVE_CATEGORIES:
        negative_score = max(negative_score, 0.85 if explicit else negative_score)
    is_negative = label in NEGATIVE_CATEGORIES and final_confidence >= 0.50

    previous = history[-1] if history else {}
    previous_count = int(previous.get("consecutive_negative", 0) or 0)
    consecutive = previous_count + 1 if is_negative else 0
    # Earlier human offers require explicit negative wording or a negative text
    # cue that calibrated speech also reinforces; speech alone never suffices.
    sufficient = bool(
        explicit in NEGATIVE_CATEGORIES
        or (primary_name == "text" and primary_negative and speech_agrees_negative))
    sustained = bool(is_negative and consecutive >= 2 and final_confidence >= 0.60
                     and sufficient)
    prior_score = float(previous.get("negative_score", 0.0) or 0.0)
    if not history:
        trend = "steady"
    elif negative_score > prior_score + 0.10:
        trend = "rising"
    elif negative_score < prior_score - 0.10:
        trend = "falling"
    else:
        trend = "steady"

    return {
        "label": label,
        "model_emotion": model_peak or "unavailable",
        "confidence": round(float(final_confidence), 3),
        "modalities": list(dict.fromkeys(modalities)),
        "speech_effect": speech_effect,
        "negative": bool(is_negative),
        "negative_score": round(float(negative_score), 3),
        "consecutive_negative": consecutive,
        "sustained_negative": sustained,
        "trend": trend,
        "explicit": bool(explicit),
    }


def plan_tone(state, case=None):
    """Select at most one approved framing line for the next reply."""
    case = case or {}
    label = state.get("label", "neutral")
    if label in TONE_PHRASES:
        phrases = TONE_PHRASES[label]
        fallback = False
    elif label == "neutral" and (case.get("failures", 0) >= 1 or case.get("repeat")):
        phrases = ("Let’s take this one step at a time.",)
        label = "confusion"
        fallback = True
    else:
        return {"category": label, "label": label, "prefix": "",
                "confidence": state.get("confidence", 0.0), "fallback": False}
    last = case.get("last_tone_prefix")
    choices = [phrase for phrase in phrases if phrase != last] or list(phrases)
    return {
        "category": label,
        "label": state.get("label", "neutral"),
        "prefix": choices[0],
        "confidence": state.get("confidence", 0.0),
        "fallback": fallback,
    }


def format_reply(action, body, tone):
    """Wrap a verified factual reply with an approved tone line."""
    tone = tone or {}
    prefix = tone.get("prefix", "")
    if not prefix or action in NO_STYLE_ACTIONS:
        return body, None
    if tone.get("fallback") and action != "answer":
        return body, None
    style = {
        "category": tone.get("category", "neutral"),
        "label": tone.get("label", "neutral"),
        "confidence": tone.get("confidence", 0.0),
        "prefix": prefix,
    }
    return prefix + "\n\n" + body, style


def verify_style(style, reply):
    if not style:
        return True
    prefix = style.get("prefix", "")
    return prefix in APPROVED_PREFIXES and (not prefix or reply.startswith(prefix))
