import json
import os
import sys

from dotenv import load_dotenv
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from groq_client import call_groq, safe_json_parse
from prompts import build_labelling_yes_prompt, build_labelling_no_prompt
from sheets_client import SheetsClient

load_dotenv()

MAX_BATCH = 10
MAX_Q7_CHARS = 500

YES_LABELS = {
    "positive_experience",
    "counselor_quality",
    "accessibility_issue",
    "emotional_concern",
    "improvement_suggestion",
    "general_feedback",
}

NO_LABELS = {
    "unaware",
    "inaccessible",
    "distrust",
    "negative_perception",
    "indifferent",
}

VALID_SENTIMENTS = {"positive", "neutral", "negative"}

# Hints used to pick a sensible fallback label when Groq is unavailable.
NO_HINTS = [
    (("don't know", "dont know", "didnt know", "didn't know", "no info",
      "not aware", "unaware", "no idea", "never heard", "not heard", "na",
      "n/a", "nothing", "not available", "no clue", "no information",
      "no awareness", "informed", "told"), "unaware"),
    (("useless", "waste", "stupid", "bad", "dictator", "regulat", "dismiss",
      "rubbish", "garbage", "pointless"), "negative_perception"),
    (("privacy", "confidential", "trust", "safe", "exposed", "judg"),
     "distrust"),
    (("access", "reach", "available", "couldn't", "could not", "hard to",
      "difficult", "app", "website", "link", "broken"), "inaccessible"),
    (("don't need", "no need", "not needed", "fine without", "doing well"),
     "indifferent"),
]


def truncate_text(text: str, limit: int = MAX_Q7_CHARS) -> str:
    t = (text or "").strip()
    if len(t) <= limit:
        return t
    cut = t[:limit]
    sp = cut.rfind(" ")
    if sp > 0:
        cut = cut[:sp]
    return cut + " [truncated]"


def determine_variant(row: dict):
    q7a = (row.get("9") or "").strip()
    q7b = (row.get("10") or "").strip()
    q7c = (row.get("11") or "").strip()
    q7d = (row.get("12") or "").strip()
    if q7a:
        return "Q7A", truncate_text(q7a)
    if q7b:
        return "Q7B", truncate_text(q7b)
    if q7c:
        return "Q7C", truncate_text(q7c)
    if q7d:
        return "Q7D", truncate_text(q7d)
    return "NONE", ""


def vader_sentiment_label(compound: float) -> str:
    if compound >= 0.2:
        return "positive"
    if compound <= -0.2:
        return "negative"
    return "neutral"


def vader_severity(compound: float) -> int:
    if compound <= -0.6:
        return 5
    if compound <= -0.3:
        return 4
    if compound <= -0.1:
        return 3
    if compound >= 0.3:
        return 1
    return 2


def pick_no_fallback_label(text: str) -> str:
    t = text.lower()
    for keywords, label in NO_HINTS:
        for kw in keywords:
            if kw in t:
                return label
    return "unaware"


def pick_yes_fallback_label(text: str, sentiment: str) -> str:
    t = text.lower()
    if any(k in t for k in ("counsel", "psycholog", "therapist", "session")):
        return "counselor_quality"
    if any(k in t for k in ("app", "book", "access", "reach", "website", "link",
                            "schedule", "difficult to find")):
        return "accessibility_issue"
    if any(k in t for k in ("suicide", "kill", "hopeless", "give up", "unsafe",
                            "afraid", "scared", "panic", "anxious", "depress")):
        return "emotional_concern"
    if any(k in t for k in ("improve", "better", "wish", "should", "would have",
                            "suggest", "more")):
        return "improvement_suggestion"
    if sentiment == "positive":
        return "positive_experience"
    return "general_feedback"


def normalise_label(label_obj: dict, population: str, vader_text: str,
                    vader_sentiment: str, vader_sev: int) -> dict:
    label = (label_obj.get("ai_label") or "").strip().lower()
    sentiment = (label_obj.get("ai_sentiment") or "").strip().lower()
    severity = label_obj.get("ai_severity")

    allowed = YES_LABELS if population == "Yes" else NO_LABELS

    if label not in allowed:
        if population == "Yes":
            label = pick_yes_fallback_label(vader_text, vader_sentiment)
        else:
            label = pick_no_fallback_label(vader_text)

    if sentiment not in VALID_SENTIMENTS:
        sentiment = vader_sentiment

    try:
        sev_int = int(severity)
    except Exception:
        sev_int = vader_sev
    sev_int = max(1, min(5, sev_int))

    if label == "emotional_concern":
        sev_int = max(sev_int, 5)
        sentiment = "negative"

    label_obj["ai_label"] = label
    label_obj["ai_sentiment"] = sentiment
    label_obj["ai_severity"] = sev_int
    summary = (label_obj.get("ai_summary") or "").strip()
    if not summary:
        label_obj["ai_summary"] = f"Auto-classified as {label}."
    return label_obj


def call_groq_batch(api_key: str, prompt: str, fallback_rows: list,
                    population: str, analyzer: SentimentIntensityAnalyzer) -> list:
    try:
        raw = call_groq(api_key, prompt, max_tokens=900)
    except Exception as e:
        print(f"[ERROR] Groq batch failed: {e}. Using VADER+heuristic fallback.")
        return [_heuristic_label(fr, population, analyzer) for fr in fallback_rows]
    try:
        parsed = safe_json_parse(raw)
        if not isinstance(parsed, list):
            raise ValueError("Expected JSON array")
    except Exception as e:
        print(f"[ERROR] JSON parse failed: {e}. Raw: {raw[:300]}")
        return [_heuristic_label(fr, population, analyzer) for fr in fallback_rows]

    by_id = {p["submission_id"]: p for p in fallback_rows}
    parsed_by_id = {}
    for entry in parsed:
        sid = (entry.get("submission_id") or "").strip()
        if sid in by_id:
            parsed_by_id[sid] = entry

    out = []
    for fr in fallback_rows:
        sid = fr["submission_id"]
        compound = analyzer.polarity_scores(fr["ai_q7_text"])["compound"]
        v_sent = vader_sentiment_label(compound)
        v_sev = vader_severity(compound)
        if sid in parsed_by_id:
            entry = parsed_by_id[sid]
            entry["submission_id"] = sid
            entry["ai_q7_variant"] = fr["ai_q7_variant"]
            entry["ai_q7_text"] = fr["ai_q7_text"]
            out.append(normalise_label(entry, population, fr["ai_q7_text"],
                                       v_sent, v_sev))
        else:
            out.append(_heuristic_label(fr, population, analyzer))
    return out


def _heuristic_label(fr: dict, population: str,
                     analyzer: SentimentIntensityAnalyzer) -> dict:
    compound = analyzer.polarity_scores(fr["ai_q7_text"])["compound"]
    v_sent = vader_sentiment_label(compound)
    v_sev = vader_severity(compound)
    if population == "Yes":
        label = pick_yes_fallback_label(fr["ai_q7_text"], v_sent)
    else:
        label = pick_no_fallback_label(fr["ai_q7_text"])
    summary = f"Heuristic fallback: {label.replace('_', ' ')}."
    return normalise_label({
        "submission_id": fr["submission_id"],
        "ai_q7_variant": fr["ai_q7_variant"],
        "ai_q7_text": fr["ai_q7_text"],
        "ai_label": label,
        "ai_sentiment": v_sent,
        "ai_severity": v_sev,
        "ai_summary": summary,
    }, population, fr["ai_q7_text"], v_sent, v_sev)


def main():
    print("[STEP 1] Initialising SheetsClient")
    sc = SheetsClient()

    print("[STEP 2] Syncing new responses to Enriched")
    sc.sync_new_responses_to_enriched()

    print("[STEP 3] Fetching unprocessed rows")
    unprocessed = sc.get_unprocessed_rows()
    if not unprocessed:
        print("No rows to process. Exiting.")
        sys.exit(0)

    batch = unprocessed[:MAX_BATCH]
    print(f"[STEP 4] Processing {len(batch)} of {len(unprocessed)} unprocessed row(s)")

    print("[STEP 5] Determining Q7 variants")
    prepared = []
    for r in batch:
        variant, text = determine_variant(r)
        prepared.append({
            "submission_id": r["submission_id"],
            "q1": (r.get("3") or "").strip(),
            "ai_q7_variant": variant,
            "ai_q7_text": text,
        })

    yes_rows, no_rows, none_rows = [], [], []
    for p in prepared:
        if p["ai_q7_variant"] == "NONE" or not p["ai_q7_text"]:
            none_rows.append(p)
        elif p["ai_q7_variant"] in ("Q7A", "Q7B", "Q7C"):
            yes_rows.append(p)
        elif p["ai_q7_variant"] == "Q7D":
            no_rows.append(p)

    print(f"[STEP 6] Split: yes={len(yes_rows)} no={len(no_rows)} none={len(none_rows)}")

    final_labels = []

    print("[STEP 7] Handling NONE rows (no Groq)")
    for p in none_rows:
        final_labels.append({
            "submission_id": p["submission_id"],
            "ai_q7_variant": "NONE",
            "ai_q7_text": "",
            "ai_label": "general_feedback",
            "ai_sentiment": "neutral",
            "ai_severity": 1,
            "ai_summary": "No open feedback provided",
        })

    print("[STEP 8] VADER triage on Yes rows (Q7A high-confidence positive only)")
    analyzer = SentimentIntensityAnalyzer()
    yes_for_groq = []
    for p in yes_rows:
        compound = analyzer.polarity_scores(p["ai_q7_text"])["compound"]
        # Only the satisfied path (Q7A) with a strongly positive score skips Groq.
        # Q7B (neutral path) and Q7C (dissatisfied path) ALWAYS need Groq judgement.
        if p["ai_q7_variant"] == "Q7A" and compound >= 0.5 and len(p["ai_q7_text"]) >= 8:
            final_labels.append({
                "submission_id": p["submission_id"],
                "ai_q7_variant": p["ai_q7_variant"],
                "ai_q7_text": p["ai_q7_text"],
                "ai_label": "positive_experience",
                "ai_sentiment": "positive",
                "ai_severity": 1,
                "ai_summary": "VADER: clearly positive response.",
            })
        else:
            yes_for_groq.append(p)

    print(f"[STEP 9] Groq batches: yes={len(yes_for_groq)} no={len(no_rows)}")
    groq_key = os.environ["GROQ_KEY_1"]

    if yes_for_groq:
        responses_json = json.dumps([
            {
                "submission_id": p["submission_id"],
                "ai_q7_variant": p["ai_q7_variant"],
                "ai_q7_text": p["ai_q7_text"],
            }
            for p in yes_for_groq
        ], ensure_ascii=False)
        prompt = build_labelling_yes_prompt(len(yes_for_groq), responses_json)
        results = call_groq_batch(groq_key, prompt, yes_for_groq, "Yes", analyzer)
        final_labels.extend(results)

    if no_rows:
        responses_json = json.dumps([
            {
                "submission_id": p["submission_id"],
                "ai_q7_variant": p["ai_q7_variant"],
                "ai_q7_text": p["ai_q7_text"],
            }
            for p in no_rows
        ], ensure_ascii=False)
        prompt = build_labelling_no_prompt(len(no_rows), responses_json)
        results = call_groq_batch(groq_key, prompt, no_rows, "No", analyzer)
        final_labels.extend(results)

    print(f"[STEP 10] Writing {len(final_labels)} label(s) to Enriched")
    sc.write_labels(final_labels)

    print(f"[STEP 11] Done. Processed {len(final_labels)} of {len(batch)} row(s).")
    sys.exit(0)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as e:
        print(f"Labelling failed: {e}")
        sys.exit(1)
