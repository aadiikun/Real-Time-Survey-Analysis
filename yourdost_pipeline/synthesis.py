import os
import sys

from dotenv import load_dotenv

from groq_client import call_groq, safe_json_parse
from math_engine import MathEngine
from prompts import build_math_narrative_prompt, build_master_summary_prompt
from sheets_client import SheetsClient

load_dotenv()


def build_flag_summary(metrics: dict) -> str:
    lines = []
    yes_dist = metrics["label_distributions"]["yes_label_dist"]
    no_dist = metrics["label_distributions"]["no_label_dist"]
    for label, d in yes_dist.items():
        if d["count"] >= 3 or label == "emotional_concern":
            lines.append(f"  YES/{label}: {d['count']} ({d['pct']}%)")
    for label, d in no_dist.items():
        if d["count"] >= 3:
            lines.append(f"  NO/{label}: {d['count']} ({d['pct']}%)")
    agi = metrics["composite"]["AGI"]
    pri = metrics["composite"]["PRI"]
    ses = metrics["composite"]["SES"]
    if agi > 0.5:
        lines.append(f"  AGI elevated: {agi}")
    if pri > 0.3:
        lines.append(f"  PRI elevated: {pri}")
    if 0 < ses < 3.0:
        lines.append(f"  SES low: {ses}")
    return "\n".join(lines) if lines else "  No active flag themes."


def build_flag_cards(metrics: dict) -> list:
    cards = []
    yes_dist = metrics["label_distributions"]["yes_label_dist"]
    no_dist = metrics["label_distributions"]["no_label_dist"]
    yes_count = metrics["yes_count"]
    no_count = metrics["no_count"]
    ses = metrics["composite"]["SES"]
    agi = metrics["composite"]["AGI"]
    pri = metrics["composite"]["PRI"]

    severity_order = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3}

    yes_routing = {
        "emotional_concern": ("YourDOST", "CRITICAL"),
        "counselor_quality": ("YourDOST", "HIGH"),
        "accessibility_issue": ("Both", "HIGH"),
        "improvement_suggestion": ("YourDOST", "MEDIUM"),
        "positive_experience": ("YourDOST", "MEDIUM"),
        "general_feedback": ("YourDOST", "MEDIUM"),
    }
    no_routing = {
        "unaware": ("IILM Admin", "HIGH"),
        "inaccessible": ("Both", "HIGH"),
        "distrust": ("Both", "CRITICAL"),
        "negative_perception": ("IILM Admin", "HIGH"),
        "indifferent": ("IILM Admin", "MEDIUM"),
    }

    for label, d in yes_dist.items():
        count = d["count"]
        if label == "emotional_concern" and count > 0:
            routing, severity = yes_routing.get(label, ("YourDOST", "CRITICAL"))
            cards.append({
                "title": "Emotional Concern Signals",
                "severity": "CRITICAL",
                "count": count,
                "pct": d["pct"],
                "math_backing": f"SES={ses}",
                "insight": "Responses contain distress signals requiring immediate review.",
                "routing": routing,
                "population": "Yes",
                "label": label,
            })
        elif count >= 3:
            routing, severity = yes_routing.get(label, ("YourDOST", "MEDIUM"))
            cards.append({
                "title": label.replace("_", " ").title(),
                "severity": severity,
                "count": count,
                "pct": d["pct"],
                "math_backing": f"SES={ses}",
                "insight": f"{count} Yes-population responses cluster under {label}.",
                "routing": routing,
                "population": "Yes",
                "label": label,
            })

    for label, d in no_dist.items():
        count = d["count"]
        if count >= 3:
            routing, severity = no_routing.get(label, ("IILM Admin", "MEDIUM"))
            cards.append({
                "title": label.replace("_", " ").title(),
                "severity": severity,
                "count": count,
                "pct": d["pct"],
                "math_backing": f"AGI={agi} PRI={pri}",
                "insight": f"{count} No-population responses indicate {label}.",
                "routing": routing,
                "population": "No",
                "label": label,
            })

    if agi > 0.7:
        cards.append({
            "title": "Critical Awareness Gap",
            "severity": "CRITICAL",
            "count": no_count,
            "pct": round(agi * 100, 2),
            "math_backing": f"AGI={agi}",
            "insight": "Over 70% of non-users cite lack of awareness. Comms must be the top priority.",
            "routing": "IILM Admin",
            "population": "No",
            "label": "awareness_gap",
        })
    if pri > 0.3:
        cards.append({
            "title": "Perception Risk",
            "severity": "HIGH",
            "count": no_count,
            "pct": round(pri * 100, 2),
            "math_backing": f"PRI={pri}",
            "insight": "Material share of non-users actively dismiss the service.",
            "routing": "IILM Admin",
            "population": "No",
            "label": "perception_risk",
        })
    if 0 < ses < 3.0:
        cards.append({
            "title": "Service Quality Concern",
            "severity": "HIGH",
            "count": yes_count,
            "pct": 0.0,
            "math_backing": f"SES={ses}",
            "insight": "Service Effectiveness Score below 3.0 — quality intervention needed.",
            "routing": "YourDOST",
            "population": "Yes",
            "label": "service_quality",
        })

    cards.sort(key=lambda c: (severity_order.get(c["severity"], 9), -c["count"]))
    return cards


def main():
    print("[STEP 1] Checking lock")
    sc = SheetsClient()
    if sc.get_lock() == "RUNNING":
        print("Synthesis already running. Aborting.")
        sys.exit(0)
    sc.set_lock("RUNNING")

    try:
        print("[STEP 2] Loading data")
        rows = sc.get_all_responses()
        enriched = sc.get_enriched_rows()
        if not rows:
            print("No responses. Exiting.")
            sys.exit(0)

        print("[STEP 3] Computing math")
        engine = MathEngine(rows, enriched)
        math_summary = engine.get_math_summary_for_llm()
        label_dist = engine.get_label_distribution_summary()
        full_metrics = engine.compute_all()

        print("[STEP 4] Reading rolling context")
        intel = sc.get_intelligence()
        rolling_context = (
            intel.get("rolling_context")
            or intel.get("context")
            or "No previous context. This is the first synthesis run."
        )

        print("[STEP 5] Groq Call 1 — math narrative")
        groq_key = os.environ["GROQ_KEY_2"]
        prompt1 = build_math_narrative_prompt(rolling_context, math_summary, label_dist)
        call1_output = call_groq(groq_key, prompt1, max_tokens=300)

        print("[STEP 6] Building flag summary")
        flag_summary = build_flag_summary(full_metrics)

        print("[STEP 7] Groq Call 3 — master summary")
        prompt3 = build_master_summary_prompt(rolling_context, call1_output, flag_summary)
        call3_raw = call_groq(groq_key, prompt3, max_tokens=500)
        try:
            call3 = safe_json_parse(call3_raw)
            executive_paragraph = call3.get("executive_paragraph", call1_output)
            new_rolling = call3.get("new_rolling_context", "")
        except Exception as e:
            print(f"[WARN] Master JSON parse failed: {e}. Falling back.")
            executive_paragraph = call1_output
            new_rolling = (
                f"Run total={full_metrics['total']} "
                f"yes={full_metrics['yes_pct']}% no={full_metrics['no_pct']}% "
                f"NPS={full_metrics['nps']['nps_score']} "
                f"SES={full_metrics['composite']['SES']} "
                f"AGI={full_metrics['composite']['AGI']} "
                f"PRI={full_metrics['composite']['PRI']}."
            )

        print("[STEP 8] Building flag cards")
        flag_cards = build_flag_cards(full_metrics)

        print("[STEP 9] Writing outputs")
        sc.write_flags(flag_cards)
        sc.write_intelligence(executive_paragraph, new_rolling, full_metrics["total"])
        sc.append_archive(
            executive_paragraph=executive_paragraph,
            response_count=full_metrics["total"],
            metrics={
                "nps": full_metrics["nps"]["nps_score"],
                "ses": full_metrics["composite"]["SES"],
                "agi": full_metrics["composite"]["AGI"],
                "pri": full_metrics["composite"]["PRI"],
                "yes_pct": full_metrics["yes_pct"],
                "no_pct": full_metrics["no_pct"],
            },
        )

        print("[STEP 10] Synthesis complete.")
        sys.exit(0)
    finally:
        sc.set_lock("IDLE")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as e:
        print(f"Synthesis failed: {e}")
        sys.exit(1)
