import os
from datetime import datetime, timezone

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from math_engine import MathEngine
from sheets_client import SheetsClient

load_dotenv()

app = FastAPI(title="YourDOST Feedback Intelligence API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    allow_credentials=False,
)


def _empty_dashboard():
    return {
        "last_updated": "",
        "kpis": {
            "total": 0, "yes_count": 0, "no_count": 0,
            "yes_pct": 0.0, "no_pct": 0.0,
            "nps": 0.0, "ses": 0.0, "agi": 0.0, "pri": 0.0,
        },
        "distributions": {
            "ease": {}, "satisfaction": {}, "impact": {},
            "recommend": {}, "services": {},
        },
        "flag_cards": [],
        "master_insight": "",
        "enriched_feed": [],
        "bifurcated": {
            "yes": {
                "count": 0, "pct": 0.0, "top_themes": [],
                "sentiment": {}, "ses": 0.0, "nps": 0.0,
                "top_feature": "", "top_feature_pct": 0.0,
            },
            "no": {
                "count": 0, "pct": 0.0, "barrier_distribution": {},
                "agi": 0.0, "pri": 0.0, "blank_rate": 0.0,
            },
        },
    }


@app.get("/health")
def health():
    return {"status": "ok", "timestamp": datetime.now(timezone.utc).isoformat()}


@app.get("/dashboard")
def dashboard():
    try:
        sc = SheetsClient()
        rows = sc.get_all_responses()
        enriched = sc.get_enriched_rows()
        intel = sc.get_intelligence()
        flags = sc.get_flags()

        if not rows:
            out = _empty_dashboard()
            out["last_updated"] = intel.get("timestamp", "")
            out["master_insight"] = intel.get("context", "")
            out["flag_cards"] = flags
            return out

        engine = MathEngine(rows, enriched)
        m = engine.compute_all()

        services_dist = {
            svc: {"count": cnt, "pct": m["services"]["service_pct"].get(svc, 0.0)}
            for svc, cnt in m["services"]["service_counts"].items()
        }

        feed = []
        for r in enriched:
            if (r.get("19") or "").strip() == "done":
                feed.append({
                    "submission_id": r.get("0", ""),
                    "submitted_at": r.get("2", ""),
                    "q1": r.get("3", ""),
                    "ai_q7_variant": r.get("13", ""),
                    "ai_q7_text": r.get("14", ""),
                    "ai_label": r.get("15", ""),
                    "ai_sentiment": r.get("16", ""),
                    "ai_severity": r.get("17", ""),
                    "ai_summary": r.get("18", ""),
                })
        feed.sort(key=lambda x: x["submitted_at"], reverse=True)
        feed = feed[:20]

        yes_labels = m["label_distributions"]["yes_label_dist"]
        top_themes = sorted(
            [{"label": k, "count": v["count"], "pct": v["pct"]} for k, v in yes_labels.items()],
            key=lambda x: x["count"], reverse=True,
        )[:5]

        sentiment = {
            k: {"count": v["count"], "pct": v["pct"]}
            for k, v in m["label_distributions"]["yes_sentiment_dist"].items()
        }

        no_barriers = {
            k: {"count": v["count"], "pct": v["pct"]}
            for k, v in m["label_distributions"]["no_label_dist"].items()
        }

        yes_only_nps_values = engine.yes_df["q6_recommend"].tolist()
        from math_engine import NPS_PROMOTERS, NPS_DETRACTORS, NPS_PASSIVES
        yp = sum(1 for v in yes_only_nps_values if v in NPS_PROMOTERS)
        yd = sum(1 for v in yes_only_nps_values if v in NPS_DETRACTORS)
        ypa = sum(1 for v in yes_only_nps_values if v in NPS_PASSIVES)
        yvalid = yp + ypa + yd
        yes_nps = round((yp - yd) / yvalid * 100, 1) if yvalid else 0.0

        return {
            "last_updated": intel.get("timestamp", ""),
            "kpis": {
                "total": m["total"],
                "yes_count": m["yes_count"],
                "no_count": m["no_count"],
                "yes_pct": m["yes_pct"],
                "no_pct": m["no_pct"],
                "nps": m["nps"]["nps_score"],
                "ses": m["composite"]["SES"],
                "agi": m["composite"]["AGI"],
                "pri": m["composite"]["PRI"],
            },
            "distributions": {
                "ease": m["ease"]["distribution"],
                "satisfaction": m["satisfaction"]["distribution"],
                "impact": m["impact"]["distribution"],
                "recommend": m["recommend"]["distribution"],
                "services": services_dist,
            },
            "flag_cards": flags,
            "master_insight": intel.get("context", ""),
            "enriched_feed": feed,
            "bifurcated": {
                "yes": {
                    "count": m["yes_count"],
                    "pct": m["yes_pct"],
                    "top_themes": top_themes,
                    "sentiment": sentiment,
                    "ses": m["composite"]["SES"],
                    "nps": yes_nps,
                    "top_feature": m["services"]["top_feature"],
                    "top_feature_pct": m["services"]["top_feature_pct"],
                },
                "no": {
                    "count": m["no_count"],
                    "pct": m["no_pct"],
                    "barrier_distribution": no_barriers,
                    "agi": m["composite"]["AGI"],
                    "pri": m["composite"]["PRI"],
                    "blank_rate": m["blank_rates"]["no_blank_pct"],
                },
            },
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Dashboard error: {e}")


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("API_PORT", "8005"))
    uvicorn.run(app, host="0.0.0.0", port=port)
