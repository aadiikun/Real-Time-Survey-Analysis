from collections import Counter
import pandas as pd

EASE_MAP = {
    "Very Easy": 5, "Easy": 4, "Neutral": 3,
    "Difficult": 2, "Very Difficult": 1, "Not applicable": None,
}

IMPACT_MAP = {
    "Helped Significantly": 4, "Helped Moderately": 3,
    "Helped Slightly": 2, "Did Not Help": 1,
    "Not applicable": None,
}

SATISFACTION_MAP = {
    "Very Satisfied": 5, "Satisfied": 4, "Neutral": 3,
    "Dissatisfied": 2, "Very Dissatisfied": 1,
    "Not applicable": None,
}

RECOMMEND_MAP = {
    "Very Likely": 5, "Likely": 4, "Neutral": 3,
    "Unlikely": 2, "Very Unlikely": 1,
}

NPS_PROMOTERS = {"Very Likely", "Likely"}
NPS_PASSIVES = {"Neutral"}
NPS_DETRACTORS = {"Unlikely", "Very Unlikely"}

INDEX_TO_NAME = {
    "0": "submission_id",
    "1": "respondent_id",
    "2": "submitted_at",
    "3": "q1",
    "4": "q2_services",
    "5": "q3_ease",
    "6": "q5_impact",
    "7": "q6_recommend",
    "8": "q4_satisfaction",
    "9": "q7a",
    "10": "q7b",
    "11": "q7c",
    "12": "q7d",
}


def _clean_str(v):
    if v is None:
        return ""
    s = str(v).strip()
    if s.lower() == "nan":
        return ""
    return s


class MathEngine:
    def __init__(self, rows: list, enriched_rows: list):
        self.rows = rows or []
        self.enriched_rows = enriched_rows or []

        if self.rows:
            df = pd.DataFrame(self.rows)
            for k, name in INDEX_TO_NAME.items():
                if k not in df.columns:
                    df[name] = ""
                else:
                    df[name] = df[k].apply(_clean_str)
            keep = list(INDEX_TO_NAME.values())
            df = df[keep]
        else:
            df = pd.DataFrame(columns=list(INDEX_TO_NAME.values()))

        self.df = df
        self.yes_df = df[df["q1"] == "Yes"].copy()
        self.no_df = df[df["q1"] == "No"].copy()

        if self.enriched_rows:
            edf = pd.DataFrame(self.enriched_rows)
            for col in ["0", "3", "13", "14", "15", "16", "17", "18", "19"]:
                if col not in edf.columns:
                    edf[col] = ""
            edf = edf.rename(columns={
                "0": "submission_id", "3": "q1",
                "13": "ai_q7_variant", "14": "ai_q7_text",
                "15": "ai_label", "16": "ai_sentiment",
                "17": "ai_severity", "18": "ai_summary",
                "19": "ai_labelled",
            })
            for c in ["submission_id", "q1", "ai_q7_variant", "ai_q7_text",
                      "ai_label", "ai_sentiment", "ai_severity",
                      "ai_summary", "ai_labelled"]:
                edf[c] = edf[c].apply(_clean_str)
            self.enriched_df = edf
        else:
            self.enriched_df = pd.DataFrame(columns=[
                "submission_id", "q1", "ai_q7_variant", "ai_q7_text",
                "ai_label", "ai_sentiment", "ai_severity",
                "ai_summary", "ai_labelled",
            ])

    def _binary_split(self) -> dict:
        total = len(self.df)
        yes_count = len(self.yes_df)
        no_count = len(self.no_df)
        yes_pct = round(yes_count / total * 100, 2) if total else 0.0
        no_pct = round(no_count / total * 100, 2) if total else 0.0
        return {
            "total": total, "yes_count": yes_count, "no_count": no_count,
            "yes_pct": yes_pct, "no_pct": no_pct,
        }

    def _likert_distribution(self, df: pd.DataFrame, col_name: str, value_map: dict) -> dict:
        distribution = {}
        valid_count = 0
        weighted_sum = 0.0
        col_values = df[col_name].tolist() if col_name in df.columns else []

        for option, weight in value_map.items():
            count = sum(1 for v in col_values if v == option)
            if weight is not None:
                valid_count += count
                weighted_sum += weight * count
            distribution[option] = {"count": count, "pct": 0.0}

        for option, weight in value_map.items():
            count = distribution[option]["count"]
            if weight is not None and valid_count > 0:
                distribution[option]["pct"] = round(count / valid_count * 100, 2)
            elif weight is None:
                distribution[option]["pct"] = 0.0

        weighted_score = round(weighted_sum / valid_count, 2) if valid_count > 0 else 0.0
        return {
            "distribution": distribution,
            "weighted_score": weighted_score,
            "valid_count": valid_count,
        }

    def _compute_ease(self) -> dict:
        return self._likert_distribution(self.yes_df, "q3_ease", EASE_MAP)

    def _compute_satisfaction(self) -> dict:
        return self._likert_distribution(self.yes_df, "q4_satisfaction", SATISFACTION_MAP)

    def _compute_impact(self) -> dict:
        return self._likert_distribution(self.yes_df, "q5_impact", IMPACT_MAP)

    def _compute_recommend(self) -> dict:
        rec_map_full = {k: v for k, v in RECOMMEND_MAP.items()}
        return self._likert_distribution(self.df, "q6_recommend", rec_map_full)

    def _compute_nps(self) -> dict:
        values = [v for v in self.df["q6_recommend"].tolist() if v]
        promoters = sum(1 for v in values if v in NPS_PROMOTERS)
        passives = sum(1 for v in values if v in NPS_PASSIVES)
        detractors = sum(1 for v in values if v in NPS_DETRACTORS)
        valid = promoters + passives + detractors
        if valid == 0:
            return {
                "nps_score": 0.0, "promoters": 0, "promoter_pct": 0.0,
                "passives": 0, "passive_pct": 0.0,
                "detractors": 0, "detractor_pct": 0.0, "valid_count": 0,
            }
        nps_score = round((promoters - detractors) / valid * 100, 1)
        return {
            "nps_score": nps_score,
            "promoters": promoters,
            "promoter_pct": round(promoters / valid * 100, 2),
            "passives": passives,
            "passive_pct": round(passives / valid * 100, 2),
            "detractors": detractors,
            "detractor_pct": round(detractors / valid * 100, 2),
            "valid_count": valid,
        }

    def _compute_services(self) -> dict:
        yes_count = len(self.yes_df)
        counter = Counter()
        users_with_any = 0
        for raw in self.yes_df["q2_services"].tolist():
            if not raw:
                continue
            parts = [p.strip() for p in raw.split(",")]
            parts = [p for p in parts if p and p != "Not applicable"]
            if parts:
                users_with_any += 1
            for p in parts:
                counter[p] += 1
        sorted_items = counter.most_common()
        service_counts = {k: v for k, v in sorted_items}
        service_pct = {
            k: round(v / yes_count * 100, 2) if yes_count else 0.0
            for k, v in sorted_items
        }
        if sorted_items:
            top_feature, top_count = sorted_items[0]
            top_feature_pct = round(top_count / yes_count * 100, 2) if yes_count else 0.0
        else:
            top_feature = ""
            top_feature_pct = 0.0
        return {
            "service_counts": service_counts,
            "service_pct": service_pct,
            "top_feature": top_feature,
            "top_feature_pct": top_feature_pct,
            "unique_service_users": users_with_any,
        }

    def _compute_composite(self, ease: dict, satisfaction: dict, impact: dict, agi_pri: dict) -> dict:
        yes_count = len(self.yes_df)
        if yes_count == 0:
            ses = 0.0
        else:
            components = []
            if ease["weighted_score"] > 0:
                components.append((ease["weighted_score"] / 5, 0.30))
            if satisfaction["weighted_score"] > 0:
                components.append((satisfaction["weighted_score"] / 5, 0.40))
            if impact["weighted_score"] > 0:
                components.append((impact["weighted_score"] / 4, 0.30))
            if not components:
                ses = 0.0
            else:
                total_weight = sum(w for _, w in components)
                normalized = sum(n * (w / total_weight) for n, w in components)
                ses = round(normalized * 5, 2)
        return {
            "SES": ses,
            "AGI": agi_pri["AGI"],
            "PRI": agi_pri["PRI"],
        }

    def _compute_agi_pri(self) -> dict:
        no_count = len(self.no_df)
        if no_count == 0 or self.enriched_df.empty:
            return {"AGI": 0.0, "PRI": 0.0}
        e = self.enriched_df
        done = e[(e["ai_labelled"] == "done") & (e["q1"] == "No")]
        unaware = (done["ai_label"] == "unaware").sum()
        negperc = (done["ai_label"] == "negative_perception").sum()
        agi = round(unaware / no_count, 2) if no_count else 0.0
        pri = round(negperc / no_count, 2) if no_count else 0.0
        return {"AGI": float(agi), "PRI": float(pri)}

    def _compute_label_distributions(self) -> dict:
        e = self.enriched_df
        if e.empty:
            return {
                "yes_label_dist": {}, "no_label_dist": {},
                "yes_sentiment_dist": {}, "contradiction_count": 0,
            }
        done = e[e["ai_labelled"] == "done"]
        yes_done = done[done["q1"] == "Yes"]
        no_done = done[done["q1"] == "No"]
        yes_total = len(yes_done)
        no_total = len(no_done)

        yes_label_dist = {}
        for label, count in Counter(yes_done["ai_label"].tolist()).items():
            if not label:
                continue
            yes_label_dist[label] = {
                "count": int(count),
                "pct": round(count / yes_total * 100, 2) if yes_total else 0.0,
            }

        no_label_dist = {}
        for label, count in Counter(no_done["ai_label"].tolist()).items():
            if not label:
                continue
            no_label_dist[label] = {
                "count": int(count),
                "pct": round(count / no_total * 100, 2) if no_total else 0.0,
            }

        yes_sentiment_dist = {}
        for sent, count in Counter(yes_done["ai_sentiment"].tolist()).items():
            if not sent:
                continue
            yes_sentiment_dist[sent] = {
                "count": int(count),
                "pct": round(count / yes_total * 100, 2) if yes_total else 0.0,
            }

        contradictions = 0
        for _, r in done.iterrows():
            v = r["ai_q7_variant"]
            s = r["ai_sentiment"]
            if v == "Q7A" and s == "negative":
                contradictions += 1
            elif v == "Q7C" and s == "positive":
                contradictions += 1

        return {
            "yes_label_dist": yes_label_dist,
            "no_label_dist": no_label_dist,
            "yes_sentiment_dist": yes_sentiment_dist,
            "contradiction_count": contradictions,
        }

    def _compute_blank_rates(self) -> dict:
        total = len(self.df)
        yes_total = len(self.yes_df)
        no_total = len(self.no_df)
        e = self.enriched_df

        if e.empty:
            return {
                "total_blank_pct": 100.0 if total else 0.0,
                "yes_blank_pct": 100.0 if yes_total else 0.0,
                "no_blank_pct": 100.0 if no_total else 0.0,
            }

        filled_all = (e["ai_q7_text"].str.strip() != "").sum()
        filled_yes = ((e["q1"] == "Yes") & (e["ai_q7_text"].str.strip() != "")).sum()
        filled_no = ((e["q1"] == "No") & (e["ai_q7_text"].str.strip() != "")).sum()

        return {
            "total_blank_pct": round((total - filled_all) / total * 100, 2) if total else 0.0,
            "yes_blank_pct": round((yes_total - filled_yes) / yes_total * 100, 2) if yes_total else 0.0,
            "no_blank_pct": round((no_total - filled_no) / no_total * 100, 2) if no_total else 0.0,
        }

    def compute_all(self) -> dict:
        binary = self._binary_split()
        ease = self._compute_ease()
        satisfaction = self._compute_satisfaction()
        impact = self._compute_impact()
        recommend = self._compute_recommend()
        nps = self._compute_nps()
        services = self._compute_services()
        agi_pri = self._compute_agi_pri()
        composite = self._compute_composite(ease, satisfaction, impact, agi_pri)
        labels = self._compute_label_distributions()
        blanks = self._compute_blank_rates()

        return {
            **binary,
            "ease": ease,
            "satisfaction": satisfaction,
            "impact": impact,
            "recommend": recommend,
            "nps": nps,
            "services": services,
            "composite": composite,
            "label_distributions": labels,
            "blank_rates": blanks,
        }

    def get_math_summary_for_llm(self) -> str:
        m = self.compute_all()
        lines = []
        lines.append(f"TOTAL RESPONSES: {m['total']}")
        lines.append(f"YES (used YourDOST): {m['yes_count']} ({m['yes_pct']}%)")
        lines.append(f"NO (never used): {m['no_count']} ({m['no_pct']}%)")
        lines.append("")
        lines.append("--- YES POPULATION ---")
        nps = m["nps"]
        lines.append(
            f"NPS Score: {nps['nps_score']} (Promoters: {nps['promoter_pct']}% | "
            f"Passives: {nps['passive_pct']}% | Detractors: {nps['detractor_pct']}%)"
        )
        lines.append(f"Service Effectiveness Score (SES): {m['composite']['SES']}/5")
        lines.append("")
        lines.append(f"Ease of Access [weighted: {m['ease']['weighted_score']}/5]:")
        for opt, d in m["ease"]["distribution"].items():
            if d["count"] > 0:
                lines.append(f"  {opt}: {d['count']} ({d['pct']}%)")
        lines.append("")
        lines.append(f"Satisfaction [weighted: {m['satisfaction']['weighted_score']}/5]:")
        for opt, d in m["satisfaction"]["distribution"].items():
            if d["count"] > 0:
                lines.append(f"  {opt}: {d['count']} ({d['pct']}%)")
        lines.append("")
        lines.append(f"Impact on Wellbeing [weighted: {m['impact']['weighted_score']}/4]:")
        for opt, d in m["impact"]["distribution"].items():
            if d["count"] > 0:
                lines.append(f"  {opt}: {d['count']} ({d['pct']}%)")
        lines.append("")
        lines.append("Services Used (Yes population):")
        for svc, count in m["services"]["service_counts"].items():
            pct = m["services"]["service_pct"].get(svc, 0.0)
            lines.append(f"  {svc}: {count} ({pct}%)")
        lines.append(
            f"Top Feature: {m['services']['top_feature']} "
            f"({m['services']['top_feature_pct']}%)"
        )
        lines.append("")
        lines.append("--- YES POPULATION AI LABELS ---")
        for label, d in m["label_distributions"]["yes_label_dist"].items():
            if d["count"] > 0:
                lines.append(f"  {label}: {d['count']} ({d['pct']}%)")
        sent = m["label_distributions"]["yes_sentiment_dist"]
        pos = sent.get("positive", {}).get("pct", 0.0)
        neu = sent.get("neutral", {}).get("pct", 0.0)
        neg = sent.get("negative", {}).get("pct", 0.0)
        lines.append(f"Sentiment: positive {pos}% | neutral {neu}% | negative {neg}%")
        lines.append(
            f"Contradictions detected: {m['label_distributions']['contradiction_count']}"
        )
        lines.append("")
        lines.append("--- NO POPULATION ---")
        lines.append(f"Awareness Gap Index (AGI): {m['composite']['AGI']}")
        lines.append(f"Perception Risk Index (PRI): {m['composite']['PRI']}")
        lines.append("")
        lines.append("Barrier Classification:")
        for label, d in m["label_distributions"]["no_label_dist"].items():
            if d["count"] > 0:
                lines.append(f"  {label}: {d['count']} ({d['pct']}%)")
        lines.append("")
        lines.append(f"Q7 Blank Rate: {m['blank_rates']['total_blank_pct']}%")
        return "\n".join(lines)

    def get_label_distribution_summary(self) -> str:
        m = self.compute_all()
        lines = []
        lines.append("Yes population labels:")
        for label, d in m["label_distributions"]["yes_label_dist"].items():
            if d["count"] > 0:
                lines.append(f"  {label}: {d['count']} ({d['pct']}%)")
        lines.append("No population labels:")
        for label, d in m["label_distributions"]["no_label_dist"].items():
            if d["count"] > 0:
                lines.append(f"  {label}: {d['count']} ({d['pct']}%)")
        sent = m["label_distributions"]["yes_sentiment_dist"]
        if sent:
            lines.append("Yes sentiment:")
            for s, d in sent.items():
                lines.append(f"  {s}: {d['count']} ({d['pct']}%)")
        lines.append(
            f"Contradictions: {m['label_distributions']['contradiction_count']}"
        )
        return "\n".join(lines) if lines else "No labelled data available."
