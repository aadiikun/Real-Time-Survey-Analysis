import json
import sys

from math_engine import MathEngine


rows = [
    {"0":"bZk1eQ7","1":"J9MDQNo","2":"2026-06-09 8:42:01",
     "3":"Yes","4":"Chat-based support","5":"Easy",
     "6":"Helped Significantly","7":"Likely","8":"Satisfied",
     "9":"It was nice.","10":"","11":"","12":""},
    {"0":"q5B8RYO","1":"7RMvQv2","2":"2026-06-09 8:44:49",
     "3":"Yes","4":"One-on-one counseling on call, Webinars / Workshops, Self-help resources",
     "5":"Easy","6":"Helped Significantly","7":"Neutral",
     "8":"Dissatisfied","9":"","10":"","11":"asdasw","12":""},
    {"0":"VplWJb6","1":"EkMD9kB","2":"2026-06-09 8:49:51",
     "3":"Yes","4":"One-on-one counseling on call, One-on-one counseling in person, Psychological assessments",
     "5":"Easy","6":"Helped Moderately","7":"Likely",
     "8":"Neutral","9":"","10":"It was great","11":"","12":""},
    {"0":"jeMNVkY","1":"D4MAzaE","2":"2026-06-10 8:09:56",
     "3":"No","4":"","5":"","6":"","7":"","8":"",
     "9":"","10":"","11":"","12":"Nothing"},
    {"0":"Ge1WP7O","1":"Y5kpaeN","2":"2026-06-10 8:10:10",
     "3":"No","4":"","5":"","6":"","7":"","8":"",
     "9":"","10":"","11":"","12":"Not available"},
    {"0":"2jk062V","1":"D4MAz85","2":"2026-06-10 8:11:14",
     "3":"Yes","4":"Chat-based support, One-on-one counseling on call",
     "5":"Very Easy","6":"Did Not Help","7":"Neutral",
     "8":"Dissatisfied","9":"","10":"","11":"The quality of psychologists available are not that great means the type of feedback after the session or in session tips given by them is too basic","12":""},
    {"0":"OQPvNOp","1":"68MANqe","2":"2026-06-10 8:11:27",
     "3":"No","4":"","5":"","6":"","7":"","8":"",
     "9":"","10":"","11":"","12":"Don't know about it"},
    {"0":"gbA2oR1","1":"Y5kpa2q","2":"2026-06-10 8:11:31",
     "3":"No","4":"","5":"","6":"","7":"","8":"",
     "9":"","10":"","11":"","12":"Don't know"},
    {"0":"yXyLQrd","1":"yPzj904","2":"2026-06-10 8:14:44",
     "3":"Yes","4":"Chat-based support, Psychological assessments",
     "5":"Difficult","6":"Helped Slightly","7":"Unlikely",
     "8":"Neutral","9":"","10":"Please improve the app and make it accessible","11":"","12":""},
    {"0":"Z9V0xXy","1":"0Qa1xqP","2":"2026-06-10 8:24:09",
     "3":"Yes","4":"One-on-one counseling on call",
     "5":"Very Easy","6":"Helped Moderately","7":"Likely",
     "8":"Satisfied","9":"Instant Chat/video support","10":"","11":"","12":""},
    {"0":"jeMNNxE","1":"pbvRLOV","2":"2026-06-10 8:27:10",
     "3":"No","4":"","5":"","6":"","7":"","8":"",
     "9":"","10":"","11":"","12":"Useless thing ever"},
    {"0":"BE1NN24","1":"LZkvdXz","2":"2026-06-10 8:28:07",
     "3":"No","4":"","5":"","6":"","7":"","8":"",
     "9":"","10":"","11":"","12":"I don't know about it"},
    {"0":"laAQQxW","1":"RGkvzjj","2":"2026-06-10 8:29:55",
     "3":"No","4":"","5":"","6":"","7":"","8":"",
     "9":"","10":"","11":"","12":"I didn't know about this no one in the university informed about this"},
    {"0":"jeMN1ja","1":"eqvKAe0","2":"2026-06-10 8:34:44",
     "3":"No","4":"","5":"","6":"","7":"","8":"",
     "9":"","10":"","11":"","12":"Didn't know"},
    {"0":"laAQPGo","1":"PdkvEoQ","2":"2026-06-10 8:39:42",
     "3":"No","4":"","5":"","6":"","7":"","8":"",
     "9":"","10":"","11":"","12":"not aware about it"},
    {"0":"RW4pX6J","1":"WO1D0DJ","2":"2026-06-10 8:43:33",
     "3":"No","4":"","5":"","6":"","7":"","8":"",
     "9":"","10":"","11":"","12":"Didnt know"},
    {"0":"RW4EKbv","1":"Pdkv0ab","2":"2026-06-10 8:47:18",
     "3":"No","4":"","5":"","6":"","7":"","8":"",
     "9":"","10":"","11":"","12":"No info"},
    {"0":"4ake4Rr","1":"aQvK0p2","2":"2026-06-10 8:52:56",
     "3":"No","4":"","5":"","6":"","7":"","8":"",
     "9":"","10":"","11":"","12":"Nothing"},
]


def main():
    engine = MathEngine(rows, [])
    result = engine.compute_all()
    print("=== compute_all() ===")
    print(json.dumps(result, indent=2, default=str))
    print()
    print("=== get_math_summary_for_llm() ===")
    print(engine.get_math_summary_for_llm())
    print()

    checks = [
        ("total == 18", result["total"] == 18),
        ("yes_count == 6", result["yes_count"] == 6),
        ("no_count == 12", result["no_count"] == 12),
        ("yes_pct == 33.33", result["yes_pct"] == 33.33),
        ("no_pct == 66.67", result["no_pct"] == 66.67),
        ("nps_score == 33.3", result["nps"]["nps_score"] == 33.3),
        ("ease weighted == 4.0", result["ease"]["weighted_score"] == 4.0),
        ("satisfaction weighted == 3.0", result["satisfaction"]["weighted_score"] == 3.0),
        ("impact weighted == 2.83", result["impact"]["weighted_score"] == 2.83),
        ("top_feature == One-on-one counseling on call",
         result["services"]["top_feature"] == "One-on-one counseling on call"),
        ("SES between 3.0 and 4.0",
         3.0 < result["composite"]["SES"] < 4.0),
    ]

    failed = []
    for name, ok in checks:
        if not ok:
            failed.append(name)
            print(f"FAIL: {name}")

    if failed:
        print(f"\n{len(failed)} assertion(s) failed.")
        sys.exit(1)
    print("ALL ASSERTIONS PASSED")


if __name__ == "__main__":
    main()
