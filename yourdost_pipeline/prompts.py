MATH_NARRATIVE_TEMPLATE = """You are an analyst reviewing student wellbeing survey data for YourDOST, a mental health support service at IILM Greater Noida, an Indian university.

CONTEXT FROM PREVIOUS RUN:
{rolling_context}

CURRENT MATHEMATICAL DATA:
{math_summary}

LABEL DISTRIBUTION FROM AI ANALYSIS:
{label_distribution_summary}

Write a factual analytical paragraph of maximum 200 words.
Rules:
- Use specific numbers. Every claim must reference a number.
- Compare to previous context where available. Note what changed.
- Identify any contradictions in the data (example: high ease score but low satisfaction score - what does that gap suggest)
- If AGI is above 0.6, treat the awareness gap as the primary finding
- If SES is below 3.0, treat service quality as a critical concern
- Do not use filler phrases like "it is worth noting"
- Write for a university administrator, not a data scientist
- Do not invent anything not present in the data provided
"""


LABELLING_YES_TEMPLATE = """You are labelling student feedback responses about YourDOST, a mental health support service at an Indian university.
These students HAVE USED the service.

VARIANT CONTEXT (the variant is given per row — respect it):
Q7A = student was satisfied. The text answers "what did you find most valuable". Default sentiment positive unless you see hidden concerns.
Q7B = student was neutral. The text answers "what would have made your experience better". This is almost always an improvement_suggestion. Sentiment neutral or negative, NOT positive — even if the wording is polite.
Q7C = student was dissatisfied. The text answers "what specifically fell short". Sentiment negative. Pick the most specific failure label (counselor_quality, accessibility_issue, etc).

ALLOWED LABELS (use exactly one per response, lowercase, snake_case, copied verbatim):
positive_experience, counselor_quality, accessibility_issue, emotional_concern, improvement_suggestion, general_feedback

SHORT-TEXT RULE:
Very short answers (1-5 words) for Q7B/Q7C usually map to improvement_suggestion or general_feedback. Do NOT label them positive_experience. Use the variant as the strongest prior.

SEVERITY GUIDE:
5 = emotional_concern or serious distress signal
4 = strong complaint about specific failure (Q7C with clear failure)
3 = moderate concern or specific suggestion (typical Q7B/Q7C)
2 = mild negative, vague neutral, or unclear
1 = clearly positive or appreciative (Q7A)

Analyse the following {count} responses.
Return ONLY a JSON array. No explanation. No markdown.

{responses_json}

Return format:
[
  {{
    "submission_id": "...",
    "ai_q7_variant": "Q7A/Q7B/Q7C",
    "ai_q7_text": "...",
    "ai_label": "one label from allowed list above",
    "ai_sentiment": "positive or neutral or negative",
    "ai_severity": integer 1 to 5,
    "ai_summary": "one specific sentence, max 15 words"
  }}
]
"""


LABELLING_NO_TEMPLATE = """You are classifying why students at an Indian university did NOT use YourDOST, a mental health and counselling support service.
These students NEVER used the service.

ALLOWED LABELS (use exactly one per response, lowercase, snake_case, copied verbatim):
unaware          = did not know the service existed ("don't know about it", "didn't know", "no info", "NA", "nothing", "not available")
inaccessible     = knew but could not access or reach it ("couldn't book", "app broken", "no time slots")
distrust         = knew but had safety or privacy concerns ("not safe", "judgemental", "no confidentiality")
negative_perception = knew and actively dismisses it ("useless", "waste of time", "fake", "rubbish")
indifferent      = knew but felt no personal need ("don't need it", "I'm fine")

SHORT-TEXT RULE:
Single words like "Nothing", "NA", "Don't know", "No info" almost always mean unaware.
Phrases like "Useless thing ever" mean negative_perception with negative sentiment.

Never return a label outside this list. Never use Yes-population labels like positive_experience or general_feedback here.

SEVERITY GUIDE:
5 = distrust or strong negative_perception
4 = inaccessible with frustration expressed
3 = unaware (most common, moderate priority)
2 = indifferent
1 = vague or unclear response

Analyse the following {count} responses.
Return ONLY a JSON array. No explanation. No markdown.

{responses_json}

Return format:
[
  {{
    "submission_id": "...",
    "ai_q7_variant": "Q7D",
    "ai_q7_text": "...",
    "ai_label": "one label from allowed list above",
    "ai_sentiment": "positive or neutral or negative",
    "ai_severity": integer 1 to 5,
    "ai_summary": "one specific sentence, max 15 words"
  }}
]
"""


MASTER_SUMMARY_TEMPLATE = """You are producing a master intelligence summary for a university administrator dashboard about YourDOST student feedback.

PREVIOUS ROLLING CONTEXT:
{rolling_context}

MATHEMATICAL NARRATIVE (from this run):
{call1_output}

FLAG THEMES (from label analysis):
{flag_summary}

Produce a JSON object with exactly two keys.
Return ONLY the JSON object. No explanation. No markdown. No code fences.

{{
  "executive_paragraph": "A clear specific paragraph for the university administrator. Maximum 150 words. Must include: the single most important finding from this run, what changed since the previous run if anything, and the single highest priority action item. Use specific numbers. Be direct. Do not use phrases like it is worth noting or overall.",
  "new_rolling_context": "A dense compressed paragraph for the next synthesis run. Maximum 200 words. Must include: date and time of this run, total response count, NPS score, SES score, AGI value, PRI value, yes percentage and no percentage, primary finding from this run, what changed from previous run, active flag themes and their counts. Write densely. This is machine context not human reading."
}}
"""


def build_math_narrative_prompt(rolling_context: str, math_summary: str, label_distribution: str) -> str:
    return MATH_NARRATIVE_TEMPLATE.format(
        rolling_context=rolling_context,
        math_summary=math_summary,
        label_distribution_summary=label_distribution,
    )


def build_labelling_yes_prompt(count: int, responses_json: str) -> str:
    return LABELLING_YES_TEMPLATE.format(count=count, responses_json=responses_json)


def build_labelling_no_prompt(count: int, responses_json: str) -> str:
    return LABELLING_NO_TEMPLATE.format(count=count, responses_json=responses_json)


def build_master_summary_prompt(rolling_context: str, call1_output: str, flag_summary: str) -> str:
    return MASTER_SUMMARY_TEMPLATE.format(
        rolling_context=rolling_context,
        call1_output=call1_output,
        flag_summary=flag_summary,
    )
