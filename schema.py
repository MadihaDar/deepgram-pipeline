"""
Output schema for the action-item extraction stage.

Each detected action item is represented as a dict with exactly these
three fields. Keeping the schema small on purpose: easier to label,
easier to evaluate, and it maps directly onto what a real "voice memo
-> tasks" product would need at a minimum.
"""

ACTION_ITEM_SCHEMA = {
    "task": str,       # required — what needs to be done, e.g. "email Sarah about the budget"
    "owner": str,       # "me", "you", a named person (via NER), or "unspecified"
    "deadline": str,    # e.g. "Friday", "next week", or None if not stated
    "used_llm_fallback": bool,  # True if the pattern-based extractor couldn't isolate
                                # the task and an LLM call was used instead
}

EXAMPLE_OUTPUT = [
    {"task": "email Sarah about the budget", "owner": "me", "deadline": "Friday", "used_llm_fallback": False},
    {"task": "book the venue", "owner": "unspecified", "deadline": None, "used_llm_fallback": False},
]