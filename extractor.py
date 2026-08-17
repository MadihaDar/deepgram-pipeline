"""
Stage 2b: Extract structured fields (task, owner, deadline) from a
transcript chunk that the detector has already flagged as containing
an action item.

Deliberately starts simple: regex/keyword-based extraction. This is
cheap, fast, fully explainable (no black box), and good enough for a
first pass. It's also worth being able to say in your writeup that you
tried the simple approach first and measured where it breaks, rather
than reaching for an LLM by default.
"""

import os
import re
import spacy
from dotenv import load_dotenv

load_dotenv()

_nlp = spacy.load("en_core_web_sm")

DEADLINE_PATTERNS = [
    r"\b(by|before) (next )?(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
    r"\b(by|before) (the )?end of (the )?(day|week|month)\b",
    r"\b(today|tonight|tomorrow)\b",
    r"\bnext week\b",
    r"\bthis (week|weekend)\b",
    r"\bbefore (the )?(meeting|deadline)\b",
]

OWNER_PATTERNS = [
    (r"\bi'?ll\b", "me"),
    (r"\bi need to\b", "me"),
    (r"\bi have to\b", "me"),
    (r"\bi should\b", "me"),
    (r"\bcan you\b", "you"),
    (r"\byou need to\b", "you"),
    (r"\byou should\b", "you"),
]

# Phrases that introduce the task itself — used to trim the sentence
# down to the action, stripping the owner/deadline framing around it.
TASK_TRIGGERS = [
    "need to", "needs to", "have to", "has to", "should", "gotta", "got to",
    "can you", "let's", "lets", "remind me to", "make sure to",
    "we need", "someone should", "someone's gotta",
]


def extract_deadline(text):
    lower = text.lower()
    for pattern in DEADLINE_PATTERNS:
        match = re.search(pattern, lower)
        if match:
            return match.group(0)
    return None


def _named_owner_via_ner(text):
    """
    Find a likely person name that is the grammatical SUBJECT of the
    sentence (dep_ == 'nsubj') rather than just mentioned as an object —
    e.g. "Sarah should handle it" -> Sarah is the owner, but "email
    Sarah about the budget" -> Sarah is just who the task involves, not
    who owns it.

    Two passes: spaCy's PERSON entity tag first (most reliable), then a
    fallback for names it misses — spaCy's small model is trained on
    data skewed toward Western names and can miss others (e.g. "Priya"
    went untagged in testing, even as a clear sentence subject). The
    fallback treats any capitalized proper-noun subject as a likely
    name, which is less precise but catches real gaps in the NER model.
    """
    doc = _nlp(text)
    for ent in doc.ents:
        if ent.label_ == "PERSON" and ent.root.dep_ in ("nsubj", "nsubjpass"):
            return ent.text
    for tok in doc:
        if tok.dep_ == "nsubj" and tok.pos_ == "PROPN" and tok.text[0].isupper():
            return tok.text
    return None


def extract_owner(text):
    lower = text.lower()
    # 1. Explicit pronoun cues are the most reliable signal, check first
    for pattern, owner in OWNER_PATTERNS:
        if re.search(pattern, lower):
            return owner
    # 2. No pronoun cue — look for a named person acting as the subject
    named = _named_owner_via_ner(text)
    if named:
        return named
    # 3. Nothing found
    return "unspecified"


def extract_task(text):
    """Returns (task, used_fallback: bool)."""
    lower = text.lower()
    for trigger in sorted(TASK_TRIGGERS, key=len, reverse=True):
        idx = lower.find(trigger)
        if idx != -1:
            remainder = text[idx + len(trigger):].strip(" .,!?")
            if remainder:
                return remainder, False
    # No trigger phrase found — the pattern approach can't isolate a
    # discrete task here (e.g. "I'll get to it after lunch"). Try the
    # LLM fallback before giving up and returning the whole sentence.
    llm_task = _llm_extract_task(text)
    if llm_task:
        return llm_task, True
    return text.strip(" .,!?"), False


def _llm_extract_task(text):
    """
    Fallback for vague phrasing the regex approach can't parse.
    Only called when the cheap approach already failed — this keeps
    the LLM call rare and the pipeline's normal-case latency low.
    Requires ANTHROPIC_API_KEY in the environment; returns None
    (silently) if it's not set, so the pipeline still works without it.
    """
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        return None
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=api_key)
        response = client.messages.create(
            model="claude-sonnet-5",
            max_tokens=60,
            messages=[{
                "role": "user",
                "content": (
                    "Extract just the core task from this sentence, as a short "
                    "imperative phrase (e.g. 'send the report', not a full "
                    "sentence). Reply with ONLY the task phrase, nothing else.\n\n"
                    f"Sentence: {text}"
                ),
            }],
        )
        task = response.content[0].text.strip()
        return task if task else None
    except Exception as e:
        print(f"[extractor] LLM fallback failed, using raw sentence: {e}")
        return None


def extract_action_item(text):
    task, used_llm_fallback = extract_task(text)
    return {
        "task": task,
        "owner": extract_owner(text),
        "deadline": extract_deadline(text),
        "used_llm_fallback": used_llm_fallback,
    }


if __name__ == "__main__":
    test_sentences = [
        "I need to email Sarah about the budget by Friday",
        "Don't forget we still need to book the venue",
        "Can you send over the report before the meeting tomorrow",
        "I'll get to it after lunch",
        "Someone should follow up with the vendor this week",
        "Sarah should handle the venue booking",
        "John needs to call back the client by Thursday",
    ]
    for s in test_sentences:
        print(f"{s!r}\n  -> {extract_action_item(s)}\n")