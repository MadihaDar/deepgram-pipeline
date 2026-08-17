# Real-Time Voice-to-Structured-Data Pipeline

Live microphone audio → real-time speech-to-text → action-item detection → structured extraction, end to end in under 100ms per chunk.

Built as a portfolio project applying transformer-based classification (from prior research on chatbot conversation evaluation) to a real-time audio setting, using Deepgram's streaming STT API.

## What it does

Speak naturally — a rambling voice memo, a meeting recap, whatever — and the pipeline:
1. Transcribes your speech in real time (Deepgram `nova-2`, streaming)
2. Classifies each finalized transcript chunk as containing an action item or not (fine-tuned DistilBERT)
3. If flagged, extracts structured fields: `task`, `owner`, `deadline`

```json
{"task": "email Sarah about the budget", "owner": "me", "deadline": "Friday"}
```

## Architecture

```
Mic audio
   │
   ▼
Deepgram streaming STT  (nova-2, interim + final results)
   │  (only is_final chunks proceed)
   ▼
Dedup check  (word-overlap similarity, ignores short fragments)
   │
   ▼
DistilBERT detector  (binary: action item? y/n)
   │  (if yes)
   ▼
Pattern-based extractor  (task / owner / deadline via regex)
   │
   ▼
Structured JSON output
```

The detect/extract split is deliberate: detection (does this chunk contain
an action item at all) is a genuinely hard semantic problem, well suited
to a fine-tuned transformer. Extraction of specific fields from a chunk
*already known* to contain a task is comparatively mechanical, so a cheap
rule-based approach was tried first rather than defaulting to something
heavier — and it turned out to be good enough.

## Why DistilBERT

This project extends prior research (*"A Context-Aware and Emotion-Aware
Framework for Chatbot Effectiveness Evaluation"*, ITU, 2025) that fine-tuned
DistilBERT for classifying chatbot conversation effectiveness, beating a
CNN baseline (75% vs. 42% accuracy). Same core technique — fine-tuning a
pre-trained transformer for binary classification — applied here to a new
problem: detecting action items in live transcript chunks instead of
evaluating full conversations after the fact.

## Setup

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install deepgram-sdk sounddevice numpy python-dotenv
pip install transformers "transformers[torch]" scikit-learn
pip install spacy anthropic
python -m spacy download en_core_web_sm
```

Create a `.env` file:
```
DEEPGRAM_API_KEY=your_key_here
ANTHROPIC_API_KEY=your_key_here   # optional — enables the LLM extraction fallback
```

`ANTHROPIC_API_KEY` is optional. Without it, the pipeline still runs fine —
it just falls back to returning the raw sentence on the rare chunks the
pattern-based extractor can't parse, instead of calling an LLM to clean
them up.

## Usage

```bash
# 1. Train the detector (one-time)
python train_detector.py

# 2. Run the full pipeline
python pipeline.py

# 3. (optional) Benchmark against a scripted test
python pipeline.py                # while reading benchmark_script.txt aloud
python analyze_results.py         # after Ctrl+C
```

## Results

**Detector, held-out test set** (85 labeled examples, 70:30 split, including
deliberately adversarial "hard negative" examples like *"I need coffee
before this meeting"* — phrased like a task but isn't one):

| Metric | Score |
|---|---|
| Accuracy | 92.3% |
| Precision | 85.7% |
| Recall | 100% |
| F1 | 92.3% |

**Live end-to-end pipeline**, scripted benchmark (12 spoken sentences, 7
true action items):

| Metric | Score |
|---|---|
| Recall | 100% (7/7 caught) |
| Precision | 87.5% (1 false positive) |
| F1 | ~93% |
| Mean detect latency | 52.7ms |
| Max detect latency | 90.8ms |

The one false positive in the live run — *"I need coffee before this
meeting"* — is the exact hard-negative example from the training set,
and reproduces the same failure pattern seen in the offline evaluation.
That consistency across two separate test conditions (offline text,
live speech) is itself a useful signal: the model has a specific,
identifiable blind spot (task-adjacent phrasing without an actual task)
rather than being randomly unreliable.

## Bugs found and fixed along the way

**Dedup false positives.** Deepgram occasionally emits a short spurious
`is_final` fragment (e.g. a lone `"It"`). An early substring-based dedup
check caused this to silently and incorrectly drop later, unrelated
transcripts that happened to contain those letters as a substring (e.g.
"sub**mit**", "follow-up **it**'s"). Fixed by switching to word-level
overlap comparison with a minimum-length threshold before a transcript
is even considered for dedup.

**Deadline extraction gaps.** The initial extractor only matched deadline
phrases starting with "by" (e.g. "by Friday"), missing the equally common
"before X" construction ("before next Monday"). Fixed by broadening the
regex to cover both.

## Known limitations

- **Named-owner detection depends on subject position.** A named person
  is only picked up as the owner when they're the grammatical subject
  of the sentence ("Sarah should handle it") — not when mentioned some
  other way ("it's Sarah's turn", "ask Sarah about it"). Getting that
  right in general needs deeper semantic role labeling than a
  dependency-parse heuristic can reliably provide.
- **LLM fallback only fires when the pattern approach already failed**,
  so it's rarely exercised — most everyday phrasing has a clear trigger
  phrase the regex catches. This keeps normal-case latency low, but
  means the fallback path itself gets less real-world testing than the
  primary path.
- **Small training set.** 85 examples is enough to prove the concept and
  get a meaningful, non-trivial accuracy number, but a production system
  would need a larger, more diverse dataset — particularly more
  hard-negative examples like the one that still trips up the detector.

## What changed: owner detection and vague-phrasing extraction

Two things originally listed as future extensions are now implemented:

**Named-owner detection (spaCy NER + dependency parsing).** The original
extractor could only distinguish "me" / "you" / "unspecified". It now
detects named owners too ("Sarah should handle the venue booking" ->
owner: "Sarah"), but only when the name is the grammatical *subject* of
the sentence — a dependency-parse check (`dep_ == "nsubj"`) filters out
cases where a name is just mentioned as an object ("I need to email
Sarah about the budget" -> owner: "me", not "Sarah", since Sarah is who
gets emailed, not who owns the task).

A real gap surfaced while testing this: spaCy's small English model
(`en_core_web_sm`) failed to tag "Priya" as a PERSON entity at all, even
in clear subject position — smaller NER models are trained on data
skewed toward Western names. Fixed with a fallback: if NER finds
nothing, any capitalized proper-noun subject is still treated as a
likely name.

**LLM fallback for vague phrasing.** The extractor's known limitation —
"I'll get to it after lunch" being detected correctly but not parsed
into a clean task — is now handled by an optional LLM call (Claude,
via the Anthropic API) that only fires when the cheap regex approach
finds no trigger phrase to work with. This keeps the fallback rare (most
sentences have a clear trigger phrase) while still handling the cases
regex genuinely can't.

## Possible extensions

- Semantic role labeling for owner detection beyond subject-position
  heuristics (e.g. "it's Sarah's turn to handle this")
- Multi-language support (the underlying research this builds on
  specifically called out multilingual generalization as a gap)