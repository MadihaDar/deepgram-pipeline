"""
Stage 2c: The full pipeline, wired end to end.

Live mic -> Deepgram streaming STT -> (on each final transcript chunk)
-> DistilBERT detector (is this an action item?) -> if yes, extractor
-> printed as structured JSON.

This is the actual deliverable: point your mic at a rambling voice
memo and watch structured action items appear in real time.
"""

import os
import json
import time
import asyncio
from datetime import datetime, timezone
import sounddevice as sd
import numpy as np
import torch
from dotenv import load_dotenv
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
from deepgram import (
    DeepgramClient,
    DeepgramClientOptions,
    LiveTranscriptionEvents,
    LiveOptions,
)

from extractor import extract_action_item

load_dotenv()

API_KEY = os.getenv("DEEPGRAM_API_KEY")
if not API_KEY:
    raise RuntimeError("Set DEEPGRAM_API_KEY in your .env file")

SAMPLE_RATE = 16000
CHANNELS = 1
BLOCK_SIZE = 8000
DETECTOR_PATH = "./action_item_detector"
LOG_PATH = "./benchmark_log.jsonl"


def log_result(transcript, flagged, confidence, latency_ms, extracted=None):
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "transcript": transcript,
        "flagged": flagged,
        "confidence": confidence,
        "detect_latency_ms": latency_ms,
        "extracted": extracted,
    }
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")

print("Loading action-item detector...")
tokenizer = DistilBertTokenizerFast.from_pretrained(DETECTOR_PATH)
model = DistilBertForSequenceClassification.from_pretrained(DETECTOR_PATH)
model.eval()

# Deepgram can emit `is_final=True` more than once for overlapping content
# as it revises an utterance (observed directly during testing: a second
# "final" chunk was a near-duplicate of the previous one). We track a
# small rolling window of recently processed transcripts and skip a new
# chunk if it's a near-duplicate of one we already handled.
# Deepgram can emit `is_final=True` more than once for overlapping content
# as it revises an utterance, and can also emit short spurious fragments
# (e.g. a lone "It"). The original substring-based dedup check had a real
# bug: a short fragment like "It" would match as a substring inside
# unrelated words (e.g. "subMIT", "IT's"), silently and incorrectly
# dropping genuine, distinct action items. Fixed by (a) ignoring very
# short fragments entirely — they're almost always STT noise, not real
# content — and (b) comparing whole words, not raw substrings.
_recent_transcripts = []
_RECENT_WINDOW = 5
_MIN_WORDS_FOR_DEDUP = 3


def _words(text):
    return set(text.lower().strip(" .,!?").split())


def is_duplicate(transcript):
    words = _words(transcript)
    if len(words) < _MIN_WORDS_FOR_DEDUP:
        return False  # too short to meaningfully dedup; let it through
    for seen in _recent_transcripts:
        overlap = len(words & seen) / len(words | seen)
        if overlap > 0.7:  # most words shared = treat as a duplicate/revision
            return True
    return False


def remember(transcript):
    words = _words(transcript)
    if len(words) < _MIN_WORDS_FOR_DEDUP:
        return  # don't pollute the window with short fragments
    _recent_transcripts.append(words)
    if len(_recent_transcripts) > _RECENT_WINDOW:
        _recent_transcripts.pop(0)


def is_action_item(text):
    """Returns (is_action_item: bool, confidence: float)."""
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=64)
    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0]
    predicted = int(torch.argmax(probs))
    confidence = float(probs[predicted])
    return predicted == 1, confidence


async def main():
    config = DeepgramClientOptions(options={"keepalive": "true"})
    deepgram = DeepgramClient(API_KEY, config)
    dg_connection = deepgram.listen.asyncwebsocket.v("1")

    async def on_message(self, result, **kwargs):
        # speech_final only fires once per utterance (on a real pause),
        # unlike is_final which can fire multiple overlapping times as
        # Deepgram revises segment boundaries mid-utterance.
        if not getattr(result, "speech_final", False):
            return

        transcript = result.channel.alternatives[0].transcript.strip()
        if not transcript:
            return

        if is_duplicate(transcript):
            print(f"[dedup] skipped near-duplicate: {transcript!r}")
            return
        remember(transcript)

        t0 = time.time()
        flagged, confidence = is_action_item(transcript)
        latency_ms = (time.time() - t0) * 1000

        if flagged:
            item = extract_action_item(transcript)
            print(f"\n[ACTION ITEM] (confidence={confidence:.2f}, detect_latency={latency_ms:.1f}ms)")
            print(f"  transcript: {transcript!r}")
            print(f"  extracted:  {json.dumps(item)}")
            log_result(transcript, True, confidence, latency_ms, item)
        else:
            print(f"[skip] {transcript!r} (confidence={confidence:.2f})")
            log_result(transcript, False, confidence, latency_ms)

    async def on_error(self, error, **kwargs):
        print(f"Error: {error}")

    dg_connection.on(LiveTranscriptionEvents.Transcript, on_message)
    dg_connection.on(LiveTranscriptionEvents.Error, on_error)

    options = LiveOptions(
        model="nova-2",
        language="en-US",
        encoding="linear16",
        sample_rate=SAMPLE_RATE,
        channels=CHANNELS,
        interim_results=True,
        smart_format=True,
    )

    if not await dg_connection.start(options):
        print("Failed to connect to Deepgram")
        return

    print("Connected. Speak into your mic (Ctrl+C to stop)...\n")

    loop = asyncio.get_event_loop()

    def audio_callback(indata, frames, time_info, status):
        if status:
            print(status)
        audio_bytes = (indata * 32767).astype(np.int16).tobytes()
        asyncio.run_coroutine_threadsafe(dg_connection.send(audio_bytes), loop)

    stream = sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        blocksize=BLOCK_SIZE,
        dtype="float32",
        callback=audio_callback,
    )

    with stream:
        try:
            while True:
                await asyncio.sleep(0.1)
        except KeyboardInterrupt:
            pass

    await dg_connection.finish()
    print("\nConnection closed.")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass