"""
Stage 1: Live microphone -> Deepgram streaming STT -> printed transcripts.

This is the foundation of the voice-to-structured-data pipeline.
Run this first to confirm streaming works end to end before adding
the classification layer on top.
"""

import os
import asyncio
import sounddevice as sd
import numpy as np
from dotenv import load_dotenv
from deepgram import (
    DeepgramClient,
    DeepgramClientOptions,
    LiveTranscriptionEvents,
    LiveOptions,
)

load_dotenv()

API_KEY = os.getenv("DEEPGRAM_API_KEY")
if not API_KEY:
    raise RuntimeError("Set DEEPGRAM_API_KEY in your .env file")

SAMPLE_RATE = 16000
CHANNELS = 1
BLOCK_SIZE = 8000  # ~0.5s of audio per block at 16kHz


async def main():
    config = DeepgramClientOptions(options={"keepalive": "true"})
    deepgram = DeepgramClient(API_KEY, config)

    dg_connection = deepgram.listen.asyncwebsocket.v("1")

    async def on_message(self, result, **kwargs):
        transcript = result.channel.alternatives[0].transcript
        if transcript.strip():
            marker = "(final)" if result.is_final else "(partial)"
            print(f"{marker} {transcript}")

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
        interim_results=True,   # gives us partial transcripts, useful for latency measurement later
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
        asyncio.run_coroutine_threadsafe(
            dg_connection.send(audio_bytes), loop
        )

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