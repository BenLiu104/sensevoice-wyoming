"""Wyoming protocol test client for the SenseVoice STT server.

Usage:
  python wyoming_test.py <host> <port> [wav_file] [language]
  (with wav_file: sends the WAV audio as a transcribe request)

Without wav_file: just does the describe/info handshake.
Requires: pip install wyoming soundfile
"""

import asyncio
import base64
import json
import sys

from wyoming.client import AsyncTcpClient
from wyoming.event import Event
from wyoming.info import Describe, Info
from wyoming.asr import Transcribe


async def main(host: str, port: int, wav_path: str | None, language: str):
    client = AsyncTcpClient(host, port)
    await client.connect()
    # Describe handshake
    await client.write_event(Describe().event())
    event = await client.read_event()
    print("=== INFO response ===")
    print(json.dumps(event.data, indent=2, ensure_ascii=False))
    if not Info.is_type(event.type):
        print("!! Expected Info event, got:", event.type)
        await client.disconnect()
        return

    if not wav_path:
        await client.disconnect()
        print("(no audio — handshake only)")
        return

    # Send audio
    import soundfile as sf
    import numpy as np

    data, sr = sf.read(wav_path, dtype="float32", always_2d=True)
    if data.shape[1] > 1:
        data = data.mean(axis=1, keepdims=True)  # mono downmix
    if sr != 16000:
        print(f"!! WAV sample rate {sr}, expected 16000 — resampling not implemented")
        await client.disconnect()
        return
    pcm = (np.clip(data, -1, 1) * 32767).astype("<i2").tobytes()
    print(f"=== Audio: {len(pcm)} bytes ({len(pcm)/32000:.2f}s at 16k) ===")

    from wyoming.audio import AudioStart, AudioChunk, AudioStop

    await client.write_event(
        Transcribe(name="SenseVoiceSmall", language=language).event()
    )
    await client.write_event(
        AudioStart(rate=16000, width=2, channels=1).event()
    )
    chunk_size = 3200  # 100ms
    for i in range(0, len(pcm), chunk_size):
        await client.write_event(
            AudioChunk(rate=16000, width=2, channels=1, audio=pcm[i : i + chunk_size]).event()
        )
    await client.write_event(AudioStop().event())

    print("=== Transcript events ===")
    while True:
        try:
            event = await asyncio.wait_for(client.read_event(), timeout=15)
        except asyncio.TimeoutError:
            print("(timeout waiting for transcript)")
            break
        if event is None:
            break
        print(f"[{event.type}] {json.dumps(event.data, ensure_ascii=False)}")
        if event.type == "transcript":
            break
    await client.disconnect()


if __name__ == "__main__":
    host = sys.argv[1] if len(sys.argv) > 1 else "127.0.0.1"
    port = int(sys.argv[2]) if len(sys.argv) > 2 else 10300
    wav = sys.argv[3] if len(sys.argv) > 3 else None
    language = sys.argv[4] if len(sys.argv) > 4 else "yue"
    asyncio.run(main(host, port, wav, language))
