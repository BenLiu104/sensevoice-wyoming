"""Wyoming STT server for SenseVoice (Cantonese/Chinese/English streaming ASR).

Implements the Wyoming protocol (https://github.com/rhasspy/wyoming) so Home
Assistant's Assist pipeline can use SenseVoice as a local speech-to-text
provider.

Protocol handled:
  - describe / info handshake
  - audio-start / audio-chunk / audio-stop (16kHz 16-bit mono PCM)
  - transcript events (partial + final)

Audio format expected: 16kHz, 16-bit signed little-endian, mono — the same
format the AITyping SenseVoice WS endpoint uses.

Language is selected via SENSEVOICE_LANG env (default: yue).
"""

import argparse
import asyncio
import logging
import os
import time

import numpy as np
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.event import Event
from wyoming.info import Describe, Info, AsrProgram, AsrModel, Attribution
from wyoming.server import AsyncEventHandler, AsyncTcpServer
from wyoming.asr import Transcribe, Transcript

from sense_voice_streaming_asr.model_data import SenseVoiceModel, VadModel
from sense_voice_streaming_asr.sense_voice_streaming_asr import (
    SenseVoiceStreamingASR,
    StreamingASRConfig,
)

_LOGGER = logging.getLogger(__name__)

SUPPORTED_LANGUAGES = ("auto", "en", "ja", "ko", "yue", "zh")
LANGUAGE_MODES = {"force", "request"}
MIN_AUDIO_MS = 200
MIN_AUDIO_BYTES = 16000 * 2 * MIN_AUDIO_MS // 1000

# OpenCC: simplified -> traditional Chinese conversion (optional)
_opencc = None


def get_opencc():
    global _opencc
    if _opencc is None:
        try:
            from opencc import OpenCC

            _opencc = OpenCC("s2t")
            _LOGGER.info("OpenCC converter initialized (s2t)")
        except ImportError:
            _LOGGER.warning("OpenCC not installed, skipping traditional conversion")
            _opencc = None
    return _opencc


# ── Model lifecycle (loaded once, shared across connections) ─────────────────
_model_lock = asyncio.Lock()
_asr_model = None
_vad_model = None


async def get_models():
    """Load SenseVoice + VAD ONNX models once (thread-safe across connections)."""
    global _asr_model, _vad_model
    if _asr_model is None or _vad_model is None:
        async with _model_lock:
            if _asr_model is None or _vad_model is None:
                _LOGGER.info("Loading SenseVoice models...")
                t0 = time.time()
                _asr_model, _vad_model = await asyncio.to_thread(
                    lambda: (SenseVoiceModel(), VadModel())
                )
                _LOGGER.info(f"Models loaded in {time.time() - t0:.2f}s")
    return _asr_model, _vad_model


def normalize_transcript(text: str) -> str:
    cleaned = text.strip()
    cc = get_opencc()
    if cc is not None and cleaned:
        cleaned = cc.convert(cleaned)
    return cleaned


class SenseVoiceEventHandler(AsyncEventHandler):
    """One Wyoming connection = one ASR session."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._processor = None
        self._default_language = (
            os.environ.get("SENSEVOICE_LANG", "yue").strip() or "yue"
        )
        self._language_mode = (
            os.environ.get("SENSEVOICE_LANGUAGE_MODE", "force").strip().lower()
            or "force"
        )
        if self._language_mode not in LANGUAGE_MODES:
            _LOGGER.warning(
                "Unknown SENSEVOICE_LANGUAGE_MODE=%s; using force",
                self._language_mode,
            )
            self._language_mode = "force"
        self._language = self._default_language
        self._audio_buffer = bytearray()
        self._got_audio = False
        self._loop = None
        self._final_parts = []
        self._latest_partial = ""

    async def handle_event(self, event: Event) -> bool:
        if self._loop is None:
            self._loop = asyncio.get_running_loop()
        if Describe.is_type(event.type):
            await self._handle_describe()
            return True

        if Transcribe.is_type(event.type):
            request = Transcribe.from_event(event)
            requested_language = (request.language or "").strip()
            if (
                self._language_mode == "request"
                and requested_language in SUPPORTED_LANGUAGES
            ):
                self._language = requested_language
            else:
                self._language = self._default_language
            _LOGGER.info(
                "transcribe request: model=%s requested_language=%s effective_language=%s mode=%s",
                request.name,
                requested_language or None,
                self._language,
                self._language_mode,
            )
            return True

        if AudioStart.is_type(event.type):
            audio_start = AudioStart.from_event(event)
            self._processor = None
            self._audio_buffer.clear()
            self._got_audio = False
            self._final_parts.clear()
            self._latest_partial = ""
            _LOGGER.info(
                "audio-start: rate=%s width=%s channels=%s",
                audio_start.rate,
                audio_start.width,
                audio_start.channels,
            )
            if audio_start.rate != 16000 or audio_start.width != 2 or audio_start.channels != 1:
                _LOGGER.warning(
                    "Unexpected audio format: rate=%s width=%s channels=%s (expected 16000/2/1)",
                    audio_start.rate,
                    audio_start.width,
                    audio_start.channels,
                )
            return True

        if AudioChunk.is_type(event.type):
            chunk = AudioChunk.from_event(event)
            if chunk.audio:
                self._audio_buffer.extend(chunk.audio)
                self._got_audio = True
            return True

        if AudioStop.is_type(event.type):
            _LOGGER.info("audio-stop (received %d bytes)", len(self._audio_buffer))
            await self._finish_utterance()
            return True

        return True

    async def _handle_describe(self):
        advertised_languages = (
            list(SUPPORTED_LANGUAGES)
            if self._language_mode == "request"
            else sorted({self._default_language, "zh"})
        )
        attribution = Attribution(
            name="FunAudioLLM SenseVoice + nikoseven streaming wrapper",
            url="https://github.com/nikoseven/sense-voice-streaming-asr",
        )
        await self.write_event(
            Info(
                asr=[
                    AsrProgram(
                        name="SenseVoice",
                        attribution=attribution,
                        installed=True,
                        description="SenseVoice streaming STT (CPU)",
                        version="1.0.0",
                        models=[
                            AsrModel(
                                name="SenseVoiceSmall",
                                attribution=attribution,
                                installed=True,
                                description="SenseVoiceSmall streaming ONNX",
                                version="1.0.0",
                                languages=advertised_languages,
                            ),
                        ],
                        supports_transcript_streaming=False,
                        requires_external_vad=True,
                        prefers_auto_gain_enabled=False,
                        prefers_noise_reduction_enabled=False,
                    ),
                ],
            ).event()
        )

    async def _get_processor(self):
        if self._processor is None:
            self._processor = await self._new_processor()
        return self._processor

    async def _new_processor(self):
        asr_model, vad_model = await get_models()

        def _build():
            return SenseVoiceStreamingASR(
                asr_model=asr_model,
                vad_model=vad_model,
                config=StreamingASRConfig(
                    lang=self._language,
                    asr_result_update_interval_ms=250,
                    vad_end_persistence_ms=300,
                ),
            )

        processor = await asyncio.to_thread(_build)
        # Events from the engine are emitted from a worker thread; forward them
        # to the Wyoming socket's event loop.
        processor.set_on_event_callback(self._on_asr_event)
        return processor

    def _on_asr_event(self, event_type, message: str):
        """Called from the ASR worker thread — retain the utterance text."""
        event_name = str(event_type)
        if event_name.endswith("ERROR"):
            _LOGGER.error("SenseVoice inference error: %s", message)
            return
        text = normalize_transcript(message)
        if not text:
            return
        is_final = event_name.endswith("FINAL_RESULT")
        if self._loop is not None:
            self._loop.call_soon_threadsafe(
                self._record_transcript,
                text,
                is_final,
            )

    def _record_transcript(self, text: str, is_final: bool):
        if is_final:
            self._final_parts.append(text)
            self._latest_partial = ""
        else:
            self._latest_partial = text

    @staticmethod
    def _run_whole_utterance(proc, audio: np.ndarray) -> None:
        """Run the pinned streaming engine as ASR on HA's pre-segmented utterance.

        The upstream public API always applies its own start VAD. Home Assistant
        has already delimited this buffer with external VAD before AudioStop, so
        use the pinned engine's ASR path directly to avoid dropping short speech.
        """
        proc._extract_features(audio)
        proc.asr_state.start_speech(0)
        token_ids = proc._run_asr_inference_if_needed(force_run=True)
        if token_ids is not None:
            proc.asr_state.last_ctc_token_ids = token_ids
        proc.finalize_utterance()

    async def _write_final_transcript(self) -> None:
        # Worker-thread callbacks are marshalled to this loop.
        await asyncio.sleep(0.05)
        text = "".join(self._final_parts)
        if self._latest_partial and not text.endswith(self._latest_partial):
            text += self._latest_partial
        text = normalize_transcript(text)
        _LOGGER.info("final transcript: %s", text)
        await self.write_event(Transcript(text=text, language=self._language).event())

    async def _finish_utterance(self):
        if not self._got_audio or len(self._audio_buffer) < MIN_AUDIO_BYTES:
            # Wyoming still requires a transcript response. An empty transcript
            # truthfully reports that no text was recognized without loading ASR.
            # Tiny non-empty buffers cannot form valid model feature windows.
            await self._write_final_transcript()
            return

        try:
            proc = await self._get_processor()
            pcm = np.frombuffer(self._audio_buffer, dtype=np.int16)
            audio = (pcm.astype(np.float32) / 32768.0).astype(np.float32)
            await asyncio.to_thread(self._run_whole_utterance, proc, audio)
            await self._write_final_transcript()
        except Exception:
            _LOGGER.exception("Error finalizing utterance")
            # Do not leave Home Assistant waiting indefinitely after an engine
            # error, and never fabricate command text.
            await self._write_final_transcript()


async def main():
    parser = argparse.ArgumentParser(description="Wyoming STT server for SenseVoice")
    parser.add_argument("--host", default="0.0.0.0", help="Bind host")
    parser.add_argument("--port", type=int, default=10300, help="Bind port (Wyoming default)")
    parser.add_argument("--lang", default=None, help="ASR language override (default: SENSEVOICE_LANG or yue)")
    parser.add_argument("--preload", action="store_true", help="Preload models at startup")
    args = parser.parse_args()

    if args.lang:
        os.environ["SENSEVOICE_LANG"] = args.lang

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        force=True,
    )

    if args.preload:
        _LOGGER.info("Preloading models...")
        await get_models()

    _LOGGER.info("Starting Wyoming SenseVoice STT server on %s:%s", args.host, args.port)
    server = AsyncTcpServer(host=args.host, port=args.port)
    await server.run(SenseVoiceEventHandler)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
