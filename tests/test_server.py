"""Model-free contract tests for the Wyoming SenseVoice bridge."""

from __future__ import annotations

import importlib
import sys
import types
from enum import Enum
from typing import Any

import pytest
from wyoming.asr import Transcribe, Transcript
from wyoming.info import Info


@pytest.fixture
def server_module(monkeypatch: pytest.MonkeyPatch):
    """Import server without importing or constructing the ONNX ASR runtime."""
    package = types.ModuleType("sense_voice_streaming_asr")
    package.__path__ = []  # type: ignore[attr-defined]

    model_data = types.ModuleType("sense_voice_streaming_asr.model_data")
    model_data.SenseVoiceModel = type("SenseVoiceModel", (), {})
    model_data.VadModel = type("VadModel", (), {})

    runtime = types.ModuleType(
        "sense_voice_streaming_asr.sense_voice_streaming_asr"
    )
    runtime.SenseVoiceStreamingASR = type("SenseVoiceStreamingASR", (), {})
    runtime.StreamingASRConfig = type("StreamingASRConfig", (), {})

    monkeypatch.setitem(sys.modules, "sense_voice_streaming_asr", package)
    monkeypatch.setitem(
        sys.modules, "sense_voice_streaming_asr.model_data", model_data
    )
    monkeypatch.setitem(
        sys.modules,
        "sense_voice_streaming_asr.sense_voice_streaming_asr",
        runtime,
    )
    sys.modules.pop("server", None)
    module = importlib.import_module("server")
    monkeypatch.setattr(module, "get_opencc", lambda: None)
    return module


def make_handler(
    module: Any, language: str = "yue", language_mode: str = "force"
):
    """Create a handler without a network reader/writer."""
    handler = object.__new__(module.SenseVoiceEventHandler)
    handler._processor = None
    handler._default_language = language
    handler._language_mode = language_mode
    handler._language = language
    handler._audio_buffer = bytearray()
    handler._got_audio = False
    handler._loop = None
    handler._final_parts = []
    handler._latest_partial = ""
    return handler


@pytest.mark.asyncio
async def test_describe_returns_installed_sensevoice_metadata(server_module):
    handler = make_handler(server_module, language="yue")
    written = []

    async def capture(event):
        written.append(event)

    handler.write_event = capture
    await handler._handle_describe()

    assert len(written) == 1
    assert Info.is_type(written[0].type)
    info = Info.from_event(written[0])
    program = info.asr[0]
    model = program.models[0]
    assert program.name == "SenseVoice"
    assert program.installed is True
    assert program.supports_transcript_streaming is False
    assert program.requires_external_vad is True
    assert model.name == "SenseVoiceSmall"
    assert model.installed is True
    # Keep the provider selectable in a Home Assistant zh pipeline while force
    # mode still decodes with the configured yue language token.
    assert model.languages == ["yue", "zh"]


@pytest.mark.asyncio
async def test_force_mode_ignores_ha_pipeline_language(server_module):
    handler = make_handler(server_module, language="yue")

    await handler.handle_event(
        Transcribe(name="SenseVoiceSmall", language="zh").event()
    )
    assert handler._language == "yue"


@pytest.mark.asyncio
async def test_request_mode_applies_only_supported_language(server_module):
    handler = make_handler(server_module, language="yue", language_mode="request")

    await handler.handle_event(
        Transcribe(name="SenseVoiceSmall", language="zh").event()
    )
    assert handler._language == "zh"

    await handler.handle_event(Transcribe(language="not-supported").event())
    assert handler._language == "yue"

    handler._language = "en"
    await handler.handle_event(Transcribe(language=None).event())
    assert handler._language == "yue"


@pytest.mark.asyncio
async def test_request_mode_describe_advertises_request_languages(server_module):
    handler = make_handler(server_module, language="yue", language_mode="request")
    written = []

    async def capture(event):
        written.append(event)

    handler.write_event = capture
    await handler._handle_describe()

    model = Info.from_event(written[0]).asr[0].models[0]
    assert model.languages == ["auto", "en", "ja", "ko", "yue", "zh"]


class FakeProcessor:
    def __init__(self, handler):
        self.handler = handler
        self.finalized = False

    def finalize_utterance(self):
        self.finalized = True
        self.handler._record_transcript("屋企", is_final=True)


class WholeUtteranceProcessor:
    """Fake the pinned engine internals used for pre-segmented audio."""

    class State:
        def __init__(self):
            self.start_frame_idx = None
            self.last_ctc_token_ids = []

        def start_speech(self, frame_idx):
            self.start_frame_idx = frame_idx

    def __init__(self, handler, result="開燈"):
        self.handler = handler
        self.result = result
        self.asr_state = self.State()
        self.extracted = []
        self.forced = False

    def _extract_features(self, audio):
        self.extracted.append(audio)

    def _run_asr_inference_if_needed(self, force_run=False):
        self.forced = force_run
        return [1, 2, 3]

    def finalize_utterance(self):
        if self.result:
            self.handler._record_transcript(self.result, is_final=True)


@pytest.mark.asyncio
async def test_final_transcript_accumulates_final_parts(server_module):
    handler = make_handler(server_module)
    handler._record_transcript("今日天氣", is_final=True)
    handler._record_transcript("好好", is_final=True)
    handler._record_transcript("，我想出去", is_final=False)
    processor = FakeProcessor(handler)
    written = []

    async def fake_get_processor():
        return processor

    async def capture(event):
        written.append(event)

    handler._get_processor = fake_get_processor
    handler.write_event = capture
    await handler._finish_utterance()

    assert processor.finalized is False
    assert len(written) == 1
    transcript = Transcript.from_event(written[0])
    assert transcript.text == "今日天氣好好，我想出去"
    assert transcript.language == "yue"


@pytest.mark.asyncio
async def test_short_presegmented_audio_runs_whole_utterance_asr(server_module):
    handler = make_handler(server_module)
    handler._audio_buffer.extend((1000).to_bytes(2, "little", signed=True) * 3200)
    handler._got_audio = True
    processor = WholeUtteranceProcessor(handler)
    written = []

    async def fake_get_processor():
        return processor

    async def capture(event):
        written.append(event)

    handler._get_processor = fake_get_processor
    handler.write_event = capture
    await handler._finish_utterance()

    assert processor.asr_state.start_frame_idx == 0
    assert len(processor.extracted) == 1
    assert processor.forced is True
    transcript = Transcript.from_event(written[0])
    assert transcript.text == "開燈"


@pytest.mark.asyncio
async def test_empty_audio_returns_empty_transcript_without_loading_engine(server_module):
    handler = make_handler(server_module)
    written = []

    async def fail_get_processor():
        pytest.fail("empty audio must not load the engine")

    async def capture(event):
        written.append(event)

    handler._get_processor = fail_get_processor
    handler.write_event = capture
    await handler._finish_utterance()

    transcript = Transcript.from_event(written[0])
    assert transcript.text == ""
    assert transcript.language == "yue"


@pytest.mark.asyncio
async def test_final_transcript_uses_partial_when_no_final_result(server_module):
    handler = make_handler(server_module)
    handler._record_transcript("未完草稿", is_final=False)
    written = []

    class NoResultProcessor:
        def finalize_utterance(self):
            pass

    async def fake_get_processor():
        return NoResultProcessor()

    async def capture(event):
        written.append(event)

    handler._get_processor = fake_get_processor
    handler.write_event = capture
    await handler._finish_utterance()

    transcript = Transcript.from_event(written[0])
    assert transcript.text == "未完草稿"


def test_callback_records_final_and_partial_results(server_module):
    class EventType(Enum):
        PARTIAL_RESULT = 1
        FINAL_RESULT = 2

    class ImmediateLoop:
        @staticmethod
        def call_soon_threadsafe(callback, *args):
            callback(*args)

    handler = make_handler(server_module)
    handler._loop = ImmediateLoop()

    handler._on_asr_event(EventType.PARTIAL_RESULT, " 草稿 ")
    assert handler._latest_partial == "草稿"
    assert handler._final_parts == []

    handler._on_asr_event(EventType.FINAL_RESULT, " 完成 ")
    assert handler._latest_partial == ""
    assert handler._final_parts == ["完成"]


def test_error_callback_never_becomes_transcript(server_module):
    class EventType(Enum):
        ERROR = 1

    class ImmediateLoop:
        @staticmethod
        def call_soon_threadsafe(callback, *args):
            callback(*args)

    handler = make_handler(server_module)
    handler._loop = ImmediateLoop()
    handler._on_asr_event(EventType.ERROR, "window shape cannot be larger")

    assert handler._latest_partial == ""
    assert handler._final_parts == []


@pytest.mark.asyncio
@pytest.mark.parametrize("duration_ms", [1, 10, 40, 100, 199])
async def test_tiny_nonempty_audio_returns_empty_without_loading_engine(
    server_module, duration_ms
):
    handler = make_handler(server_module)
    handler._audio_buffer.extend(b"\0\0" * (16 * duration_ms))
    handler._got_audio = True
    written = []

    async def fail_get_processor():
        pytest.fail("tiny audio must not load the engine")

    async def capture(event):
        written.append(event)

    handler._get_processor = fail_get_processor
    handler.write_event = capture
    await handler._finish_utterance()

    transcript = Transcript.from_event(written[0])
    assert transcript.text == ""
    assert transcript.language == "yue"
