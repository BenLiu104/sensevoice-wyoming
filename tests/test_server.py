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


def make_handler(module: Any, language: str = "yue"):
    """Create a handler without a network reader/writer."""
    handler = object.__new__(module.SenseVoiceEventHandler)
    handler._processor = None
    handler._default_language = language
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
    assert {"yue", "zh", "en"}.issubset(model.languages)


@pytest.mark.asyncio
async def test_transcribe_request_applies_only_supported_language(server_module):
    handler = make_handler(server_module, language="yue")

    await handler.handle_event(
        Transcribe(name="SenseVoiceSmall", language="zh").event()
    )
    assert handler._language == "zh"

    await handler.handle_event(Transcribe(language="not-supported").event())
    assert handler._language == "yue"

    handler._language = "en"
    await handler.handle_event(Transcribe(language=None).event())
    assert handler._language == "yue"


class FakeProcessor:
    def __init__(self, handler):
        self.handler = handler
        self.finalized = False

    def finalize_utterance(self):
        self.finalized = True
        self.handler._record_transcript("屋企", is_final=True)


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

    assert processor.finalized is True
    assert len(written) == 1
    transcript = Transcript.from_event(written[0])
    assert transcript.text == "今日天氣好好屋企"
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
