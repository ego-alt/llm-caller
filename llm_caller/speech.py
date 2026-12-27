"""The home's speech models: words from a recording, and text read out, from the mini's Speech server.

Configured by environment, read on every call:

    SPEECH_BASE_URL  the server, e.g. http://100.121.233.21:8001
    SPEECH_API_KEY   its key: Splash's, so LLM_API_KEY is used when this isn't set

    from llm_caller import speech
    text = speech.transcribe(Path("memo.m4a").read_bytes(), "memo.m4a")
    audio = speech.speak("Hello there.", format="mp4")

Failures raise the same LLMError and Unreachable as the model calls: Unreachable when the server gave
no answer (off, in lab mode, timed out, 5xx), worth trying again later.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
import uuid

from . import LLMError, Unreachable

TIMEOUT = 300.0


def base_url() -> str:
    return os.getenv("SPEECH_BASE_URL", "").rstrip("/")


def enabled() -> bool:
    return bool(base_url() and _key())


def _key() -> str:
    return os.getenv("SPEECH_API_KEY") or os.getenv("LLM_API_KEY", "")


def _call(path: str, body: bytes, content_type: str, timeout: float) -> bytes:
    if not enabled():
        raise LLMError("SPEECH_BASE_URL or its key is not set")
    request = urllib.request.Request(base_url() + path, data=body, method="POST",
                                     headers={"Authorization": f"Bearer {_key()}", "Content-Type": content_type})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as answer:
            return answer.read()
    except urllib.error.HTTPError as e:
        try:
            why = json.loads(e.read())["error"]["message"]
        except (ValueError, KeyError, TypeError):
            why = e.reason
        raise (Unreachable if e.code >= 500 else LLMError)(f"{e.code}: {why}") from e
    except (urllib.error.URLError, OSError) as e:
        raise Unreachable(f"{base_url()} isn't answering: {e}") from e


def transcribe(audio: bytes, filename: str = "audio.wav", timeout: float = TIMEOUT) -> str:
    """The words in a recording: WAV, m4a, mp3 or anything else macOS reads."""
    boundary = uuid.uuid4().hex
    body = (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\n'
            f"Content-Type: application/octet-stream\r\n\r\n").encode() + audio + f"\r\n--{boundary}--\r\n".encode()
    answer = _call("/v1/audio/transcriptions", body, f"multipart/form-data; boundary={boundary}", timeout)
    return json.loads(answer)["text"]


def speak(text: str, voice: str = "", format: str = "wav", timeout: float = TIMEOUT) -> bytes:
    """The text read out, as WAV or as Opus in an MP4. Empty text only gets the voice ready."""
    asked = {"input": text, "response_format": format} | ({"voice": voice} if voice else {})
    return _call("/v1/audio/speech", json.dumps(asked).encode(), "application/json", timeout)
