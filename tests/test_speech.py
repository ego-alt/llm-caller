"""The speech client against a small local stand-in for the Speech server."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from llm_caller import LLMError, Unreachable, speech


class Stand(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        self.server.seen.append((self.path, self.headers, body))
        if self.headers["Authorization"] != "Bearer k":
            return self._send(401, b'{"error": {"message": "a key is needed"}}')
        if b"lab" in body:
            return self._send(503, b'{"error": {"message": "lab mode is on"}}')
        if self.path.endswith("transcriptions"):
            return self._send(200, json.dumps({"text": "你好 hello"}).encode())
        return self._send(200, b"AUDIO")

    def _send(self, status, body):
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def server(monkeypatch):
    stand = HTTPServer(("127.0.0.1", 0), Stand)
    stand.seen = []
    threading.Thread(target=stand.serve_forever, daemon=True).start()
    monkeypatch.setenv("SPEECH_BASE_URL", f"http://127.0.0.1:{stand.server_port}/")
    monkeypatch.delenv("SPEECH_API_KEY", raising=False)
    monkeypatch.setenv("LLM_API_KEY", "k")
    yield stand
    stand.shutdown()


def test_a_recording_is_sent_as_a_file_and_its_words_come_back(server):
    assert speech.transcribe(b"RIFF....", "memo.m4a") == "你好 hello"
    path, headers, body = server.seen[-1]
    assert path == "/v1/audio/transcriptions" and headers["Content-Type"].startswith("multipart/form-data")
    assert b'name="file"; filename="memo.m4a"' in body and b"RIFF...." in body


def test_text_comes_back_as_audio(server):
    assert speech.speak("Hello there.", format="mp4") == b"AUDIO"
    assert json.loads(server.seen[-1][2]) == {"input": "Hello there.", "response_format": "mp4"}
    speech.speak("hi", voice="bf_emma")
    assert json.loads(server.seen[-1][2])["voice"] == "bf_emma"


def test_its_own_key_wins_and_a_refusal_is_an_llm_error(server, monkeypatch):
    monkeypatch.setenv("SPEECH_API_KEY", "wrong")
    with pytest.raises(LLMError, match="401: a key is needed") as e:
        speech.speak("hi")
    assert not isinstance(e.value, Unreachable)


def test_lab_mode_and_a_server_that_is_off_are_unreachable(server, monkeypatch):
    with pytest.raises(Unreachable, match="503: lab mode is on"):
        speech.speak("lab")
    monkeypatch.setenv("SPEECH_BASE_URL", "http://127.0.0.1:9")
    with pytest.raises(Unreachable, match="isn't answering"):
        speech.speak("hi", timeout=2)


def test_nothing_is_sent_without_settings(monkeypatch):
    monkeypatch.delenv("SPEECH_BASE_URL", raising=False)
    assert not speech.enabled()
    with pytest.raises(LLMError, match="not set"):
        speech.transcribe(b"")
