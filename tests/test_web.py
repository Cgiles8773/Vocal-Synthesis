"""Tests for the web demo backend (vocal_synthesis.web) and its HTTP wrapper (api/speak.py)."""

import base64
import importlib.util
import io
import json
import wave
from pathlib import Path

import numpy as np
import pytest

from vocal_synthesis.pipeline import FROM_CMUDICT, FROM_HETERONYM, FROM_LETTERS, text_to_arpabet
from vocal_synthesis.web import (
    DB_RANGE,
    HOP_MS,
    MAX_TEXT_LENGTH,
    SPECTROGRAM_BINS,
    TextError,
    build_response,
    spectrogram,
)
from vocal_synthesis.arpabet_to_sound.synthesizer import SAMPLE_RATE


def test_response_shows_every_stage():
    response = build_response("Dr. Zork will insult you.")
    assert response["normalized"] == ["doctor", "zork", "will", "insult", "you", "."]
    words = {w["word"]: w for w in response["words"] if "word" in w}
    assert words["doctor"]["source"] == FROM_CMUDICT
    assert words["zork"]["source"] == FROM_LETTERS
    assert words["insult"]["source"] == FROM_HETERONYM
    assert words["insult"]["phonemes"] == ["IH0", "N", "S", "AH1", "L", "T"]  # the verb, picked by its tag
    assert response["words"][-1] == {"punctuation": "."}
    assert response["arpabet"] == text_to_arpabet("Dr. Zork will insult you.")


def test_segments_cover_the_audio_back_to_back():
    response = build_response("The cat sat.")
    segments = response["segments"]
    assert segments[0]["start_ms"] == 0
    assert all(a["end_ms"] == b["start_ms"] for a, b in zip(segments, segments[1:]))
    assert segments[-1]["end_ms"] == pytest.approx(response["duration_ms"], abs=0.1)
    assert segments[0]["phoneme"] == "D"  # word-initial DH, as the synthesizer says it
    assert segments[-1]["phoneme"] == ""  # the pause for "."


def test_wav_matches_the_reported_duration():
    response = build_response("Hello there.")
    with wave.open(io.BytesIO(base64.b64decode(response["wav_base64"]))) as wav:
        assert wav.getframerate() == response["sample_rate"] == SAMPLE_RATE
        assert wav.getnframes() / SAMPLE_RATE * 1000 == pytest.approx(response["duration_ms"], abs=0.1)


def test_spectrogram_payload_decodes_to_its_shape():
    image = build_response("Hi.")["spectrogram"]
    data = base64.b64decode(image["data_base64"])
    assert len(data) == image["frames"] * image["bins"]
    assert image["bins"] == SPECTROGRAM_BINS and image["max_hz"] == SAMPLE_RATE / 2


def test_spectrogram_puts_a_tone_in_the_right_band():
    t = np.arange(SAMPLE_RATE) / SAMPLE_RATE
    image = spectrogram(np.sin(2 * np.pi * 2000 * t))
    assert image.shape == (1 + (SAMPLE_RATE - 400) // 160, SPECTROGRAM_BINS)
    hz_per_bin = SAMPLE_RATE / 2 / SPECTROGRAM_BINS
    assert abs(image.mean(axis=0).argmax() * hz_per_bin - 2000) <= 2 * hz_per_bin
    assert image.max() == 255 and image.min() == 0  # quieter than DB_RANGE below the peak clips to 0
    assert HOP_MS == 10 and DB_RANGE > 0


def test_spectrogram_of_very_short_input_has_one_frame():
    assert spectrogram(np.zeros(10)).shape == (1, SPECTROGRAM_BINS)


@pytest.mark.parametrize("text", ["", "   ", "?!", "x" * (MAX_TEXT_LENGTH + 1)])
def test_unspeakable_text_is_refused(text):
    with pytest.raises(TextError):
        build_response(text)


@pytest.fixture(scope="module")
def handler_class():
    path = Path(__file__).parent.parent / "api" / "speak.py"
    spec = importlib.util.spec_from_file_location("speak", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.handler


def call(handler_class, body: bytes):
    """Run the handler on one POST without a socket; returns (status, JSON)."""
    request = (
        b"POST /api/speak HTTP/1.1\r\nContent-Type: application/json\r\n"
        + f"Content-Length: {len(body)}\r\n\r\n".encode()
        + body
    )

    class Connection:
        def __init__(self):
            self.out = io.BytesIO()

        def makefile(self, mode, *args, **kwargs):
            return io.BytesIO(request) if "r" in mode else self.out

        def sendall(self, data):
            self.out.write(data)

    connection = Connection()
    handler_class(connection, ("127.0.0.1", 0), None)
    head, _, payload = connection.out.getvalue().partition(b"\r\n\r\n")
    return int(head.split()[1]), json.loads(payload)


def test_handler_speaks(handler_class):
    status, payload = call(handler_class, json.dumps({"text": "Hi."}).encode())
    assert status == 200 and payload["arpabet"][-1] == "."


@pytest.mark.parametrize("body", [b"not json", b'{"words": "Hi."}', b'["Hi."]', b'{"text": ""}'])
def test_handler_refuses_bad_requests(handler_class, body):
    status, payload = call(handler_class, body)
    assert status == 400 and payload["error"]


@pytest.fixture(scope="module")
def local_server():
    """The desktop app's server (page + /api/speak) on a free port."""
    import threading

    from vocal_synthesis.server import make_server

    server = make_server()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def post(url: str, body: bytes):
    import urllib.error
    import urllib.request

    request = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as error:
        return error.code, json.load(error)


def test_local_server_speaks(local_server):
    status, payload = post(local_server + "/api/speak", json.dumps({"text": "Hi."}).encode())
    assert status == 200 and payload["normalized"] == ["hi", "."]


def test_local_server_refuses_other_posts(local_server):
    status, payload = post(local_server + "/somewhere", b"{}")
    assert status == 404 and payload["error"]


def test_local_server_serves_the_built_page(local_server):
    import urllib.request

    from vocal_synthesis.server import web_dist

    if not (web_dist() / "index.html").exists():
        pytest.skip("web/dist isn't built (npm run build in web/)")
    with urllib.request.urlopen(local_server + "/?desktop=1") as response:
        assert b"Vocal Synthesis" in response.read()


def test_bundle_root_is_the_repo_when_running_from_source():
    from vocal_synthesis.server import bundle_root

    assert (bundle_root() / "nltk_data" / "corpora" / "cmudict.zip").exists()


def test_no_length_limit_when_asked():
    text = "Hello there. " * 40  # well past MAX_TEXT_LENGTH
    assert len(text) > MAX_TEXT_LENGTH
    assert build_response(text, max_length=None)["duration_ms"] > 0


def test_desktop_server_has_no_text_limit_but_the_dev_server_does(local_server):
    import threading

    from vocal_synthesis.server import DesktopHandler, make_server

    body = json.dumps({"text": "Hello there. " * 40}).encode()
    assert post(local_server + "/api/speak", body)[0] == 400  # the default handler, like Vercel

    server = make_server(handler=DesktopHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        status, payload = post(f"http://127.0.0.1:{server.server_address[1]}/api/speak", body)
        assert status == 200 and payload["normalized"][:2] == ["hello", "there"]
    finally:
        server.shutdown()
