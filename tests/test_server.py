"""demo/live/server.py over a real WebSocket, with a stand-in engine (no model is loaded)."""
import threading

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
from fastapi.testclient import TestClient  # noqa: E402

import server  # noqa: E402
from engine import SteerState  # noqa: E402


class FakeEngine:
    name = "fake"

    def __init__(self, tokens=("Hel", "lo"), block=None):
        self.model = object()
        self.n_layers, self.L_chat = 8, 4
        self.resid_norms = {4: 2.0}
        self.stop_flag = threading.Event()
        self.steer = SteerState({"pleasure": np.eye(3, dtype=np.float32)[0]}, scale=1.0, n_layers=8, layer=4)
        self.tokens, self.block, self.calls = tokens, block, []

    def status(self):
        return {"device": "cpu", "model": self.name}

    def meta(self):
        return {"name": self.name, "repo": "fake/fake", "n_layers": self.n_layers}

    def set_steer(self, mix, layer, enabled):
        return self.steer.set(mix, layer, enabled)

    def raw_ids(self, text):
        import torch
        return torch.zeros(1, len(text.split()), dtype=torch.long)

    def chat_ids(self, messages):
        import torch
        return torch.zeros(1, 10 * len(messages), dtype=torch.long)

    def generate(self, ids, emit, max_new=160, temperature=0.0, seed=None):
        self.calls.append({"T": ids.shape[1], "max_new": max_new, "temperature": temperature, "seed": seed})
        self.stop_flag.clear()
        if self.block is not None:
            self.block.set()                       # tell the test the reply is under way
            self.stop_flag.wait(10)
        for i, t in enumerate(self.tokens):
            emit({"type": "token", "i": i, "t": t})
        return {"reason": "stopped" if self.stop_flag.is_set() else "eos", "n": len(self.tokens), "text": "".join(self.tokens)}


@pytest.fixture
def fake(monkeypatch):
    eng = FakeEngine()
    monkeypatch.setitem(server.S, "engine", eng)
    monkeypatch.setitem(server.S, "loading", None)
    monkeypatch.setitem(server.S, "error", None)
    monkeypatch.setitem(server.S, "busy", False)
    monkeypatch.setitem(server.S, "clients", {})
    monkeypatch.setitem(server.S, "loop", None)
    monkeypatch.setattr(server, "research_meta", lambda e: {"auc": {"pleasure": 0.9, "pain": 0.9}})
    return eng


def client():
    return TestClient(server.app)                  # no "with": the lifespan (which loads the real model) does not run


def until(ws, pred, limit=50):
    """Messages up to and including the first one that satisfies pred."""
    seen = []
    for _ in range(limit):
        m = ws.receive_json()
        seen.append(m)
        if pred(m):
            return seen
    raise AssertionError(f"no matching message in {seen}")


def test_page_is_served(fake):
    r = client().get("/")
    assert r.status_code == 200 and "<html" in r.text.lower()


def test_hello_bad_messages_and_steer(fake):
    with client().websocket_connect("/ws") as ws:
        assert ws.receive_json()["type"] == "status"
        meta = ws.receive_json()
        assert meta["type"] == "meta" and meta["repo"] == "fake/fake"
        ws.send_text("{not json")
        assert "not valid JSON" in ws.receive_json()["error"]
        ws.send_json([1, 2])
        assert "'type'" in ws.receive_json()["error"]
        ws.send_json({"type": "teleport"})
        assert "unknown message type" in ws.receive_json()["error"]
        ws.send_json({"type": "steer", "mix": {"pleasure": "lots", "bogus": 2}, "layer": 3})
        ack = ws.receive_json()
        assert ack["type"] == "steer_ack" and ack["mix"] == {} and ack["layer"] == 3 and ack["ratio_est"] is None
        ws.send_json({"type": "steer", "mix": {"pleasure": 2}, "layer": 99})
        ack = ws.receive_json()
        assert ack["mix"] == {"pleasure": 2.0} and ack["layer"] == 7 and ack["sv"] == 2
        ws.send_json({"type": "steer", "mix": {"pleasure": 2}, "layer": 4, "enabled": "yes"})
        assert "enabled" in ws.receive_json()["error"]
        ws.send_json({"type": "steer", "mix": {"pleasure": 2}, "layer": 4})
        assert ws.receive_json()["ratio_est"] == pytest.approx(1.0)
        ws.send_json({"type": "status"})               # the session survived all of the above
        assert ws.receive_json()["type"] == "status"


def test_generate_streams_in_order(fake):
    with client().websocket_connect("/ws") as ws:
        until(ws, lambda m: m["type"] == "meta")
        ws.send_json({"type": "generate", "id": 7, "mode": "chat", "max_new": 5000, "temperature": 9, "seed": 3,
                      "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": ""}]})
        seen = until(ws, lambda m: m["type"] == "done")
        kinds = [m["type"] for m in seen if m["type"] != "status"]
        assert kinds == ["start", "token", "token", "done"]
        assert all(m["id"] == 7 for m in seen if m["type"] != "status")
        start = seen[[m["type"] for m in seen].index("start")]
        assert start["prompt_tokens"] == 10 and start["max_new"] == server.MAX_NEW and start["capped"] is False
        assert fake.calls[-1] == {"T": 10, "max_new": server.MAX_NEW, "temperature": server.MAX_TEMPERATURE, "seed": 3}
        last = until(ws, lambda m: m["type"] == "status" and not m["busy"])[-1]
        assert last["busy"] is False


def test_validation_errors_carry_the_request_id(fake):
    with client().websocket_connect("/ws") as ws:
        until(ws, lambda m: m["type"] == "meta")
        for bad, needle in [({"max_new": "10"}, "max_new"), ({"temperature": float("nan")}, None),
                            ({"mode": "poem"}, "mode"), ({"messages": []}, "messages"),
                            ({"messages": [{"role": "system", "content": "x"}]}, "role"),
                            ({"messages": [{"role": "user", "content": "x" * (server.MAX_CHARS + 1)}]}, "longer")]:
            req = {"type": "generate", "id": 11, "messages": [{"role": "user", "content": "hi"}], **bad}
            if needle is None:                         # NaN is not JSON: the page cannot send it, the parser refuses it
                continue
            ws.send_json(req)
            m = ws.receive_json()
            assert m["type"] == "error" and m["id"] == 11 and needle in m["error"], (bad, m)
        assert fake.calls == []


def test_one_reply_at_a_time_and_stop(fake):
    fake.block = threading.Event()
    with client().websocket_connect("/ws") as ws:
        until(ws, lambda m: m["type"] == "meta")
        ws.send_json({"type": "generate", "id": 1, "mode": "raw", "text": "a b c"})
        until(ws, lambda m: m["type"] == "start")
        assert fake.block.wait(5)
        ws.send_json({"type": "generate", "id": 2, "mode": "raw", "text": "d"})
        m = until(ws, lambda m: m["type"] == "error")[-1]
        assert m == {"type": "error", "id": 2, "error": "busy"}
        ws.send_json({"type": "device", "device": "cpu"})
        assert "wait" in until(ws, lambda m: m["type"] == "error")[-1]["error"]   # the switch also asked for a stop
        done = until(ws, lambda m: m["type"] == "done")[-1]
        assert done["id"] == 1 and done["reason"] == "stopped"


def test_a_prompt_that_fills_the_context_is_refused(fake, monkeypatch):
    monkeypatch.setattr(fake, "raw_ids", lambda text: __import__("torch").zeros(1, server.MAX_LEN, dtype=__import__("torch").long))
    with client().websocket_connect("/ws") as ws:
        until(ws, lambda m: m["type"] == "meta")
        ws.send_json({"type": "generate", "id": 5, "mode": "raw", "text": "long"})
        m = until(ws, lambda m: m["type"] == "error")[-1]
        assert m["id"] == 5 and "tokens" in m["error"]
    assert fake.calls == []


def test_build_ids_drops_the_oldest_turns(fake):
    msgs = [{"role": "user" if i % 2 == 0 else "assistant", "content": str(i)} for i in range(9)]
    req = server.clean_generate({"type": "generate", "messages": msgs, "max_new": 100})
    server.MAX_LEN, old = 74 + 100, server.MAX_LEN      # budget 70 tokens = 7 messages of the fake's 10 each
    try:
        ids, dropped = server.build_ids(fake, req)
    finally:
        server.MAX_LEN = old
    assert ids.shape[1] == 70 and dropped == 1
