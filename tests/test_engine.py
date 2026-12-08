"""demo/live/engine.py without a real model: steering state, the context guard, telemetry after the steered reply
ends, and the checkpoint header reader."""
import json, math, struct, threading
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
import engine  # noqa: E402
from engine import Engine, PromptTooLong, SteerState  # noqa: E402


def units(d=4):
    e = np.eye(d, dtype=np.float32)
    return {"pleasure": e[0], "pain": e[1]}


def test_steer_state_filters_and_clamps():
    st = SteerState(units(), scale=2.0, n_layers=10, layer=5)
    s = st.set({"pleasure": 1.5, "bogus": 3, "pain": "x", "nan": float("nan")}, layer=None, enabled=True)
    assert s.sv == 1 and s.mix == {"pleasure": 1.5} and s.layer == 5
    assert np.allclose(s.vec, [3.0, 0, 0, 0]) and s.norm == pytest.approx(3.0)
    s = st.set({"pleasure": 1e9, "pain": True}, layer=99, enabled=True)      # bools are not doses
    assert s.mix == {"pleasure": engine.MAX_DOSE} and s.layer == 9
    s = st.set({"pain": float("inf")}, layer=-3, enabled=False)
    assert s.mix == {} and s.layer == 0 and s.norm == 0.0 and s.sv == 3


def test_steer_snapshots_are_consistent_under_concurrent_writes():
    st = SteerState(units(), scale=1.0, n_layers=40, layer=0)
    stop = threading.Event()

    def writer():
        i = 0
        while not stop.is_set():
            i += 1
            st.set({"pleasure": float(i % 7 + 1)}, layer=i % 7 + 1, enabled=True)
    t = threading.Thread(target=writer)
    t.start()
    try:
        for _ in range(2000):
            s = st.get()
            if s.mix:                                # layer and dose were written together
                assert s.layer == int(s.mix["pleasure"]) and s.vec[0] == s.mix["pleasure"]
    finally:
        stop.set()
        t.join()


def test_prompt_too_long_is_refused_before_touching_the_model():
    e = object.__new__(Engine)                      # no model loaded: generate must fail on length first
    with pytest.raises(PromptTooLong):
        e.generate(torch.zeros(1, engine.MAX_LEN - 1, dtype=torch.long), lambda m: None)


class FakeTok:
    def decode(self, ids):
        return "".join(f"t{int(i)} " for i in ids)


class FakeModel:
    """Each call returns logits whose argmax per row follows the script (rows: steered, counterfactual, twin)."""

    def __init__(self, script, vocab=10):
        self.script, self.vocab, self.calls = script, vocab, 0

    def __call__(self, input_ids=None, **kw):
        row = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        logits = torch.full((3, input_ids.shape[1], self.vocab), -10.0)
        for r, tok in enumerate(row):
            logits[r, -1, tok] = 10.0
        return SimpleNamespace(logits=logits)


def fake_engine(script, n_layers=2, d=4):
    e = object.__new__(Engine)
    e.model, e.tok, e.eos = FakeModel(script), FakeTok(), {0}
    e.lock, e.stop_flag = threading.Lock(), threading.Event()
    e.steer = SteerState(units(d), scale=1.0, n_layers=n_layers, layer=1)
    e.sbuf = torch.zeros(n_layers, 3, 1, d)
    e.device, e.dtype, e.graph = "cpu", torch.float32, None
    e.rd, e.hn, e.read_scale = torch.zeros(3, 2), torch.zeros(n_layers), np.ones(2, np.float32)
    return e


def test_no_steered_telemetry_after_the_steered_reply_ends(monkeypatch):
    # the steered row ends at step 1; the twin writes on until step 3
    script = [(5, 5, 6), (0, 0, 7), (3, 3, 8), (4, 4, 0)]
    monkeypatch.setattr(engine.time, "perf_counter", lambda: 100.0)      # a frozen clock must not divide by zero
    e = fake_engine(script)
    msgs = []
    res = e.generate(torch.zeros(1, 4, dtype=torch.long), msgs.append, max_new=10)
    assert res["reason"] == "eos" and res["text"] == "t5 " and res["twin"] == "t6 t7 t8 "
    assert [m.get("steered_done", False) for m in msgs] == [False, False, True, True]
    assert msgs[1].get("eos") is True and "kl" in msgs[1]
    for m in msgs[2:]:
        assert m["t"] == "" and not ({"read", "readb", "kl", "flip", "top", "topb", "p"} & set(m))
    assert msgs[2]["tw"] == "t8 " and msgs[3].get("twin_eos") is True
    assert all(math.isfinite(m["tps"]) for m in msgs)


def test_length_limit_skips_the_last_forward_pass():
    e = fake_engine([(5, 5, 6)] * 10)
    msgs = []
    res = e.generate(torch.zeros(1, 4, dtype=torch.long), msgs.append, max_new=3)
    assert res["reason"] == "length" and len(msgs) == 3
    assert e.model.calls == 3                         # prefill + 2 decode steps, not 4


def test_checkpoint_numel_reads_headers_only(tmp_path):
    header = {"a": {"dtype": "F32", "shape": [2, 3], "data_offsets": [0, 24]},
              "b": {"dtype": "BF16", "shape": [5], "data_offsets": [24, 34]}, "__metadata__": {"format": "pt"}}
    h = json.dumps(header).encode()
    (tmp_path / "model.safetensors").write_bytes(struct.pack("<Q", len(h)) + h + bytes(34))
    assert engine.checkpoint_numel(tmp_path) == 11


def test_available_commit_is_positive():
    assert engine._available_commit() > 0
