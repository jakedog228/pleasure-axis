"""Live steering demo: a local web app that runs Qwen2.5-3B-Instruct and steers it in real time with the study's vectors.

    python demo/live/server.py                 # GPU if available, opens http://127.0.0.1:8765
    python demo/live/server.py --device cpu    # start on the CPU instead (also switchable in the page)

Options: --model <results folder name> (any model with results/<name>/analysis/vectors.npz; default
Qwen_2.5_3B_instruct), --port, --cpu-threads (default 8, so the rest of the machine stays responsive), --no-browser.
One page, one generation at a time; the server binds to localhost only.

The app can also be served by an ASGI runner (uvicorn --app-dir demo/live server:app); it then uses the defaults above,
with the model taken from PLEASURE_DEMO_MODEL if set.
"""
import argparse, asyncio, json, math, os, sys, threading, webbrowser
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from engine import MAX_LEN, ROOT, Engine, PromptTooLong  # noqa: E402

MAX_NEW = 1024           # longest reply a request may ask for
MAX_CHARS = 50_000       # longest prompt text accepted (the context holds MAX_LEN tokens anyway)
MAX_TEMPERATURE = 2.0


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("PLEASURE_DEMO_MODEL", "Qwen_2.5_3B_instruct"))
    ap.add_argument("--device", default=None, choices=["cuda", "cpu"])
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--cpu-threads", type=int, default=8)
    ap.add_argument("--no-browser", action="store_true")
    return ap.parse_args(argv)


CFG = parse_args([])               # defaults when imported by an ASGI runner; main() replaces them with the CLI's
CFG.no_browser = True


@asynccontextmanager
async def lifespan(app):
    S["loop"] = asyncio.get_running_loop()
    start_load(CFG.device)
    if not CFG.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(f"http://127.0.0.1:{CFG.port}")).start()
    yield


app = FastAPI(lifespan=lifespan)
# clients: one outgoing queue per open page. Only the event loop thread touches it; worker threads hand messages over
# with call_soon_threadsafe (broadcast).
S = {"engine": None, "loading": "starting", "error": None, "busy": False, "clients": {}, "loop": None}


def _load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def research_meta(eng):
    """Per-model numbers from the study's results for the page: where each variety sits on the sign and significance
    axes, and how well the varieties decode."""
    A = ROOT / "results" / eng.name / "analysis"
    out = {}
    p = A / "varieties_proj_plL.csv"
    if p.exists():
        vp = pd.read_csv(p)
        out["variety_map"] = [{"key": r.variety.replace("V_", ""), "sign": round(float(r.sign_axis), 3),
                               "shared": round(float(r.shared_axis), 3), "pleasure": round(float(r.pleasure_axis), 3)}
                              for r in vp.itertuples()]
    p = A / "varieties_cls.json"
    if p.exists():
        c = _load_json(p)
        out["variety_decoding"] = {"accuracy": c["accuracy_logreg"], "chance": c["chance"]}
    s = _load_json(A / "summary.json")
    out["auc"] = {"pleasure": s["pleasure_kfold_auc_S2_at_best_final"], "pain": s["pain_kfold_auc_S2_at_best_final"]}
    return out


def engine_ready():
    e = S["engine"]
    return e is not None and e.model is not None and not S["loading"]


def start_load(device):
    """Mark the server as loading before the worker starts, so a second request cannot slip past the guard."""
    S["loading"] = f"loading {CFG.model} on {device or 'the default device'}"
    S["error"] = None
    threading.Thread(target=load_engine, args=(device,), daemon=True).start()


def load_engine(device):
    broadcast_status()
    try:
        if S["engine"] is None:
            S["engine"] = Engine(CFG.model, device=device, cpu_threads=CFG.cpu_threads, log=lambda m: print(m, flush=True))
        else:
            S["engine"].load(device)
        S["loading"] = None
    except Exception as ex:                       # surface it in the page (e.g. not enough memory)
        S["loading"] = None
        err = f"{type(ex).__name__}: {ex}"
        print("load failed:", err, flush=True)
        if S["engine"] is not None and S["engine"].model is not None:
            broadcast({"type": "error", "error": f"Could not switch: {ex}"})      # still running on the old device
        else:
            S["error"] = err
    broadcast_status()
    if engine_ready():
        broadcast(meta_msg(S["engine"]))


def status_msg():
    e = S["engine"]
    st = {"type": "status", "loading": S["loading"], "error": S["error"], "busy": S["busy"]}
    if engine_ready():
        st.update(e.status())
    return st


def meta_msg(e):
    return {"type": "meta", **e.meta(), **research_meta(e)}


def broadcast(msg):
    """Send to every open page. Safe from any thread: the fan-out itself runs on the event loop."""
    loop = S["loop"]
    if loop is None or loop.is_closed():
        return
    data = json.dumps(msg, ensure_ascii=False)
    try:
        loop.call_soon_threadsafe(_fanout, data)
    except RuntimeError:                          # the loop closed in between (shutdown)
        pass


def _fanout(data):
    for q in S["clients"].values():
        q.put_nowait(data)


def broadcast_status():
    broadcast(status_msg())


# ---------------------------------------------------------------------------------------------- request validation
class BadRequest(ValueError):
    def __init__(self, msg, rid=None):
        super().__init__(msg)
        self.rid = rid


def _number(v, name, lo, hi, default, cast=float, rid=None):
    if v is None:
        return default
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise BadRequest(f"{name} must be a number", rid)
    return cast(max(lo, min(hi, v)))


def clean_generate(req):
    """A generate request with every field checked and clamped; raises BadRequest."""
    rid = req.get("id")
    rid = rid if isinstance(rid, int) and not isinstance(rid, bool) else None
    mode = req.get("mode", "chat")
    if mode not in ("chat", "raw"):
        raise BadRequest("mode must be 'chat' or 'raw'", rid)
    out = {"id": rid, "mode": mode,
           "max_new": _number(req.get("max_new"), "max_new", 1, MAX_NEW, 160, int, rid),
           "temperature": _number(req.get("temperature"), "temperature", 0.0, MAX_TEMPERATURE, 0.0, float, rid),
           "seed": _number(req.get("seed"), "seed", 0, 2**31 - 1, None, int, rid)}
    if mode == "raw":
        text = req.get("text")
        if not isinstance(text, str) or not text.strip():
            raise BadRequest("raw mode needs a non-empty 'text'", rid)
        if len(text) > MAX_CHARS:
            raise BadRequest(f"the text is longer than {MAX_CHARS} characters", rid)
        out["text"] = text
        return out
    msgs = req.get("messages")
    if not isinstance(msgs, list) or not msgs:
        raise BadRequest("chat mode needs a non-empty 'messages' list", rid)
    clean = []
    for m in msgs:
        if not isinstance(m, dict) or m.get("role") not in ("user", "assistant") or not isinstance(m.get("content", ""), str):
            raise BadRequest("each message needs a role ('user' or 'assistant') and text content", rid)
        if m.get("content"):
            clean.append({"role": m["role"], "content": m["content"]})
    if not clean:
        raise BadRequest("all messages are empty", rid)
    system = req.get("system")
    if system is not None and not isinstance(system, str):
        raise BadRequest("system must be text or null", rid)
    if sum(len(m["content"]) for m in clean) + len(system or "") > MAX_CHARS:
        raise BadRequest(f"the conversation is longer than {MAX_CHARS} characters; clear it", rid)
    out["messages"], out["system"] = clean, system or None
    return out


def clean_steer(req, e):
    mix = req.get("mix") or {}
    if not isinstance(mix, dict):
        raise BadRequest("mix must map direction names to doses")
    layer = _number(req.get("layer"), "layer", 0, e.n_layers - 1, e.L_chat, int)
    enabled = req.get("enabled", True)
    if not isinstance(enabled, bool):
        raise BadRequest("enabled must be true or false")
    return mix, layer, enabled


def build_ids(eng, req):
    """Token ids for a validated request. Chat: oldest turns are dropped until prompt + reply fit the cache."""
    if req["mode"] == "raw":
        return eng.raw_ids(req["text"]), 0
    msgs, system = list(req["messages"]), req["system"]
    budget = MAX_LEN - req["max_new"] - 4
    dropped = 0
    while True:
        full = ([{"role": "system", "content": system}] if system else []) + msgs
        ids = eng.chat_ids(full)
        if ids.shape[1] <= budget or len(msgs) <= 1:
            return ids, dropped
        msgs = msgs[2:] if len(msgs) > 2 else msgs[1:]
        dropped += 1


def run_generation(req):
    eng, rid = S["engine"], req["id"]
    try:
        ids, dropped = build_ids(eng, req)
        T = int(ids.shape[1])
        max_new = min(req["max_new"], MAX_LEN - T - 1)          # a single long turn leaves less room for the reply
        if max_new < 1:
            raise PromptTooLong(T)
        broadcast({"type": "start", "id": rid, "prompt_tokens": T, "dropped_turns": dropped, "max_new": max_new,
                   "capped": max_new < req["max_new"]})
        res = eng.generate(ids, lambda m: broadcast({**m, "id": rid}), max_new=max_new,
                           temperature=req["temperature"], seed=req["seed"])
        broadcast({"type": "done", "id": rid, **res})
    except PromptTooLong as ex:
        broadcast({"type": "error", "id": rid, "error": str(ex)})
    except Exception as ex:
        broadcast({"type": "error", "id": rid, "error": f"{type(ex).__name__}: {ex}"})
    finally:
        S["busy"] = False
        broadcast_status()


def handle(req, reply):
    """One message from a page. Runs on the event loop; replies go through the page's queue."""
    if not isinstance(req, dict) or not isinstance(req.get("type"), str):
        raise BadRequest("each message must be a JSON object with a 'type'")
    t, e = req["type"], S["engine"]
    if t == "steer":
        if e is None:
            return
        st = e.set_steer(*clean_steer(req, e))
        hn = e.resid_norms.get(st.layer) if e.resid_norms else None
        reply({"type": "steer_ack", "sv": st.sv, "mix": st.mix, "layer": st.layer, "enabled": st.enabled,
               "norm": st.norm, "ratio_est": (st.norm / hn) if hn else None})
    elif t == "generate":
        clean = clean_generate(req)
        if not engine_ready() or S["busy"]:
            reply({"type": "error", "id": clean["id"], "error": "busy" if S["busy"] else "model not loaded"})
            return
        S["busy"] = True
        threading.Thread(target=run_generation, args=(clean,), daemon=True).start()
    elif t == "stop":
        if e is not None:
            e.stop_flag.set()
    elif t == "device":
        device = req.get("device")
        if device not in ("cuda", "cpu"):
            raise BadRequest("device must be 'cuda' or 'cpu'")
        if S["busy"] or S["loading"]:
            if e is not None:
                e.stop_flag.set()
            reply({"type": "error", "error": "wait for the current reply to finish"})
            return
        start_load(device)
    elif t == "status":
        reply(status_msg())
    else:
        raise BadRequest(f"unknown message type {t!r}")


@app.get("/")
async def index():
    return FileResponse(HERE / "index.html", headers={"Cache-Control": "no-store"})


async def _writer(ws, q):
    """The only coroutine that sends on this socket, so messages keep their order."""
    try:
        while True:
            await ws.send_text(await q.get())
    except Exception:                             # socket closed: the receive loop ends the session
        pass


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    S["loop"] = asyncio.get_running_loop()
    q = asyncio.Queue()
    S["clients"][ws] = q
    writer = asyncio.create_task(_writer(ws, q))

    def reply(msg):
        q.put_nowait(json.dumps(msg, ensure_ascii=False))

    reply(status_msg())
    if engine_ready():
        reply(meta_msg(S["engine"]))
    try:
        while True:
            raw = await ws.receive_text()
            try:
                handle(json.loads(raw), reply)
            except json.JSONDecodeError:
                reply({"type": "error", "error": "message is not valid JSON"})
            except BadRequest as ex:
                reply({"type": "error", "error": str(ex), **({"id": ex.rid} if ex.rid is not None else {})})
            except Exception as ex:               # never let one bad message end the session
                reply({"type": "error", "error": f"{type(ex).__name__}: {ex}"})
    except WebSocketDisconnect:
        pass
    finally:
        S["clients"].pop(ws, None)
        writer.cancel()


def main(argv=None):
    global CFG
    CFG = parse_args(argv)
    print(f"Live steering demo on http://127.0.0.1:{CFG.port}  (Ctrl+C to quit)", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=CFG.port, log_level="warning")


if __name__ == "__main__":
    main()
