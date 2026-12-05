#!/usr/bin/env python3
"""An HTTP server for Strata's Gemma 4 engine: an OpenAI-style chat API plus a small web page.

    python3 tools/gemma4_server.py MODEL.gguf --strata build/strata [--host 0.0.0.0] [--port 8088]

    GET  /                      Strata's web app (terminal/serve/web: chat, Monitor, About); /simple is a one-file page
    GET  /monitor               live status page (GPU, the running request, speed, history)
    GET  /status                the same as JSON
    GET  /health, /metrics, /mcp, /settings   what the web app reads
    GET  /v1/models
    POST /v1/chat/completions   messages, max_tokens, temperature, top_p, top_k, stream, reasoning_effort, strata_mcp

There is no authentication: bind it to a trusted network only.  The engine holds one conversation's KV cache, so requests
are served one at a time (a second one waits for the first); a follow-up that starts with the same messages reuses it.
"""
import argparse
import base64
import collections
import ctypes
import hashlib
import itertools
import json
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gemma4_chat_format import (CHANNEL_CLOSE, CHANNEL_OPEN, ChatTemplate, reasoning_text, safe_prefix_len,  # noqa: E402
                                split_tool_calls, strip_channels)
from gguf_reader import GGUFFile  # noqa: E402
from strata_tokenizer import Tokenizer  # noqa: E402
from serve import lifeline  # noqa: E402
from serve.mcp import McpHub, hub_from_config  # noqa: E402
from serve.webfiles import WEB as STRATA_WEB, subtree_file  # noqa: E402

STOP_TOKENS = ("<eos>", "<turn|>", "<|tool_response>")   # the end of a turn; the tool's answer is the runtime's to write
DEFAULT_TOP_K = 64   # used when a request gives no top_k (an explicit 0 still means no limit)

PAGE = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Gemma 4 (Strata)</title>
<style>body{font:16px system-ui;max-width:800px;margin:0 auto;padding:12px;display:flex;flex-direction:column;height:100vh;box-sizing:border-box}
#log{flex:1;overflow:auto;white-space:pre-wrap}.u{color:#06c;margin-top:12px}.m{margin-top:4px}
.status,.tools{font-size:13px;color:#666;white-space:normal}.tools{margin:4px 0;padding-left:22px}.tools:empty{display:none}.failed{color:#b00}
form{display:flex;gap:8px;margin-top:8px}textarea{flex:1;font:inherit;height:3.2em}</style>
<body><h3>Gemma 4 26B-A4B (Strata) <small><a href="/monitor" target="_blank" rel="noopener">monitor</a></small></h3><div id=log></div>
<form id=f><textarea id=q placeholder="Enter: send / Shift+Enter: new line" autofocus></textarea><button>Send</button></form>
<label>Attach text / Excel <input id=file type=file multiple accept=".txt,.md,.csv,.log,.json,.xml,.sql,.java,.js,.jsp,.properties,.xlsx,.xlsm,.xls"></label>
<script>
const log=document.getElementById('log'),q=document.getElementById('q');let msgs=[];
const file=document.getElementById('file');
file.onchange=async()=>{for(const item of file.files){
 if(/\\.(xlsx|xlsm|xls)$/i.test(item.name)){alert('Excel conversion requires the KOSSM proxy.');continue}
 if(!/\\.(txt|md|csv|log|json|xml|sql|java|js|jsp|properties)$/i.test(item.name)){alert('Only text and Excel attachments are supported by this page.');continue}
 q.value+='\\n\\nFile: '+item.name+'\\n'+await item.text()}file.value=''};
document.addEventListener('dragover',e=>e.preventDefault());
document.addEventListener('drop',e=>{e.preventDefault();if(e.dataTransfer?.files.length){file.files=e.dataTransfer.files;file.onchange()}});
q.addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing){e.preventDefault();f.requestSubmit()}});
f.onsubmit=async e=>{e.preventDefault();const t=q.value.trim();if(!t)return;q.value='';msgs.push({role:'user',content:t});
 log.insertAdjacentHTML('beforeend','<div class=u></div><div class=m><div class=status role=status><span class=phase></span><span class=elapsed aria-hidden=true></span></div><ul class=tools></ul><div class=answer></div></div>');
 const u=log.children[log.children.length-2],m=log.lastChild;u.textContent=t;
 const phase=m.querySelector('.phase'),elapsed=m.querySelector('.elapsed'),tools=m.querySelector('.tools'),answer=m.querySelector('.answer');
 const labels={sending:'\u9001\u4fe1\u4e2d',preparing_tools:'\u30c4\u30fc\u30eb\u3092\u6e96\u5099\u4e2d',queued:'\u9806\u756a\u5f85\u3061',
  prompt:'\u5165\u529b\u3092\u51e6\u7406\u4e2d',thinking:'\u5fdc\u7b54\u3092\u691c\u8a0e\u4e2d',generating:'\u56de\u7b54\u3092\u751f\u6210\u4e2d',
  tool_start:'\u30c4\u30fc\u30eb\u5b9f\u884c\u4e2d',tool_end:'\u30c4\u30fc\u30eb\u5b9f\u884c\u5b8c\u4e86'};
 const calls=new Map(),started=performance.now();let phaseStarted=started,completed=false,out='';
 const tick=()=>{elapsed.textContent=` (${((performance.now()-phaseStarted)/1000).toFixed(0)} \u79d2)`;
  for(const row of calls.values())if(row.running)row.el.textContent=`${row.name}: ${labels.tool_start} (${((performance.now()-row.started)/1000).toFixed(0)} \u79d2)`};
 const progress=p=>{phaseStarted=performance.now();phase.textContent=labels[p.phase];
  if(p.phase==='prompt'){if(p.round>1)phase.textContent='\u30c4\u30fc\u30eb\u7d50\u679c\u3092\u51e6\u7406\u4e2d';
   phase.textContent+=` (${p.prompt_tokens} \u30c8\u30fc\u30af\u30f3)`}
  if(p.phase==='tool_start'||p.phase==='tool_end'){
   let row=calls.get(p.call_id);if(!row){const el=document.createElement('li');tools.append(el);row={el,name:p.name,started:performance.now()};calls.set(p.call_id,row)}
   row.running=p.phase==='tool_start';phase.textContent+=`: ${p.name}`;
   if(!row.running){row.el.textContent=`${p.name}: ${p.ok?'\u5b8c\u4e86':'\u5931\u6557'} (${(p.ms/1000).toFixed(2)} \u79d2)`;
    row.el.classList.toggle('failed',!p.ok);if(!p.ok)phase.textContent=`${p.name}: \u5931\u6557`}}
  tick();log.scrollTop=log.scrollHeight};
 progress({phase:'sending'});const timer=setInterval(tick,1000);
 try{
 const r=await fetch('/v1/chat/completions',{method:'POST',headers:{'Content-Type':'application/json'},
  body:JSON.stringify({messages:msgs,stream:true,max_tokens:1024,strata_mcp:MCP_ENABLED,strata_progress:true})});
 if(!r.ok){const err=await r.json();throw new Error(err.error?.message||r.statusText)}
 const rd=r.body.getReader(),dec=new TextDecoder();let buf='';
 for(;;){const{done,value}=await rd.read();if(done)break;buf+=dec.decode(value,{stream:true});
  let i;while((i=buf.indexOf('\\n\\n'))>=0){const l=buf.slice(0,i);buf=buf.slice(i+2);
   if(l==='data: [DONE]'){completed=true;continue}
   if(l.startsWith('data: ')){const event=JSON.parse(l.slice(6));if(event.error)throw new Error(event.error.message);
    if(event.strata_progress){progress(event.strata_progress);continue}
    const d=event.choices?.[0]?.delta;
    if(d?.content){if(!out)progress({phase:'generating'});out+=d.content;answer.textContent=out;log.scrollTop=log.scrollHeight}}}}
 if(!completed)throw new Error('\u5fdc\u7b54\u306e\u53d7\u4fe1\u304c\u9014\u4e2d\u3067\u7d42\u4e86\u3057\u307e\u3057\u305f');
 msgs.push({role:'assistant',content:out});phase.textContent='\u5b8c\u4e86';
 }catch(err){phase.textContent='\u30a8\u30e9\u30fc: '+err.message;phase.classList.add('failed');
  for(const row of calls.values())if(row.running){row.el.textContent=`${row.name}: \u30a8\u30e9\u30fc`;row.el.classList.add('failed')}}
 finally{clearInterval(timer);elapsed.textContent=` (${((performance.now()-started)/1000).toFixed(0)} \u79d2)`}};
</script></body>"""


MONITOR = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Gemma 4 monitor</title>
<style>body{font:15px system-ui;max-width:900px;margin:0 auto;padding:12px}h3{margin:14px 0 4px}
table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #ddd;padding:3px 8px;text-align:left}
.bar{background:#eee;height:14px;border-radius:7px;overflow:hidden}.bar>i{display:block;height:100%;background:#06c}
.busy{color:#c60;font-weight:bold}.idle{color:#080;font-weight:bold}a{color:#06c}</style>
<h3>Gemma 4 26B-A4B (Strata) - monitor <small><a href="/">chat</a></small></h3>
<div id=st></div><h3>GPU</h3><div id=gpu></div><h3>Server</h3><div id=srv></div>
<h3>Recent requests</h3><table id=hist></table>
<script>
const f=(x,d=1)=>x==null?'-':Number(x).toFixed(d);
async function tick(){try{const s=await (await fetch('/status')).json();
 const c=s.current;
 document.getElementById('st').innerHTML=c?`<span class=busy>BUSY</span> ${c.generated} tokens generated for a ${c.prompt_tokens}-token prompt,
  ${f(c.elapsed,1)} s`+(c.tok_s?`, ${f(c.tok_s)} tok/s`:`, reading the prompt...`)+` (waiting: ${s.waiting})`:`<span class=idle>IDLE</span> (waiting: ${s.waiting})`;
 const g=s.gpu;document.getElementById('gpu').innerHTML=g?`${g.name}: ${g.mem_used} / ${g.mem_total} MiB
  <div class=bar><i style="width:${100*g.mem_used/g.mem_total}%"></i></div>utilization ${g.util}%, ${g.temp} C`:'(nvidia-smi is not available)';
 document.getElementById('srv').innerHTML=`up ${f(s.uptime/3600,2)} h; requests ${s.requests} (errors ${s.errors}); prompt tokens ${s.prompt_tokens}, generated ${s.generated_tokens};
  context ${s.context_used} / ${s.max_context} used by the last request<div class=bar><i style="width:${100*s.context_used/s.max_context}%"></i></div>
  KV ${s.kv_type}, RAM free ${f(s.mem_available_mib,0)} MiB, load ${s.load.map(x=>f(x,2)).join(' ')}`;
 document.getElementById('hist').innerHTML='<tr><th>time<th>prompt<th>generated<th>prompt s<th>tok/s<th>finish</tr>'+s.history.map(h=>
  `<tr><td>${new Date(h.finished*1000).toLocaleTimeString()}<td>${h.prompt_tokens}<td>${h.generated}<td>${f(h.prompt_s,1)}<td>${f(h.tok_s)}<td>${h.finish}</tr>`).join('');
}catch(e){document.getElementById('st').textContent='(no answer from the server)'}}
tick();setInterval(tick,1000);
</script>"""


def gpu_info(_cache={"t": 0.0, "v": None}):
    """The GPU's memory, utilisation and temperature from nvidia-smi (read at most once a second)."""
    now = time.time()
    if now - _cache["t"] < 1.0:
        return _cache["v"]
    _cache["t"] = now
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout.strip().splitlines()[0]
        name, used, total, util, temp = [x.strip() for x in out.split(",")]
        _cache["v"] = {"name": name, "mem_used": int(used), "mem_total": int(total), "util": int(util), "temp": int(temp)}
    except (OSError, subprocess.SubprocessError, IndexError, ValueError):
        _cache["v"] = None
    return _cache["v"]


class Stats:
    """What the monitor shows: the running request, the totals and the last requests."""

    def __init__(self, max_context: int, kv_type: str = "q4_0"):
        self.lock = threading.Lock()
        self.started = time.time()
        self.max_context = max_context
        self.kv_type = kv_type
        self.waiting = 0
        self.requests = 0
        self.errors = 0
        self.prompt_tokens = 0
        self.generated_tokens = 0
        self.context_used = 0
        self.current = None
        self.history = collections.deque(maxlen=20)
        # the Strata web app's Monitor tab (GET /metrics): its request rows and run totals
        self.records = collections.deque(maxlen=500)
        self.totals = {"requests": 0, "prompt_tokens": 0, "reused": 0, "output_tokens": 0, "prompt_ms": 0.0,
                       "decode_ms": 0.0, "since": self.started}
        self.ids = itertools.count(1)

    def enqueue(self):
        with self.lock:
            self.waiting += 1

    def begin(self, prompt_tokens: int, max_tokens: int | None = None):
        with self.lock:
            self.waiting -= 1
            self.current = {"prompt_tokens": prompt_tokens, "generated": 0, "start": time.time(), "first": None, "last": None,
                            "max_tokens": max_tokens, "reused": 0, "prompt_ms": 0.0, "decode_ms": 0.0, "round_first": None}

    def token(self):
        with self.lock:
            c = self.current
            c["generated"] += 1
            c["round_generated"] += 1
            c["last"] = time.time()
            if c["first"] is None:
                c["first"] = c["last"]
            if c["round_first"] is None:
                c["round_first"] = c["last"]

    def prompt(self, count: int):
        with self.lock:
            self.current["prompt_tokens"] += count
            self.current["round_prompt"] = count
            self.current["round_generated"] = 0
            self.current["round_first"] = None

    def engine_done(self, done: dict | None):
        """One model turn's engine figures (its DONE line): the prompt and decode times and the cached prefix."""
        if not done:
            return
        with self.lock:
            c = self.current
            if c is not None:
                for k in ("reused", "prompt_ms", "decode_ms"):
                    c[k] += done.get(k) or 0

    def end(self, finish: str):
        with self.lock:
            c, self.current = self.current, None
            if c is None:
                return
            now = time.time()
            n = c["generated"]
            rate = (n - 1) / (c["last"] - c["first"]) if n > 1 and c["last"] > c["first"] else None
            self.requests += 1
            self.errors += finish == "error"
            self.prompt_tokens += c["prompt_tokens"]
            self.generated_tokens += n
            self.context_used = c.get("round_prompt", c["prompt_tokens"]) + c.get("round_generated", n)
            self.history.appendleft({"finished": now, "prompt_tokens": c["prompt_tokens"], "generated": n,
                                     "prompt_s": (c["first"] or now) - c["start"], "tok_s": rate, "finish": finish})
            self.records.append({"id": next(self.ids), "time": now, "finish": "disconnect" if finish == "disconnected" else finish,
                                 "prompt_tokens": c["prompt_tokens"], "reused": c["reused"], "output_tokens": n,
                                 "prompt_ms": c["prompt_ms"] or None,
                                 "decode_tok_s": n / (c["decode_ms"] / 1000) if c["decode_ms"] > 0 and n else rate,
                                 "duration_s": now - c["start"], "gen": 1})
            t = self.totals
            t["requests"] += 1
            t["prompt_tokens"] += c["prompt_tokens"]
            t["reused"] += c["reused"]
            t["output_tokens"] += n
            t["prompt_ms"] += c["prompt_ms"]
            t["decode_ms"] += c["decode_ms"]

    def live_rate(self) -> float | None:
        """The running model turn's decode speed (tok/s), None while it reads its prompt or nothing runs."""
        with self.lock:
            c = self.current
            if not c or c.get("round_first") is None or c.get("round_generated", 0) < 2 or c["last"] <= c["round_first"]:
                return None
            return (c["round_generated"] - 1) / (c["last"] - c["round_first"])

    def metrics(self, model: str, telemetry=None, all_requests: bool = False) -> dict:
        """GET /metrics in the shape the Strata web app's Monitor tab reads (serve/server.py Service.metrics)."""
        rate = self.live_rate()
        now = time.time()
        with self.lock:
            c = self.current
            state = "idle" if c is None else "reading" if c.get("round_first") is None else "generating"
            live = {"state": state, "queued": self.waiting, "phase": None,
                    "prompt_tokens": c.get("round_prompt") if c else None, "prompt_read": None, "prompt_total": None,
                    "generated": c["generated"] if c else None, "max_tokens": c["max_tokens"] if c else None,
                    "elapsed_s": round(now - c["start"], 1) if c else None,
                    "tok_s": round(rate, 1) if rate is not None else None,
                    "tok_s_mean": round(rate, 1) if rate is not None else None,
                    "prefill_tok_s_mean": None, "reused": None}
            records = list(self.records)[::-1]
            totals = dict(self.totals)
        tel = telemetry.snapshot() if telemetry else {"now": {}, "history": {}, "static": {}}
        return {"engine": {"model": model, "max_context": self.max_context, "images": False, "gen": 1,
                           "kv_type": self.kv_type},
                "live": live, "requests": records if all_requests else records[:12], "requests_kept": len(records),
                "totals": totals, "hardware": tel["now"], "hardware_static": tel["static"], "history": tel["history"],
                "time": now}

    def snapshot(self) -> dict:
        with self.lock:
            now = time.time()
            c = self.current
            cur = None
            if c:
                rate = (c["generated"] - 1) / (c["last"] - c["first"]) if c["generated"] > 1 and c["last"] > c["first"] else None
                cur = {"prompt_tokens": c["prompt_tokens"], "generated": c["generated"], "elapsed": now - c["start"], "tok_s": rate}
            mem = None
            try:
                mem = available_memory_mib()
            except OSError as e:
                print(f"Gemma 4 monitor: cannot read available memory: {e}", file=sys.stderr, flush=True)
            return {"uptime": now - self.started, "waiting": self.waiting, "requests": self.requests, "errors": self.errors,
                    "kv_type": self.kv_type,
                    "prompt_tokens": self.prompt_tokens, "generated_tokens": self.generated_tokens,
                    "context_used": self.context_used, "max_context": self.max_context, "current": cur,
                    "history": list(self.history), "gpu": gpu_info(),
                    "load": list(os.getloadavg()) if hasattr(os, "getloadavg") else [],
                    "mem_available_mib": mem}


def available_memory_mib() -> float | None:
    if os.name == "nt":
        from ctypes import wintypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", wintypes.DWORD), ("load", wintypes.DWORD),
                        *[(name, ctypes.c_ulonglong) for name in
                          ("total_phys", "avail_phys", "total_page", "avail_page", "total_virtual", "avail_virtual", "extended")]]

        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(MemoryStatus)]
        kernel.GlobalMemoryStatusEx.restype = wintypes.BOOL
        if not kernel.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise ctypes.WinError(ctypes.get_last_error())
        return status.avail_phys / 1048576
    if Path("/proc/meminfo").is_file():
        with open("/proc/meminfo", encoding="ascii") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024
    return None


IMAGE_MARK = "<|image|>"   # where the chat template puts a picture


class Vision:
    """Pictures through strata-gemma4-vision (the vision tower on the CPU), remembered by the picture's hash."""

    def __init__(self, helper: str, text_gguf: str, mmproj: str, threads: int):
        self.helper, self.text_gguf, self.mmproj, self.threads = helper, text_gguf, mmproj, threads
        self.cache = Path(tempfile.gettempdir()) / "gemma4-vision-cache"
        self.cache.mkdir(exist_ok=True)
        self.lock = threading.Lock()

    def segments(self, data: bytes):
        """[("t", [token ids]) | ("e", count, n_embd, key, float bytes)] for one picture."""
        digest = hashlib.sha256(data).hexdigest()
        out = self.cache / f"{digest}.emb"
        with self.lock:
            if not out.exists():
                src = self.cache / f"{digest}.img"
                src.write_bytes(data)
                tmp = self.cache / f"{digest}.part"
                try:
                    run = subprocess.run([self.helper, self.text_gguf, self.mmproj, str(src), str(tmp), str(self.threads)],
                                         capture_output=True, text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
                    if run.returncode != 0 or not tmp.exists():
                        raise ValueError("the picture could not be read: " + (run.stderr.strip().splitlines() or ["?"])[-1])
                    tmp.rename(out)
                finally:
                    src.unlink(missing_ok=True)
                    tmp.unlink(missing_ok=True)
        raw = out.read_bytes()
        key = int(digest[:16], 16)
        n, pos, segs = struct.unpack_from("<I", raw, 4)[0], 8, []
        for _ in range(n):
            kind, count = struct.unpack_from("<II", raw, pos)
            pos += 8
            if kind == 0:
                segs.append(("t", list(struct.unpack_from(f"<{count}i", raw, pos))))
                pos += 4 * count
            else:
                ne = struct.unpack_from("<I", raw, pos)[0]
                pos += 4
                segs.append(("e", count, ne, key, raw[pos:pos + 4 * count * ne]))
                pos += 4 * count * ne
        return segs


def image_bytes(url: str) -> bytes:
    if url.startswith("data:"):
        try:
            return base64.b64decode(url.split(",", 1)[1])
        except (IndexError, ValueError) as e:
            raise ValueError(f"a picture is not valid base64: {e}")
    if url.startswith(("http://", "https://")):
        with urllib.request.urlopen(url, timeout=20) as r:
            return r.read(32 << 20)
    raise ValueError("a picture must be a data: or http(s): URL")


def message_images(messages: list[dict]) -> list[bytes]:
    """The pictures of the messages, in the order the template writes its <|image|> markers."""
    out = []
    for m in messages:
        content = m.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") in ("image_url", "image"):
                    ref = part.get("image_url") or part.get("source") or {}
                    out.append(image_bytes(ref.get("url", "") if isinstance(ref, dict) else str(ref)))
    return out


def write_prompt(path: str, pieces: list) -> int:
    """The prompt file the engine reads (G4P1); the number of positions it holds."""
    total = 0
    with open(path, "wb") as f:
        f.write(b"G4P1" + struct.pack("<I", len(pieces)))
        for p in pieces:
            if p[0] == "t":
                f.write(struct.pack("<II", 0, len(p[1])) + struct.pack(f"<{len(p[1])}i", *p[1]))
                total += len(p[1])
            else:
                f.write(struct.pack("<IIIQ", 1, p[1], p[2], p[3]) + p[4])
                total += p[1]
    return total


class Engine:
    """`strata --serve` as a child process, one request at a time."""

    def __init__(self, strata: str, model: str, max_context: int, extra: list[str]):
        self.max_context = max_context
        self.proc = lifeline.popen(
            [strata, "--native", model, "--serve", "--max-context", str(max_context), *extra],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8", bufsize=1)
        ready = self.proc.stdout.readline()
        if not ready.startswith("READY"):
            self.close()
            raise RuntimeError(f"the engine did not start: {ready!r}")
        self.lock = threading.Lock()

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                print("Gemma 4 engine did not terminate in 10 seconds; killing it", file=sys.stderr, flush=True)
                self.proc.kill()
                self.proc.wait()
        self.proc.stdin.close()
        self.proc.stdout.close()
        lifeline.release(self.proc)

    def generate(self, ids: list[int] | None, max_new: int, sampling: dict, prompt_file: str | None = None):
        """Yields token ids; the caller holds self.lock.  Closing the generator cancels the reply."""
        keys = " ".join(f"{k}={v}" for k, v in sampling.items())
        self.last_done = None
        if prompt_file:
            line = f"GENE {max_new} {keys} {prompt_file}"
        else:
            line = f"GEN {max_new} {keys} {','.join(map(str, ids))}"
        self.proc.stdin.write(line.replace("  ", " ") + "\n")
        self.proc.stdin.flush()
        done = False
        try:
            for line in self.proc.stdout:
                if line.startswith("T "):
                    yield int(line.split()[1])
                elif line.startswith("ERR"):
                    done = True
                    raise RuntimeError(line.strip())
                elif line.startswith("DONE"):
                    done = True
                    fields = line.split()
                    if len(fields) < 6 or fields[5] == "error":
                        raise RuntimeError(f"the engine failed: {line.strip()}")
                    self.last_done = self._done_figures(fields)
                    return
            done = True
            raise RuntimeError(f"the engine exited during generation (exit code {self.proc.poll()})")
        finally:
            if not done and self.proc.poll() is None:   # cancel and drain before another request can use the engine
                self.proc.stdin.write("STOP\n")
                self.proc.stdin.flush()
                for line in self.proc.stdout:
                    if line.startswith(("DONE", "ERR")):
                        if line.startswith("DONE"):
                            self.last_done = self._done_figures(line.split())
                        break

    @staticmethod
    def _done_figures(fields: list[str]) -> dict | None:
        # DONE produced total prompt_ms decode_ms finish 0 0 reused 0 0 0 0 0.0 fresh 0
        try:
            return {"prompt_ms": float(fields[3]), "decode_ms": float(fields[4]),
                    "reused": int(fields[8]) if len(fields) > 8 else 0}
        except (IndexError, ValueError):
            return None


def prepare_prompt(tok: Tokenizer, template: ChatTemplate, messages: list[dict], tools: list[dict] | None,
                   vision: Vision | None, thinking: bool = False):
    """(token ids or None, prompt file or None, positions, the thinking block the prompt leaves open).  The last is the
    template's own opener (after a tool response with thinking on it ends in "<|channel>thought\\n"): the reply goes on
    inside that block, so it is read as if the reply began with it."""
    text = template.render(messages, tools, enable_thinking=thinking)
    at = text.rfind(CHANNEL_OPEN)
    opened = text[at:] if at >= 0 and at > text.rfind(CHANNEL_CLOSE) else ""
    images = message_images(messages)
    if not images:
        ids = tok.encode(text, parse_special=True)
        return ids, None, len(ids), opened
    if vision is None:
        raise ValueError("pictures are not available: no vision projector (mmproj) was found")
    texts = text.split(IMAGE_MARK)
    if len(texts) != len(images) + 1:
        raise ValueError("the pictures do not match the template's markers")
    pieces = []
    for i, t in enumerate(texts):
        if t:
            pieces.append(("t", tok.encode(t, parse_special=True)))
        if i < len(images):
            pieces.extend(vision.segments(images[i]))
    fd, path = tempfile.mkstemp(prefix="gemma4-prompt-", suffix=".bin")
    os.close(fd)
    try:
        count = write_prompt(path, pieces)
    except (OSError, ValueError):
        os.unlink(path)
        raise
    return None, path, count, opened


THINKING_OFF = {"none", "off", "minimal", "disabled", "false"}
THINKING_ON = {"low", "medium", "high", "xhigh", "max", "maximum"}


def thinking_requested(req: dict) -> bool:
    """Gemma's thinking (the template's enable_thinking): chat_template_kwargs.enable_thinking, else reasoning_effort
    (the Strata web app sends none/low/medium/high).  Off when neither is given."""
    kwargs = req.get("chat_template_kwargs")
    if isinstance(kwargs, dict) and isinstance(kwargs.get("enable_thinking"), bool):
        return kwargs["enable_thinking"]
    effort = req.get("reasoning_effort")
    if effort is None or effort == "" or effort is False:
        return False
    key = str(effort).strip().lower()
    if key in THINKING_OFF:
        return False
    if key in THINKING_ON:
        return True
    raise ValueError(f"unknown reasoning effort {effort!r}: use none, low, medium or high")


def chat_events(engine: Engine, tok: Tokenizer, template: ChatTemplate, stop_ids: tuple, req: dict,
                stats: Stats, vision: Vision | None = None, hub: McpHub | None = None):
    messages = list(req["messages"])
    if not messages or not all(isinstance(m, dict) for m in messages):
        raise ValueError("messages must be a non-empty array of message objects")
    # no max_tokens: until the reply ends or the context is full (as the Strata server does; its web app sends none)
    limit_given = req.get("max_tokens", req.get("max_completion_tokens"))
    max_new = int(limit_given) if limit_given is not None else engine.max_context
    if max_new < 1:
        raise ValueError("max_tokens must be positive")
    sampling = {"temperature": float(req.get("temperature", 0.7))}
    for key, convert in (("top_p", float), ("top_k", int), ("seed", int)):
        if req.get(key) is not None:
            sampling[key] = convert(req[key])
    # Gemma's own generation config uses top_k 64; without a limit the engine sorts the whole 262k vocabulary per token
    sampling.setdefault("top_k", DEFAULT_TOP_K)
    if not math.isfinite(sampling["temperature"]) or sampling["temperature"] < 0:
        raise ValueError("temperature must be finite and non-negative")
    if "top_p" in sampling and not 0 < sampling["top_p"] <= 1:
        raise ValueError("top_p must be in (0, 1]")
    if sampling.get("top_k", 0) < 0 or sampling.get("seed", 0) < 0:
        raise ValueError("top_k and seed must be non-negative")
    tools = req.get("tools") or []
    if not isinstance(tools, list):
        raise ValueError("tools must be an array")
    client_names = {t["function"]["name"] for t in tools}
    use_mcp = bool(req.get("strata_mcp", hub is not None and not tools))
    progress = bool(req.get("strata_progress")) and bool(req.get("stream"))
    # the Strata web app's tool cards: call / result events as the `strata_mcp` field of a chunk (only when it asks)
    mcp_events = req.get("strata_mcp") is True and bool(req.get("stream"))
    thinking = thinking_requested(req)
    owned = set()
    rounds = 0
    if use_mcp:
        if hub is None:
            raise ValueError("strata_mcp requires --mcp-config")
        if progress:
            yield {"progress": {"phase": "preparing_tools"}}
        hub.wait(float(hub.settings["start_timeout_s"]))
        owned = set(hub.routes()) - client_names
        tools = tools + [{"type": "function", "function": t} for t in hub.template_tools(exclude=client_names)]
        if not tools:
            raise RuntimeError("no MCP tools are available; inspect /mcp for startup errors")
        rounds = int(hub.settings["max_rounds"])
    finish = "error"
    prompt_tokens = completion_tokens = 0
    if progress:
        yield {"progress": {"phase": "queued"}}
    stats.enqueue()
    with engine.lock:
        stats.begin(0, max_new if limit_given is not None else None)
        try:
            for turn in range(rounds + 1):
                ids, prompt_file, n_prompt, opened = prepare_prompt(tok, template, messages, tools or None, vision,
                                                                    thinking)
                try:
                    room = engine.max_context - n_prompt
                    if room < 1:
                        raise ValueError(f"the prompt ({n_prompt} tokens) does not fit the context ({engine.max_context})")
                    limit = min(max_new, room)
                    prompt_tokens += n_prompt
                    stats.prompt(n_prompt)
                    if turn == 0:
                        yield {"delta": {"role": "assistant", "content": ""}}
                    if progress:
                        yield {"progress": {"phase": "prompt", "round": turn + 1, "prompt_tokens": n_prompt}}
                    reply = []
                    shown = 0
                    shown_reasoning = 0
                    last_phase = None
                    finish = "length"
                    gen = engine.generate(ids, limit, sampling, prompt_file)
                    try:
                        for token in gen:
                            stats.token()
                            completion_tokens += 1
                            if token in stop_ids:
                                finish = "stop"
                                break
                            reply.append(token)
                            raw = opened + tok.decode(reply)
                            if progress:
                                phase = "thinking" if raw.rfind(CHANNEL_OPEN) > raw.rfind(CHANNEL_CLOSE) else "generating"
                                if phase != last_phase:
                                    yield {"progress": {"phase": phase}}
                                    last_phase = phase
                            if raw.endswith("\ufffd"):
                                continue
                            if thinking:
                                thought = reasoning_text(raw)
                                if len(thought) > shown_reasoning:
                                    yield {"delta": {"reasoning_content": thought[shown_reasoning:]}}
                                    shown_reasoning = len(thought)
                            text = strip_channels(raw)
                            upto = safe_prefix_len(text)
                            if upto > shown:
                                yield {"delta": {"content": text[shown:upto]}}
                                shown = upto
                    finally:
                        gen.close()
                        stats.engine_done(getattr(engine, "last_done", None))
                finally:
                    if prompt_file:
                        os.unlink(prompt_file)
                if thinking:
                    thought = reasoning_text(opened + tok.decode(reply), final=True)
                    if len(thought) > shown_reasoning:
                        yield {"delta": {"reasoning_content": thought[shown_reasoning:]}}
                text = strip_channels(opened + tok.decode(reply))
                content, calls = split_tool_calls(text) if tools else (text, [])
                if len(content) > shown:
                    yield {"delta": {"content": content[shown:]}}
                tool_calls = [{"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                               "function": {"name": n, "arguments": json.dumps(a, ensure_ascii=False)}} for n, a in calls]
                if use_mcp and any(n not in owned and n not in client_names for n, _ in calls):
                    raise RuntimeError("the model requested an unregistered MCP tool")
                if calls and use_mcp and all(n in owned for n, _ in calls):
                    if turn >= rounds:
                        raise RuntimeError(f"MCP tool limit reached ({rounds} rounds)")
                    messages.append({"role": "assistant", "content": content or "", "tool_calls": tool_calls})
                    for call, (tool, arguments) in zip(tool_calls, calls):
                        if progress:
                            yield {"progress": {"phase": "tool_start", "call_id": call["id"], "name": tool}}
                        if mcp_events:
                            route = hub.routes().get(tool)
                            server, member = route if isinstance(route, tuple) and len(route) == 2 else (None, tool)
                            yield {"mcp": {"event": "call", "id": call["id"], "name": tool,
                                           "server": getattr(server, "name", None), "tool": member,
                                           "arguments": arguments, "round": turn + 1}}
                        result = hub.call(tool, arguments)
                        print(f"Gemma 4 MCP {tool}: {'ok' if result['ok'] else 'error'} ({result['ms']} ms)",
                              file=sys.stderr, flush=True)
                        if progress:
                            yield {"progress": {"phase": "tool_end", "call_id": call["id"], "name": tool,
                                                "ok": result["ok"], "ms": result["ms"]}}
                        if mcp_events:
                            yield {"mcp": {"event": "result", "id": call["id"], "ok": result["ok"],
                                           "text": result["text"], "chars": result.get("chars", len(result["text"])),
                                           "truncated": bool(result.get("truncated")), "ms": result["ms"],
                                           **({"images": result["images"], "vision": False} if result.get("images") else {})}}
                        messages.append({"role": "tool", "tool_call_id": call["id"], "name": tool,
                                         "content": result["text"]})
                    continue
                if tool_calls:
                    finish = "tool_calls"
                    yield {"delta": {"tool_calls": tool_calls}}
                yield {"delta": {}, "finish_reason": finish,
                       "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                                 "total_tokens": prompt_tokens + completion_tokens}}
                return
        except GeneratorExit:
            finish = "disconnected"
            raise
        except (ValueError, KeyError, TypeError, OSError, RuntimeError):
            finish = "error"
            raise
        finally:
            stats.end(finish)


def make_handler(engine: Engine, tok: Tokenizer, template: ChatTemplate, stop_ids: tuple, name: str, stats: Stats,
                 vision: Vision | None, hub: McpHub | None = None, telemetry=None, web: Path | None = STRATA_WEB):
    """`web`: the Strata web app's folder (serve/web), served at / when it is there; the small page stays at /simple."""
    web_types = {".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".svg": "image/svg+xml"}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def handle(self):
            try:
                super().handle()
            except ConnectionError as e:
                self.log_message("client disconnected: %s", e)

        def log_message(self, fmt, *args):
            print(f"{self.address_string()} {fmt % args}", file=sys.stderr, flush=True)

        def _send(self, code: int, body: bytes, ctype: str = "application/json"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj):
            self._send(code, json.dumps(obj, ensure_ascii=False).encode())

        def _error(self, code: int, msg: str):
            self._json(code, {"error": {"message": msg, "type": "invalid_request_error"}})

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _route(self) -> str:
            """The path without its query, with the /v1 prefix optional or repeated (clients differ on the base URL)."""
            path = self.path.split("?", 1)[0].rstrip("/") or "/"
            if path.startswith(("/v1/", "/chat/", "/models")):
                path = "/v1/" + re.sub(r"^(/v1)*/", "", path)
            return path

        def _web_file(self, path: str) -> bool:
            """The Strata web app's own files: /web/<file>.css|js|svg, its translations and KaTeX, and /fonts/*.woff2."""
            if web is None:
                return False
            if path.startswith(("/web/locales/", "/web/vendor/")):
                sub = subtree_file(path, web)
                if sub is None:
                    self._error(404, "not found")
                else:
                    self._send(200, sub[0].read_bytes(), sub[1])
                return True
            for prefix, folder, types in (("/web/", web, web_types), ("/fonts/", web / "fonts", {".woff2": "font/woff2"})):
                if path.startswith(prefix):
                    name = path[len(prefix):]
                    f = folder / name
                    ctype = types.get(os.path.splitext(name)[1])
                    if any(c in name for c in "/\\:%\0") or ".." in name or not ctype or not f.is_file():
                        self._error(404, "not found")
                    else:
                        self._send(200, f.read_bytes(), ctype)
                    return True
            return False

        def do_GET(self):
            path = self._route()
            simple = PAGE.replace("MCP_ENABLED", json.dumps(hub is not None)).encode()
            if path in ("/", "/index.html"):
                index = web / "index.html" if web else None
                if index and index.is_file():
                    self._send(200, index.read_bytes(), "text/html; charset=utf-8")
                else:
                    self._send(200, simple, "text/html; charset=utf-8")
            elif path == "/simple":
                self._send(200, simple, "text/html; charset=utf-8")
            elif self._web_file(path):
                pass
            elif path == "/monitor":
                self._send(200, MONITOR.encode(), "text/html; charset=utf-8")
            elif path == "/status":
                self._json(200, stats.snapshot())
            elif path == "/metrics":
                self._json(200, stats.metrics(name, telemetry, all_requests="requests=all" in self.path))
            elif path == "/settings":
                self._json(200, {"shared": False, "defaults": None})
            elif path == "/mcp":
                self._json(200, hub.status() if hub else {"servers": [], "tools": 0})
            elif path == "/v1/models":
                self._json(200, {"object": "list", "data": [{"id": name, "object": "model", "owned_by": "strata"}]})
            elif path in ("/health", "/healthz", "/api/health"):
                self._json(200, {"status": "ok", "model": name, "max_context": engine.max_context,
                                 "images": vision is not None, "image_generation": False, "api_key": False,
                                 "loaded": True, "service": "strata-gemma4"})
            else:
                self._error(404, "not found")

        def do_POST(self):
            path = self._route()
            if path in ("/load", "/unload", "/settings"):
                return self._json(409, {"error": {"message": "the Gemma 4 server keeps its model loaded and has no shared "
                                                             "settings; start or stop it with its launcher",
                                                  "type": "invalid_request_error"}})
            if path != "/v1/chat/completions":
                return self._error(404, "not found")
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                if not isinstance(req, dict) or not isinstance(req.get("messages"), list):
                    raise ValueError("expected an object containing a messages array")
                events = chat_events(engine, tok, template, stop_ids, req, stats, vision, hub)
                first = next(events)
            except (ValueError, KeyError, TypeError, OSError) as e:
                return self._error(400, f"bad request: {e}")
            except RuntimeError as e:
                print(f"Gemma 4 request failed: {e}", file=sys.stderr, flush=True)
                return self._json(500, {"error": {"message": str(e), "type": "server_error"}})
            cid, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())
            stream = bool(req.get("stream"))

            def chunk(delta, finish=None):
                return {"id": cid, "object": "chat.completion.chunk", "created": created, "model": name,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

            def emit(obj):
                data = ("data: " + (obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)) + "\n\n").encode()
                self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
                self.wfile.flush()

            try:
                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.end_headers()
                content = ""
                reasoning = ""
                tool_calls = []
                final = None
                for event in itertools.chain((first,), events):
                    if "progress" in event:
                        if stream:
                            emit({**chunk({}), "choices": [], "strata_progress": event["progress"]})
                        continue
                    if "mcp" in event:
                        if stream:
                            emit({**chunk({}), "strata_mcp": event["mcp"]})
                        continue
                    delta = event["delta"]
                    content += delta.get("content", "")
                    reasoning += delta.get("reasoning_content", "")
                    if delta.get("tool_calls"):
                        tool_calls = delta["tool_calls"]
                        delta = {"tool_calls": [{"index": i, **c} for i, c in enumerate(tool_calls)]}
                    if event.get("finish_reason"):
                        final = event
                    if stream:
                        out = chunk(delta, event.get("finish_reason"))
                        if event.get("usage"):
                            out["usage"] = event["usage"]   # the Strata web app's token count and speed line
                        emit(out)
                if stream:
                    emit("[DONE]")
                    self.wfile.write(b"0\r\n\r\n")
                else:
                    message = {"role": "assistant", "content": content or None}
                    if reasoning:
                        message["reasoning_content"] = reasoning
                    if tool_calls:
                        message["tool_calls"] = tool_calls
                    self._json(200, {"id": cid, "object": "chat.completion", "created": created, "model": name,
                                     "choices": [{"index": 0, "message": message, "finish_reason": final["finish_reason"]}],
                                     "usage": final["usage"]})
            except ConnectionError as e:
                print(f"Gemma 4 client disconnected: {e}", file=sys.stderr, flush=True)
            except (RuntimeError, ValueError, KeyError, TypeError, OSError) as e:
                print(f"Gemma 4 request failed: {e}", file=sys.stderr, flush=True)
                if stream:
                    emit({"error": {"message": str(e), "type": "server_error"}})
                    emit("[DONE]")
                    self.wfile.write(b"0\r\n\r\n")
                else:
                    self._json(500, {"error": {"message": str(e), "type": "server_error"}})
            finally:
                events.close()
    return Handler


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--strata", default=str(Path(__file__).resolve().parents[2] / "build-gemma4-win" / "bin" /
                                         ("strata-gemma4.exe" if os.name == "nt" else "strata-gemma4")))
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8088)
    ap.add_argument("--max-context", type=int, default=131072)
    ap.add_argument("--kv-type", choices=("q4_0", "q8_0", "f16"), default="q4_0")
    ap.add_argument("--name", default="gemma-4-26b-a4b")
    ap.add_argument("--mmproj", default=None, help="the vision projector GGUF (default: mmproj-*.gguf beside the model)")
    ap.add_argument("--vision-threads", type=int, default=4)
    ap.add_argument("--mcp-config")
    ap.add_argument("--mcp-max-rounds", type=int, default=60)
    args, engine_args = ap.parse_known_args()   # remaining options go to the engine (--no-gpu, --threads, ...)
    engine_args += ["--kv-type", args.kv_type]

    tok = Tokenizer.from_gguf(args.model)
    template = ChatTemplate(GGUFFile(Path(args.model)).metadata["tokenizer.chat_template"])
    stop_ids = tuple(tok.encode(t, parse_special=True)[0] for t in STOP_TOKENS)
    if "--stop-ids" not in engine_args:
        engine_args += ["--stop-ids", ",".join(map(str, stop_ids))]
    hub = hub_from_config({"mcp": {"max_rounds": args.mcp_max_rounds, "timeout_s": 120,
                                  "max_result_chars": 30000, "image_results": False}}, args.mcp_config)
    engine = httpd = None
    try:
        if hub:
            hub.start()
        engine = Engine(args.strata, args.model, args.max_context, engine_args)
        mmproj = args.mmproj or next(iter(sorted(Path(args.model).parent.glob("mmproj-gemma-4-26B*.gguf"))), None)
        helper_dir = Path(args.strata).resolve().parent
        helper_name = "strata-gemma4-vision.exe" if os.name == "nt" else "strata-gemma4-vision"
        helper = helper_dir / "gemma4-vision" / helper_name if os.name == "nt" else helper_dir / helper_name
        if not helper.is_file():
            helper = helper_dir / helper_name
        vision = Vision(str(helper), args.model, str(mmproj), args.vision_threads) if mmproj and helper.exists() else None
        print("pictures:", f"on ({Path(mmproj).name})" if vision else "off (no mmproj or no strata-gemma4-vision)", flush=True)
        stats = Stats(args.max_context, args.kv_type)
        telemetry = None
        try:
            from serve.telemetry import Telemetry
            telemetry = Telemetry(extra=lambda: {"tok_s": stats.live_rate() or 0.0, "prefill_tok_s_mean": 0.0})
        except Exception as e:  # noqa: BLE001 - the Monitor tab is optional; the API must start without it
            print(f"Gemma 4 server: hardware readings are off ({e})", file=sys.stderr, flush=True)
        httpd = ThreadingHTTPServer((args.host, args.port), make_handler(engine, tok, template, stop_ids, args.name,
                                                                       stats, vision, hub, telemetry))
        httpd.daemon_threads = True
        print(f"Gemma 4 server on http://{args.host}:{args.port}/ (Strata web app; OpenAI API: /v1/chat/completions, "
              "simple page: /simple, monitor: /monitor)", flush=True)
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if httpd:
            httpd.server_close()
        if telemetry:
            telemetry.close()
        if engine:
            engine.close()
        if hub:
            hub.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
