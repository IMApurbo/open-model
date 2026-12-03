#!/usr/bin/env bash
# lowllm-api-patch.sh - adds Anthropic-compatible, stateless, large-context API to lowllm
set -euo pipefail
LOWLLM_HOME="${LOWLLM_HOME:-$HOME/.lowllm}"
CLI="$LOWLLM_HOME/bin/lowllm"
[[ -f "$CLI" ]] || { echo "lowllm not found at $CLI (run the installer first)"; exit 1; }
command -v python3 >/dev/null || { echo "python3 is required"; exit 1; }
tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT

# ---------------------------------------------------------------- gguf_info --
cat > "$LOWLLM_HOME/bin/gguf_info.py" <<'GGUF_EOF'
#!/usr/bin/env python3
"""Read GGUF metadata and pick a context size that fits the RAM budget.
Prints: <ctx> <trained_ctx> <kv_cache_MB>"""
import argparse, struct

T = {0:('B',1),1:('b',1),2:('H',2),3:('h',2),4:('I',4),5:('i',4),
     6:('f',4),7:('?',1),10:('Q',8),11:('q',8),12:('d',8)}

def rd(f, t):
    if t == 8:
        n, = struct.unpack('<Q', f.read(8)); return f.read(n).decode('utf-8', 'replace')
    if t == 9:
        et, = struct.unpack('<I', f.read(4)); n, = struct.unpack('<Q', f.read(8))
        if et in T:
            c, sz = T[et]
            if n > 4096:
                f.seek(sz * n, 1); return None
            return list(struct.unpack('<%d%s' % (n, c), f.read(sz * n)))
        for _ in range(n): rd(f, et)
        return None
    c, sz = T[t]; return struct.unpack('<' + c, f.read(sz))[0]

def read_kv(path):
    kv = {}
    with open(path, 'rb') as f:
        if f.read(4) != b'GGUF': raise SystemExit(1)
        f.read(4); f.read(8); nkv, = struct.unpack('<Q', f.read(8))
        for _ in range(nkv):
            kl, = struct.unpack('<Q', f.read(8)); key = f.read(kl).decode()
            if key.startswith('tokenizer.') and any(k.endswith('.block_count') for k in kv) \
               and any(k.endswith('.context_length') for k in kv):
                break
            t, = struct.unpack('<I', f.read(4)); kv[key] = rd(f, t)
    return kv

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model'); ap.add_argument('--kv', default='f16')
    ap.add_argument('--mode', default='auto')
    ap.add_argument('--avail-mb', type=int, default=2048)
    ap.add_argument('--total-mb', type=int, default=4096)
    a = ap.parse_args()
    kv = read_kv(a.model)
    arch = kv.get('general.architecture', 'llama')
    g = lambda k, d=None: kv.get('%s.%s' % (arch, k), d)
    trained = int(g('context_length', 4096)); L = int(g('block_count', 32))
    E = int(g('embedding_length', 4096))

    def per_layer(x, d):
        if isinstance(x, list) and x: return (x + [x[-1]] * L)[:L]
        return [x if x is not None else d] * L
    Hl = per_layer(g('attention.head_count', 32), 32)
    hk = g('attention.head_count_kv')
    HKl = per_layer(hk, 0) if hk is not None else Hl
    kl = int(g('attention.key_length') or E // max(max(Hl), 1))
    vl = int(g('attention.value_length') or kl)
    elems = sum(h * (kl + vl) for h in HKl)
    bpe = {'f16': 2.0, 'f32': 4.0, 'q8_0': 34/32, 'q4_0': 18/32, 'q4_1': 20/32,
           'q5_0': 22/32, 'q5_1': 24/32}.get(a.kv, 2.0)
    per_tok = max(elems * bpe, 1.0)

    if a.mode.isdigit():
        ctx = int(a.mode)
    elif a.mode in ('max', 'model'):
        ctx = trained
    else:
        budget = max(0.5 * a.avail_mb, 0.25 * a.total_mb) * 1048576
        ctx = min(trained, int(budget / per_tok))
        ctx = max(ctx // 256 * 256, min(2048, trained))
    print(ctx, trained, int(ctx * per_tok / 1048576))

main()
GGUF_EOF

# -------------------------------------------------------------------- proxy --
cat > "$LOWLLM_HOME/bin/anthropic_proxy.py" <<'PROXY_EOF'
#!/usr/bin/env python3
"""lowllm: Anthropic Messages API (+ transparent OpenAI/web-UI passthrough)
in front of llama-server. Stateless: nothing is stored between requests."""
import argparse, hmac, http.client, json, os, sys, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CFG = {}
HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te",
       "trailers", "transfer-encoding", "upgrade", "content-length", "host", "accept-encoding"}
STOP = {"stop": "end_turn", "length": "max_tokens", "tool_calls": "tool_use", "function_call": "tool_use"}
JSON_CT = {"Content-Type": "application/json"}

def log(*a): print("[api]", *a, file=sys.stderr, flush=True)
def new_id(p): return p + uuid.uuid4().hex[:24]

def text_of(c, sep=""):
    if c is None: return ""
    if isinstance(c, str): return c
    out = []
    for b in c:
        if isinstance(b, str): out.append(b)
        elif isinstance(b, dict):
            if b.get("type") == "text": out.append(b.get("text", ""))
            elif b.get("type") == "image": out.append("[image omitted: text-only model]")
    return sep.join(out)

def err_body(status, msg):
    et = {400: "invalid_request_error", 401: "authentication_error", 403: "permission_error",
          404: "not_found_error", 413: "request_too_large", 429: "rate_limit_error",
          503: "overloaded_error"}.get(status, "api_error")
    return {"type": "error", "error": {"type": et, "message": msg}}

def backend_msg(raw):
    try:
        j = json.loads(raw); e = j.get("error", j)
        return e.get("message", str(e)) if isinstance(e, dict) else str(e)
    except Exception:
        return raw.decode("utf-8", "replace")[:500]

def backend(method, path, body=None, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", CFG["backend_port"], timeout=None)
    conn.request(method, path, body=body, headers=headers or {})
    return conn, conn.getresponse()

def post_json(path, obj):
    conn, r = backend("POST", path, json.dumps(obj).encode(), JSON_CT)
    try:
        data = r.read()
        try: return r.status, json.loads(data)
        except ValueError: return r.status, data
    finally:
        conn.close()

# ------------------------------------------------- Anthropic -> OpenAI -------
def to_openai(body, stream):
    msgs = []
    sysm = text_of(body.get("system"), "\n\n")
    if sysm.strip(): msgs.append({"role": "system", "content": sysm})
    for m in body.get("messages", []):
        role = m.get("role", "user"); c = m.get("content")
        if isinstance(c, str):
            msgs.append({"role": role, "content": c}); continue
        c = c or []
        if role == "assistant":
            texts, calls = [], []
            for b in c:
                if b.get("type") == "text": texts.append(b.get("text", ""))
                elif b.get("type") == "tool_use":
                    calls.append({"id": b.get("id") or new_id("toolu_"), "type": "function",
                                  "function": {"name": b.get("name", ""),
                                               "arguments": json.dumps(b.get("input", {}))}})
            msg = {"role": "assistant", "content": "".join(texts)}
            if calls: msg["tool_calls"] = calls; msg["content"] = "".join(texts) or None
            msgs.append(msg)
        else:
            texts = []
            for b in c:
                t = b.get("type")
                if t == "tool_result":
                    out = text_of(b.get("content"), "\n")
                    if b.get("is_error"): out = "Error: " + out
                    msgs.append({"role": "tool", "tool_call_id": b.get("tool_use_id", ""), "content": out})
                elif t == "text": texts.append(b.get("text", ""))
                elif t == "image": texts.append("[image omitted: text-only model]")
            if texts: msgs.append({"role": "user", "content": "\n".join(texts)})
    p = {"messages": msgs, "stream": stream, "cache_prompt": CFG["cache_prompt"]}
    if body.get("max_tokens"): p["max_tokens"] = int(body["max_tokens"])
    for k in ("temperature", "top_p", "top_k"):
        if body.get(k) is not None: p[k] = body[k]
    if body.get("stop_sequences"): p["stop"] = body["stop_sequences"]
    tools = [t for t in (body.get("tools") or []) if t.get("name")]
    if tools:
        p["tools"] = [{"type": "function", "function": {
            "name": t["name"], "description": t.get("description", ""),
            "parameters": t.get("input_schema") or {"type": "object", "properties": {}}}} for t in tools]
        tc = body.get("tool_choice") or {}; ty = tc.get("type")
        if ty == "any": p["tool_choice"] = "required"
        elif ty == "none": p["tool_choice"] = "none"
        elif ty == "tool": p["tool_choice"] = {"type": "function", "function": {"name": tc.get("name")}}
        else: p["tool_choice"] = "auto"
    if stream: p["stream_options"] = {"include_usage": True}
    return p

# ------------------------------------------------- OpenAI -> Anthropic -------
def parse_args(s):
    try:
        v = json.loads(s) if isinstance(s, str) else s
        return v if isinstance(v, dict) else {}
    except Exception:
        return {}

def from_openai(r, model):
    ch = (r.get("choices") or [{}])[0]; msg = ch.get("message") or {}
    blocks = []
    if msg.get("content"): blocks.append({"type": "text", "text": msg["content"]})
    for tc in msg.get("tool_calls") or []:
        f = tc.get("function") or {}
        blocks.append({"type": "tool_use", "id": tc.get("id") or new_id("toolu_"),
                       "name": f.get("name", ""), "input": parse_args(f.get("arguments"))})
    if not blocks: blocks.append({"type": "text", "text": ""})
    stop = STOP.get(ch.get("finish_reason"), "end_turn")
    if any(b["type"] == "tool_use" for b in blocks): stop = "tool_use"
    u = r.get("usage") or {}
    return {"id": new_id("msg_"), "type": "message", "role": "assistant", "model": model,
            "content": blocks, "stop_reason": stop, "stop_sequence": None,
            "usage": {"input_tokens": u.get("prompt_tokens", 0),
                      "output_tokens": u.get("completion_tokens", 0)}}

def model_obj():
    n = CFG["model_name"]
    return {"type": "model", "id": n, "display_name": n, "created_at": "2024-01-01T00:00:00Z",
            "object": "model", "owned_by": "lowllm"}

class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"
    server_version = "lowllm"
    def log_message(self, fmt, *a): log(self.address_string(), fmt % a)

    def cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers",
                         "content-type, x-api-key, authorization, anthropic-version, anthropic-beta, "
                         "anthropic-dangerous-direct-browser-access")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

    def send_json(self, status, obj):
        data = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.cors(); self.end_headers(); self.wfile.write(data)

    def sse(self, event, data):
        self.wfile.write(("event: %s\ndata: %s\n\n" % (event, json.dumps(data))).encode())

    def authorized(self):
        key = CFG["api_key"]
        if not key: return True
        if hmac.compare_digest(self.headers.get("x-api-key", ""), key): return True
        return hmac.compare_digest(self.headers.get("Authorization", ""), "Bearer " + key)

    def route(self, method):
        path = self.path.split("?")[0]
        try:
            raw = b""
            if method == "POST":
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            if path != "/health" and not self.authorized():
                return self.send_json(401, err_body(401, "invalid x-api-key"))
            if method == "GET" and path == "/v1/models":
                m = model_obj()
                return self.send_json(200, {"object": "list", "data": [m], "has_more": False,
                                            "first_id": m["id"], "last_id": m["id"]})
            if method == "GET" and path.startswith("/v1/models/"):
                return self.send_json(200, model_obj())
            if method == "POST" and path == "/v1/messages": return self.messages(raw)
            if method == "POST" and path == "/v1/messages/count_tokens": return self.count_tokens(raw)
            return self.passthrough(method, raw)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except OSError as e:
            try: self.send_json(502, err_body(502, "backend unavailable: %s" % e))
            except Exception: pass

    def do_GET(self): self.route("GET")
    def do_POST(self): self.route("POST")
    def do_OPTIONS(self):
        self.send_response(204); self.cors(); self.send_header("Content-Length", "0"); self.end_headers()

    def messages(self, raw):
        try: body = json.loads(raw)
        except Exception: return self.send_json(400, err_body(400, "Invalid JSON body"))
        if not body.get("messages"):
            return self.send_json(400, err_body(400, "messages: field required"))
        stream = bool(body.get("stream"))
        model = body.get("model") or CFG["model_name"]
        conn, resp = backend("POST", "/v1/chat/completions",
                             json.dumps(to_openai(body, stream)).encode(), JSON_CT)
        try:
            if resp.status != 200:
                return self.send_json(resp.status, err_body(resp.status, backend_msg(resp.read())))
            if stream: self.stream_out(resp, model)
            else: self.send_json(200, from_openai(json.loads(resp.read()), model))
        finally:
            conn.close()

    def stream_out(self, resp, model):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.cors(); self.end_headers()
        self.sse("message_start", {"type": "message_start", "message": {
            "id": new_id("msg_"), "type": "message", "role": "assistant", "model": model,
            "content": [], "stop_reason": None, "stop_sequence": None,
            "usage": {"input_tokens": 0, "output_tokens": 0}}})
        st = {"idx": -1, "open": None}
        def close():
            if st["open"] is not None:
                self.sse("content_block_stop", {"type": "content_block_stop", "index": st["idx"]})
                st["open"] = None
        def start(kind, block):
            close(); st["idx"] += 1; st["open"] = kind
            self.sse("content_block_start", {"type": "content_block_start",
                                             "index": st["idx"], "content_block": block})
        tools = {}; finish = None; in_tok = out_tok = 0; saw_tool = False
        while True:
            line = resp.readline()
            if not line: break
            line = line.strip()
            if not line.startswith(b"data:"): continue
            d = line[5:].strip()
            if d == b"[DONE]": break
            try: j = json.loads(d)
            except ValueError: continue
            u, tm = j.get("usage"), j.get("timings")
            if u:
                in_tok = u.get("prompt_tokens", in_tok); out_tok = u.get("completion_tokens", out_tok)
            elif tm:
                in_tok = tm.get("prompt_n", in_tok); out_tok = tm.get("predicted_n", out_tok)
            for ch in j.get("choices") or []:
                dl = ch.get("delta") or {}
                if dl.get("content"):
                    if st["open"] != "text": start("text", {"type": "text", "text": ""})
                    self.sse("content_block_delta", {"type": "content_block_delta", "index": st["idx"],
                             "delta": {"type": "text_delta", "text": dl["content"]}})
                for tc in dl.get("tool_calls") or []:
                    oi = tc.get("index", 0); f = tc.get("function") or {}
                    if oi not in tools:
                        start("tool", {"type": "tool_use", "id": tc.get("id") or new_id("toolu_"),
                                       "name": f.get("name", ""), "input": {}})
                        tools[oi] = st["idx"]; saw_tool = True
                    if f.get("arguments"):
                        self.sse("content_block_delta", {"type": "content_block_delta", "index": tools[oi],
                                 "delta": {"type": "input_json_delta", "partial_json": f["arguments"]}})
                if ch.get("finish_reason"): finish = ch["finish_reason"]
        if st["idx"] < 0: start("text", {"type": "text", "text": ""})
        close()
        stop = "tool_use" if saw_tool else STOP.get(finish, "end_turn")
        self.sse("message_delta", {"type": "message_delta",
                 "delta": {"stop_reason": stop, "stop_sequence": None},
                 "usage": {"input_tokens": in_tok, "output_tokens": out_tok}})
        self.sse("message_stop", {"type": "message_stop"})

    def count_tokens(self, raw):
        try: body = json.loads(raw)
        except Exception: return self.send_json(400, err_body(400, "Invalid JSON body"))
        oa = to_openai(body, False); n = None
        try:
            s, r = post_json("/apply-template", {"messages": oa["messages"]})
            if s == 200 and isinstance(r, dict):
                s2, r2 = post_json("/tokenize", {"content": r.get("prompt", ""), "parse_special": True})
                if s2 == 200 and isinstance(r2, dict): n = len(r2.get("tokens", []))
        except Exception:
            pass
        if n is None: n = len(json.dumps(oa["messages"])) // 4
        self.send_json(200, {"input_tokens": n})

    def passthrough(self, method, raw):
        hdrs = {k: v for k, v in self.headers.items()
                if k.lower() not in HOP and k.lower() not in ("x-api-key", "authorization")}
        path = self.path
        if method == "POST" and raw and path.split("?")[0] in (
                "/v1/chat/completions", "/chat/completions", "/v1/completions", "/completion"):
            try:
                j = json.loads(raw)
                if isinstance(j, dict):
                    j.setdefault("cache_prompt", CFG["cache_prompt"]); raw = json.dumps(j).encode()
            except ValueError:
                pass
        conn, r = backend(method, path, raw or None, hdrs)
        try:
            self.send_response(r.status)
            for k, v in r.getheaders():
                if k.lower() not in HOP and not k.lower().startswith("access-control-"):
                    self.send_header(k, v)
            self.cors(); self.end_headers()
            while True:
                chunk = r.read1(8192)
                if not chunk: break
                self.wfile.write(chunk); self.wfile.flush()
        finally:
            conn.close()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--listen-host", default="127.0.0.1")
    ap.add_argument("--listen-port", type=int, default=8080)
    ap.add_argument("--backend-port", type=int, default=8081)
    ap.add_argument("--model-name", default="local-model")
    ap.add_argument("--cache-prompt", action="store_true")
    a = ap.parse_args()
    CFG.update(backend_port=a.backend_port, model_name=a.model_name,
               cache_prompt=bool(a.cache_prompt), api_key=os.environ.get("LOWLLM_API_KEY", ""))
    srv = ThreadingHTTPServer((a.listen_host, a.listen_port), H)
    srv.daemon_threads = True
    log("listening on http://%s:%d (backend :%d, auth=%s, prompt-cache=%s)" % (
        a.listen_host, a.listen_port, a.backend_port,
        "on" if CFG["api_key"] else "off", "on" if a.cache_prompt else "off"))
    try: srv.serve_forever()
    except KeyboardInterrupt: pass

main()
PROXY_EOF
chmod +x "$LOWLLM_HOME/bin/"{gguf_info.py,anthropic_proxy.py}

# --------------------------------------------------------- new CLI function --
cat > "$tmp/block.sh" <<'BLOCK_EOF'
# >>> lowllm-api >>>
has_flag() {  # has_flag <binary> <flag>   (captures output first: grep -q + pipefail = false negatives)
  local h; h="$("$1" --help 2>&1 || true)"
  grep -qE -- "(^|[[:space:],])$2([[:space:],]|\$)" <<<"$h"
}

api_ctx() {  # api_ctx <model> <kv-type> <mode>  ->  "ctx trained kv_mb"
  python3 "$BIN/gguf_info.py" "$1" --kv "$2" --mode "$3" \
    --avail-mb "$(mem_avail_mb)" --total-mb "$(mem_total_mb)" 2>/dev/null || echo "4096 0 0"
}

cmd_serve() {
  need_bin llama-server
  have python3 || die "python3 is required for the API proxy"
  have curl || die "curl is required"
  local model="" port="$PORT" host="$HOST" ctx="${API_CTX:-auto}"
  local key="${API_KEY:-${LOWLLM_API_KEY:-}}" np="${API_PARALLEL:-1}"
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --port)     port="${2:?--port needs a value}"; shift ;;
      --host)     host="${2:?--host needs a value}"; shift ;;
      --ctx)      ctx="${2:?--ctx needs a value (auto|max|N)}"; shift ;;
      --key)      key="${2:?--key needs a value}"; shift ;;
      --parallel) np="${2:?--parallel needs a value}"; shift ;;
      -*)         die "Unknown option: $1" ;;
      *) if   [[ -z "$model" ]]; then model="$1"
         elif [[ "$1" =~ ^[0-9]+$ ]]; then port="$1"
         else die "Unexpected argument: $1"; fi ;;
    esac
    shift
  done
  local m; m=$(resolve_model "$model")
  common_args "$m" "$BIN/llama-server"

  # context: as large as the model supports / RAM allows (KV cache lives in RAM)
  local kvt=f16; [[ " ${ARGS[*]} " == *" -ctv "* ]] && kvt="$KV_QUANT"
  local real trained kvmb
  read -r real trained kvmb <<<"$(api_ctx "$m" "$kvt" "$ctx")"
  local i
  for i in "${!ARGS[@]}"; do
    if [[ "${ARGS[$i]}" == "-c" ]]; then ARGS[$((i+1))]=$(( real * np )); fi
  done
  T_CTX="$real"; fit_report "$m"

  local sargs=(-np "$np")
  has_flag "$BIN/llama-server" --no-context-shift && sargs+=(--no-context-shift)
  has_flag "$BIN/llama-server" --jinja && sargs+=(--jinja)
  if [[ "${API_PROMPT_CACHE:-0}" != 1 ]] && has_flag "$BIN/llama-server" --cache-ram; then
    sargs+=(--cache-ram 0)
  fi

  local bport="${API_BACKEND_PORT:-$((port+1))}" blog="$LOGS/llama-server.log"
  mkdir -p "$LOGS"
  [[ "$host" != 127.0.0.1 && "$host" != localhost && -z "$key" ]] && \
    warn "Listening on $host without an API key - anyone on the network can use it (--key SECRET)."

  "$BIN/llama-server" "${ARGS[@]}" "${sargs[@]}" --host 127.0.0.1 --port "$bport" >"$blog" 2>&1 &
  local bpid=$!
  trap 'kill "$bpid" 2>/dev/null || true; wait "$bpid" 2>/dev/null || true' EXIT
  trap 'exit 130' INT TERM

  say "Loading model (weights are mmap'ed from disk)..."
  local t=0
  until curl -fs "http://127.0.0.1:$bport/health" >/dev/null 2>&1; do
    kill -0 "$bpid" 2>/dev/null || { tail -n 25 "$blog" >&2; die "llama-server exited. Full log: $blog"; }
    sleep 1; t=$((t+1)); (( t > 900 )) && die "Timed out waiting for llama-server (log: $blog)"
  done

  local name; name="$(basename "${m%.gguf}")"
  echo "${c_b}Context per request:${c_0} $real tokens (model trained for $trained; KV cache ~$((kvmb*np)) MB RAM, $kvt)"
  [[ "$ctx" == auto && "$real" -lt "$trained" ]] && \
    echo "  ${c_y}RAM-limited.${c_0} For more: 'lowllm zram 2' / 'lowllm swap 4' then --ctx max"
  echo "${c_b}Stateless:${c_0} no history or prompt cache kept between requests (API_PROMPT_CACHE=1 to trade that for speed)"
  echo
  echo "${c_c}Anthropic API : http://$host:$port/v1/messages   (ANTHROPIC_BASE_URL=http://$host:$port)${c_0}"
  echo "${c_c}OpenAI API    : http://$host:$port/v1/chat/completions${c_0}"
  echo "${c_c}Web UI        : http://$host:$port/${c_0}"
  echo "Model name reported: $name (clients may send any model name)"
  echo

  local pargs=(--listen-host "$host" --listen-port "$port" --backend-port "$bport" --model-name "$name")
  [[ "${API_PROMPT_CACHE:-0}" == 1 ]] && pargs+=(--cache-prompt)
  [[ -n "$key" ]] && export LOWLLM_API_KEY="$key"
  python3 "$BIN/anthropic_proxy.py" "${pargs[@]}"
}
# <<< lowllm-api <<<
BLOCK_EOF

# ------------------------------------------------------------- patch the CLI --
cp -f "$CLI" "$CLI.bak"
python3 - "$CLI" "$tmp/block.sh" <<'PY'
import re, sys
cli, blk = sys.argv[1], sys.argv[2]
s = open(cli).read(); block = open(blk).read()
s = re.sub(r'# >>> lowllm-api >>>.*?# <<< lowllm-api <<<\n', '', s, flags=re.S)   # idempotent
s = re.sub(r'cmd_serve\(\) \{.*?\n\}\n', '', s, count=1, flags=re.S)             # old version
i = s.index('\ncmd_help() {') + 1
s = s[:i] + block + "\n" + s[i:]
s = s.replace("serve <model> [port]   OpenAI-compatible server + web UI",
              "serve <model> [opts]   Anthropic+OpenAI API (--port --host --ctx --key --parallel)")
open(cli, "w").write(s)
PY
if ! bash -n "$CLI"; then cp -f "$CLI.bak" "$CLI"; echo "Syntax check failed, restored backup"; exit 1; fi

# -------------------------------------------------------------------- config --
CONF="$LOWLLM_HOME/config/lowllm.conf"
if [[ -f "$CONF" ]] && ! grep -q '^API_CTX=' "$CONF"; then
cat >> "$CONF" <<'CONF_EOF'

# ---- API server (lowllm serve) ----
API_CTX=auto            # auto = biggest that fits RAM (up to the model's trained max) | max | <number>
API_PARALLEL=1          # simultaneous requests; each gets the full API_CTX (RAM use x N)
API_PROMPT_CACHE=0      # 0 = fully stateless; 1 = reuse shared prompt prefix between calls (faster)
API_KEY=""              # require this key (x-api-key or Bearer); empty = no auth
CONF_EOF
fi

echo "Patched. Try:  lowllm serve qwen2.5-1.5b"
