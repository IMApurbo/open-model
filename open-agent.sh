#!/usr/bin/env bash
# lowllm-agent.sh - chat + shell agent for `lowllm serve`, with model switching & downloads
#
#   ./lowllm-agent.sh [model]          start in agent mode  (model = lowllm name or path to a .gguf)
#   ./lowllm-agent.sh [model] chat     start in plain chat mode
#   ./lowllm-agent.sh --install        copy to ~/.local/bin/lowllm-agent
#   CTX=max PORT=8080 NO_COLOR=1 HF_TOKEN=hf_... LOWLLM_API_KEY=secret  are supported
#
# Inside: /models /model /search /pull /restart  (switch & download models)
#         /tools                                 (custom tools the agent wrote)
#         /help                                  (everything else)
# The agent has ONE tool, a bash shell. It also has `web get URL` / `web search QUERY`, and it can
# write its own temporary python tools into $TOOLS and run them. It asks before every command.
set -euo pipefail
LOWLLM_HOME="${LOWLLM_HOME:-$HOME/.lowllm}"; export LOWLLM_HOME
if [[ "${1:-}" == "--install" ]]; then
  mkdir -p "$HOME/.local/bin"
  cp -f "$0" "$HOME/.local/bin/lowllm-agent" && chmod +x "$HOME/.local/bin/lowllm-agent"
  echo "Installed: lowllm-agent   (make sure ~/.local/bin is in your PATH)"; exit 0
fi
MODEL="${1:-}"; MODE="${2:-agent}"
export PORT="${PORT:-8080}" CTX="${CTX:-auto}"
PY="$LOWLLM_HOME/bin/lowllm_agent.py"; WEB="$LOWLLM_HOME/agent/bin/web"
mkdir -p "$LOWLLM_HOME/bin" "$LOWLLM_HOME/agent/bin" "$LOWLLM_HOME/agent/tools"
command -v lowllm >/dev/null || { echo "lowllm not found in PATH"; exit 1; }
command -v python3 >/dev/null || { echo "python3 is required"; exit 1; }

# ---- `web` helper used by the agent (fetch pages as text, search the web)
cat > "$WEB" <<'WEBEOF'
#!/usr/bin/env python3
"""web - read web pages and search the internet (plain-text output for agents).
  web get URL [--max N] [--offset N] [--links]   page as readable text (default 6000 chars)
  web search QUERY [-n N]                        title / url / snippet of top results
  web raw URL [--max N]                          raw body (JSON APIs, page source)"""
import argparse, base64, html, json, re, sys, urllib.parse, urllib.request
from html.parser import HTMLParser

UA = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/124.0 Safari/537.36")


def fetch(url, timeout=25):
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Language": "en",
                                               "Accept": "text/html,application/json,*/*"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read(4_000_000)
        enc = r.headers.get_content_charset() or "utf-8"
        return r.geturl(), r.headers.get("Content-Type", ""), raw.decode(enc, "replace")


class T(HTMLParser):
    SKIP = {"script", "style", "noscript", "svg", "template", "iframe"}
    BLOCK = {"p", "div", "br", "section", "article", "header", "footer", "main", "ul", "ol", "table",
             "tr", "blockquote", "pre", "form", "nav", "aside", "figure", "dl", "dt", "dd"}

    def __init__(self, base, links):
        super().__init__(convert_charrefs=True)
        self.o, self.skip, self.links, self.base = [], 0, links, base
        self.href, self.title, self.in_title = [], "", False

    def handle_starttag(self, t, a):
        if t in self.SKIP:
            self.skip += 1
            return
        if self.skip:
            return
        if t == "title":
            self.in_title = True
        elif re.fullmatch(r"h[1-6]", t):
            self.o.append("\n\n" + "#" * int(t[1]) + " ")
        elif t == "li":
            self.o.append("\n- ")
        elif t in self.BLOCK:
            self.o.append("\n")
        elif t == "a":
            self.href.append(dict(a).get("href") or "")
        elif t in ("td", "th"):
            self.o.append(" | ")

    def handle_endtag(self, t):
        if t in self.SKIP:
            self.skip = max(0, self.skip - 1)
            return
        if self.skip:
            return
        if t == "title":
            self.in_title = False
        elif re.fullmatch(r"h[1-6]", t) or t in ("p", "div", "tr"):
            self.o.append("\n")
        elif t == "a" and self.href:
            h = self.href.pop()
            if self.links and h and not h.startswith(("#", "javascript:", "mailto:")):
                self.o.append(" <%s>" % urllib.parse.urljoin(self.base, h))

    def handle_data(self, d):
        if self.skip:
            return
        if self.in_title:
            self.title += d
        else:
            self.o.append(d)


def to_text(page, base, links=False):
    p = T(base, links)
    p.feed(page)
    t = re.sub(r"[ \t\r\f\v]+", " ", "".join(p.o))
    t = "\n".join(l.strip() for l in t.split("\n"))
    t = re.sub(r"\n{3,}", "\n\n", t).strip()
    return (re.sub(r"\s+", " ", p.title).strip()), t


def clip(text, mx, off):
    body = text[off:off + mx]
    rest = len(text) - (off + mx)
    if rest > 0:
        body += "\n...[%d more chars - use --offset %d to continue]" % (rest, off + mx)
    return body


def clean(s):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", s))).strip()


def unwrap(u):
    u = html.unescape(u)
    if u.startswith("//"):
        u = "https:" + u
    q = urllib.parse.parse_qs(urllib.parse.urlparse(u).query)
    if "uddg" in q:
        return q["uddg"][0]
    if "bing.com/ck/a" in u and q.get("u") and q["u"][0].startswith("a1"):
        v = q["u"][0][2:]
        try:
            return base64.urlsafe_b64decode(v + "=" * (-len(v) % 4)).decode()
        except Exception:
            pass
    return u


def parse_ddg(page):
    tags = re.findall(r'<a\b[^>]*\bclass="[^"]*result__a[^"]*"[^>]*>.*?</a>', page, re.S)
    snips = re.findall(r'class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</(?:a|td|div)>', page, re.S)
    out = []
    for i, tag in enumerate(tags):
        m = re.search(r'href="([^"]+)"', tag)
        if m:
            out.append((clean(tag), unwrap(m.group(1)), clean(snips[i]) if i < len(snips) else ""))
    return out


def parse_bing(page):
    out = []
    for blk in re.findall(r'<li class="b_algo".*?</li>', page, re.S):
        m = re.search(r'<h2[^>]*>\s*<a[^>]+href="([^"]+)"[^>]*>(.*?)</a>', blk, re.S)
        if not m:
            continue
        s = re.search(r"<p[^>]*>(.*?)</p>", blk, re.S)
        out.append((clean(m.group(2)), unwrap(m.group(1)), clean(s.group(1)) if s else ""))
    return out


def search(q, n):
    res = []
    for name, url, parse in (
            ("ddg", "https://html.duckduckgo.com/html/?" + urllib.parse.urlencode({"q": q}), parse_ddg),
            ("bing", "https://www.bing.com/search?" + urllib.parse.urlencode({"q": q}), parse_bing)):
        try:
            res = parse(fetch(url)[2])
        except Exception:
            res = []
        if res:
            break
    return res[:n]


def main():
    ap = argparse.ArgumentParser(prog="web", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    g = sp.add_parser("get")
    g.add_argument("url")
    g.add_argument("--max", type=int, default=6000)
    g.add_argument("--offset", type=int, default=0)
    g.add_argument("--links", action="store_true")
    r = sp.add_parser("raw")
    r.add_argument("url")
    r.add_argument("--max", type=int, default=6000)
    r.add_argument("--offset", type=int, default=0)
    s = sp.add_parser("search")
    s.add_argument("query", nargs="+")
    s.add_argument("-n", type=int, default=8)
    a = ap.parse_args()
    try:
        if a.cmd == "search":
            res = search(" ".join(a.query), a.n)
            if not res:
                print("No results (search engines may block automated requests). "
                      "Try: web get https://en.wikipedia.org/wiki/TOPIC  or another specific site.")
                return 1
            for i, (t, u, sn) in enumerate(res, 1):
                print("%d. %s\n   %s\n   %s\n" % (i, t, u, sn[:240]))
            return 0
        url = a.url if re.match(r"^\w+://", a.url) else "https://" + a.url
        final, ct, page = fetch(url)
        if a.cmd == "raw":
            print(clip(page, a.max, a.offset))
        elif "html" in ct.lower() or page.lstrip()[:1] == "<":
            title, text = to_text(page, final, a.links)
            print("URL: %s" % final)
            if title:
                print("Title: %s" % title)
            print()
            print(clip(text, a.max, a.offset))
        else:
            if "json" in ct.lower():
                try:
                    page = json.dumps(json.loads(page), indent=1, ensure_ascii=False)
                except ValueError:
                    pass
            print(clip(page, a.max, a.offset))
        return 0
    except Exception as e:
        print("web error: %s" % e)
        return 1


if __name__ == "__main__":
    sys.exit(main())
WEBEOF
chmod +x "$WEB"

# ---- the chat/agent client
cat > "$PY" <<'PYEOF'
#!/usr/bin/env python3
"""Stateless terminal chat client with streaming markdown rendering."""
import json, os, re, sys, time, shutil, urllib.request, urllib.error
try:
    import readline
except ImportError:
    readline = None

COLOR = sys.stdout.isatty() and not os.environ.get("NO_COLOR")
ANSI = re.compile(r"\033\[[0-9;]*m")


def A(code):
    return "\033[%sm" % code if COLOR else ""


RST = A(0)
BULLETS = ["•", "◦", "▪"]


# ------------------------------------------------------------ markdown ------
class MD:
    """Incremental markdown -> ANSI renderer. feed() text as it streams in."""

    def __init__(self, out=None):
        self.out = out or sys.stdout
        self.buf = ""
        self.mid = False      # currently streaming the middle of a line
        self.fence = False
        self.bold = self.ital = self.code = False
        self.table = []

    def w(self, t):
        self.out.write(t)
        self.out.flush()

    # ---- inline: **bold**, *italic*, `code` (state persists across chunks)
    def inline(self, text):
        o, i, n = [], 0, len(text)
        while i < n:
            c = text[i]
            if self.code:
                if c == "`":
                    self.code = False
                    o.append(A(39))
                else:
                    o.append(c)
                i += 1
                continue
            if c == "`":
                self.code = True
                o.append(A("38;5;215"))
                i += 1
                continue
            if c == "\\" and i + 1 < n and text[i + 1] in "*`\\_#":
                o.append(text[i + 1])
                i += 2
                continue
            if text.startswith("**", i):
                self.bold = not self.bold
                o.append(A(1) if self.bold else A(22))
                i += 2
                continue
            if c == "*":
                prev = text[i - 1] if i > 0 else " "
                nxt = text[i + 1] if i + 1 < n else " "
                if not self.ital and not nxt.isspace():
                    self.ital = True
                    o.append(A(3))
                    i += 1
                    continue
                if self.ital and not prev.isspace():
                    self.ital = False
                    o.append(A(23))
                    i += 1
                    continue
            o.append(c)
            i += 1
        return "".join(o)

    def end_inline(self):
        self.bold = self.ital = self.code = False
        return RST

    @staticmethod
    def mark(indent, m):
        if m[0] in "-*+":
            return " " * len(indent) + A(36) + BULLETS[min(len(indent) // 2, 2)] + RST + " "
        return " " * len(indent) + A(36) + m + RST + " "

    # ---- streaming
    def feed(self, t):
        self.buf += t
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            self.line(line)
        if self.buf and not self.fence:
            self.partial()

    def classify(self, b):
        st = b.lstrip(" ")
        if not st:
            return "wait"
        indent = b[: len(b) - len(st)]
        m = re.match(r"^(-|\*|\+|\d+[.)])\s", st)
        if m:
            return ("list", len(indent) + len(m.group(0)), self.mark(indent, m.group(1)))
        c = st[0]
        if c in "#|>`":
            return "wait"
        if c == "-":
            return "wait" if (len(st) < 2 or st[1] == "-") else "plain"
        if c == "*":
            if len(st) < 3:
                return "wait"
            return "wait" if st[1] == "*" and st[2] == "*" else "plain"
        if c == "+":
            return "wait" if len(st) < 2 else "plain"
        if c.isdigit():
            rest = st[re.match(r"^\d+", st).end():]
            if not rest:
                return "wait"
            if rest[0] in ".)" and len(rest) < 2:
                return "wait"
            return "plain"
        return "plain"

    def partial(self):
        if not self.mid:
            k = self.classify(self.buf)
            if k == "wait":
                return
            if isinstance(k, tuple):
                self.w(k[2])
                self.buf = self.buf[k[1]:]
            self.mid = True
        sp = self.buf.rfind(" ")
        if sp >= 0:
            self.w(self.inline(self.buf[: sp + 1]))
            self.buf = self.buf[sp + 1:]

    def width(self):
        return min(shutil.get_terminal_size((80, 20)).columns, 100)

    def line(self, line):
        if self.mid:
            self.w(self.inline(line) + self.end_inline() + "\n")
            self.mid = False
            return
        if self.fence:
            if line.strip().startswith("```"):
                self.fence = False
                self.w(A(2) + "└" + "─" * 30 + RST + "\n")
            else:
                self.w(A(2) + "│ " + RST + A("38;5;180") + line + RST + "\n")
            return
        if line.lstrip().startswith("|"):
            self.table.append(line)
            return
        if self.table:
            self.flush_table()
        m = re.match(r"^\s*```\s*(\S*)", line)
        if m:
            self.fence = True
            self.w(A(2) + "┌─ " + (m.group(1) or "code") + RST + "\n")
            return
        m = re.match(r"^(#{1,6})\s+(.*?)\s*#*\s*$", line)
        if m:
            lvl = len(m.group(1))
            style = {1: "1;4;36", 2: "1;36", 3: "1;34"}.get(lvl, "1;35")
            self.w(A(style) + m.group(2) + RST + "\n")
            return
        if re.match(r"^\s*([-*_])(\s*\1){2,}\s*$", line):
            self.w(A(2) + "─" * min(self.width(), 60) + RST + "\n")
            return
        m = re.match(r"^\s*>\s?(.*)$", line)
        if m:
            self.w(A(2) + "▌ " + RST + A(3) + self.inline(m.group(1)) + self.end_inline() + "\n")
            return
        m = re.match(r"^(\s*)([-*+]|\d+[.)])\s+(.*)$", line)
        if m:
            body = m.group(3)
            body = re.sub(r"^\[ \]\s", "☐ ", body)
            body = re.sub(r"^\[[xX]\]\s", "☑ ", body)
            self.w(self.mark(m.group(1), m.group(2)) + self.inline(body) + self.end_inline() + "\n")
            return
        self.w(self.inline(line) + self.end_inline() + "\n")

    def flush_table(self):
        rows = []
        for r in self.table:
            cells = [c.strip() for c in r.strip().strip("|").split("|")]
            sep = all(re.match(r"^:?-{2,}:?$", c) for c in cells if c) and any(cells)
            rows.append(("sep", None) if sep else ("row", [MD(out=self.out).inline(c) + RST for c in cells]))
        self.table = []
        ncol = max([len(c) for k, c in rows if k == "row"] or [0])
        wid = [0] * ncol
        for k, c in rows:
            if k == "row":
                for i, cell in enumerate(c):
                    wid[i] = max(wid[i], len(ANSI.sub("", cell)))
        first = True
        for k, c in rows:
            if k == "sep":
                self.w(A(2) + "─┼─".join("─" * x for x in wid) + RST + "\n")
                continue
            c = c + [""] * (ncol - len(c))
            cells = []
            for i, cell in enumerate(c):
                pad = " " * (wid[i] - len(ANSI.sub("", cell)))
                cells.append((A(1) if first else "") + cell + RST + pad)
            self.w((A(2) + " │ " + RST).join(cells) + "\n")
            first = False

    def finish(self):
        if self.buf or self.mid:
            b, self.buf = self.buf, ""
            self.line(b)
        if self.table:
            self.flush_table()
        if self.fence:
            self.fence = False
            self.w(A(2) + "└" + "─" * 30 + RST + "\n")


# ----------------------------------------------------------------- core ------
import subprocess, threading, tempfile, signal, platform, getpass, atexit, urllib.parse

HOME_DIR = os.environ.get("LOWLLM_HOME") or os.path.expanduser("~/.lowllm")
os.environ["LOWLLM_HOME"] = HOME_DIR
PORT = int(os.environ.get("PORT", "8080"))
BASE = "http://127.0.0.1:%d" % PORT
HDR = {"Content-Type": "application/json"}
S = dict(system="", mem=False, temp=None, max=None, raw=False, ctx=0, cont=True,
         mode="agent", auto=False, steps=25, timeout=60)
chat_hist, amsgs = [], []
st = dict(used=0, cwd=os.getcwd())
last = dict(prompt="", reply="")
DANGER = re.compile(r"(\brm\s+-\w*[rf]\w*\s+(/|~|\$HOME|\*)|\bmkfs|\bdd\s+if=|:\(\)\s*\{|>\s*/dev/sd"
                    r"|\b(shutdown|reboot|poweroff)\b|chmod\s+-R\s+777\s+/)")
SHELL_CLOSED = re.compile(r"```(?:shell|sh|bash|zsh)[ \t]*\n(.*?)```", re.S)
SHELL_OPEN = re.compile(r"```(?:shell|sh|bash|zsh)[ \t]*\n(.*)\Z", re.S)


class ApiError(Exception):
    pass


def info(t):
    print(A(2) + t + RST)


def err(e):
    print(A(31) + "[error] %s" % e + RST)
    if "exceeds the available context" in str(e):
        info("Shorten the prompt, or restart with a bigger context (CTX=max).")


def est(t):
    return len(t) // 3 + 1


def rl(s):
    return re.sub(r"(\033\[[0-9;]*m)", "\001\\1\002", s)


def http(path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    return urllib.request.urlopen(urllib.request.Request(BASE + path, data, HDR))


def get_ctx():
    try:
        with http("/props") as r:
            j = json.load(r)
        return int((j.get("default_generation_settings") or {}).get("n_ctx") or j.get("n_ctx") or 0)
    except Exception:
        return 0


def stream_once(msgs, emit, cache, max_tokens=-1, stop_check=None):
    body = {"messages": msgs, "stream": True, "cache_prompt": cache, "max_tokens": max_tokens,
            "stream_options": {"include_usage": True}}
    if S["temp"] is not None:
        body["temperature"] = S["temp"]
    out, think, fin, tm, us = [], False, None, {}, {}
    try:
        with http("/v1/chat/completions", body) as r:
            for raw in r:
                raw = raw.strip()
                if not raw.startswith(b"data:"):
                    continue
                d = raw[5:].strip()
                if d == b"[DONE]":
                    break
                try:
                    j = json.loads(d)
                except ValueError:
                    continue
                us = j.get("usage") or us
                tm = j.get("timings") or tm
                for ch in j.get("choices") or []:
                    dl = ch.get("delta") or {}
                    rc = dl.get("reasoning_content")
                    if rc:
                        if not think:
                            sys.stdout.write(A(2) + "[thinking] ")
                            think = True
                        sys.stdout.write(rc)
                        sys.stdout.flush()
                    c = dl.get("content")
                    if c:
                        if think:
                            sys.stdout.write(RST + "\n\n")
                            think = False
                        out.append(c)
                        emit(c)
                    fin = ch.get("finish_reason") or fin
                if stop_check and stop_check("".join(out)):
                    fin = "stop"
                    break
    except KeyboardInterrupt:
        fin = "stopped"
        info("\n[stopped]")
    except urllib.error.HTTPError as e:
        try:
            j = json.loads(e.read())
            msg = j.get("error") or j
            msg = msg.get("message", str(msg)) if isinstance(msg, dict) else str(msg)
        except Exception:
            msg = str(e)
        raise ApiError(msg)
    except (urllib.error.URLError, OSError) as e:
        raise ApiError("server unreachable: %s" % e)
    finally:
        if think:
            sys.stdout.write(RST)
    return dict(text="".join(out), fin=fin, tm=tm, us=us)


def used_of(res, msgs):
    u = res["us"]
    if u.get("prompt_tokens"):
        return u["prompt_tokens"] + u.get("completion_tokens", 0)
    return sum(est(m["content"]) + 6 for m in msgs) + est(res["text"])


def show_stats(res, dt, extra=""):
    tm, us = res["tm"], res["us"]
    gn = tm.get("predicted_n") or us.get("completion_tokens") or 0
    gps = tm.get("predicted_per_second") or (gn / max(dt, 1e-6))
    if gn:
        info("[ gen %d tok @ %.1f t/s%s%s ]" % (
            gn, gps, " | ctx %d%%" % pct() if S["mode"] == "agent" and S["ctx"] else "", extra))


# ---------------------------------------------------------------- chat mode --
def build_chat(prompt):
    msgs = [{"role": "system", "content": S["system"]}] if S["system"] else []
    if S["mem"]:
        turns = chat_hist + [{"role": "user", "content": prompt}]
        if S["ctx"]:
            budget = int(S["ctx"] * 0.85) - (S["max"] or 512) - est(S["system"])
            while len(turns) > 1 and sum(est(t["content"]) + 8 for t in turns) > budget:
                turns.pop(0)
            while len(turns) > 1 and turns[0]["role"] != "user":
                turns.pop(0)
        chat_hist[:] = turns[:-1]
        return msgs + turns
    return msgs + [{"role": "user", "content": prompt}]


def chat_ask(prompt):
    base = msgs = build_chat(prompt)
    md = None if S["raw"] else MD()

    def emit(c):
        if md:
            md.feed(c)
        else:
            sys.stdout.write(c)
            sys.stdout.flush()

    out, rounds, t0, res = [], 0, time.time(), None
    while True:
        try:
            res = stream_once(msgs, emit, S["mem"], S["max"] or -1)
        except ApiError as e:
            if md:
                md.finish()
            err(e)
            return "".join(out) or None
        out.append(res["text"])
        if res["fin"] == "length" and not S["max"] and S["cont"] and rounds < 100 and res["text"]:
            rounds += 1
            tail = "".join(out)
            keep = max(300, int((S["ctx"] or 4096) * 0.3) * 3)
            msgs = base + [{"role": "assistant", "content": tail[-keep:]}]
            continue
        break
    if md:
        md.finish()
    elif out and not out[-1].endswith("\n"):
        print()
    show_stats(res, time.time() - t0, " | auto-continued x%d" % rounds if rounds else "")
    if res["fin"] == "length":
        info("[cut off by the token limit - /max 0 removes it]")
    return "".join(out)


# --------------------------------------------------------------- agent mode --
def sys_prompt():
    p = ("You are an autonomous agent with a bash shell on %s, cwd: %s.\n"
         "Act by replying with ONE ```shell block; its output comes back and you continue. "
         "A reply with no shell block means you are finished.\n"
         "- Look before you edit (ls, cat, grep, head); never guess file contents.\n"
         "- Files: cat > f <<'EOF' ... EOF; edit with sed -i or python3. Test your work; on errors read, fix, retry.\n"
         "- Internet: `web get URL` (page as text), `web search QUERY`; curl also works.\n"
         "- Need a capability? Write a small python3 script (shebang, line 2 = '# what it does') to "
         "$TOOLS/NAME, then run it by name.\n"
         "- Non-interactive commands, small output (head/grep). Don't ask questions or run destructive "
         "commands unless asked.\n"
         "- Final reply: 1-3 sentences.") % (platform.system(), st["cwd"])
    ts = [t for t in tool_list()][:8]
    if ts:
        p += "\nYour tools: " + "; ".join("%s (%s)" % (n, d or "custom") for n, d, _, _ in ts)[:500]
    return p + ("\n" + S["system"] if S["system"] else "")


def tokens_now():
    return max(st["used"], sum(est(m["content"]) + 6 for m in amsgs) + est(sys_prompt()))


def pct():
    return int(100 * tokens_now() / S["ctx"]) if S["ctx"] else 0


def over_limit():
    return bool(S["ctx"]) and tokens_now() > S["ctx"] * 0.88 - 400


def clip(t):
    lim = max(800, min(4000, int((S["ctx"] or 8192) * 0.08 * 3)))
    if len(t) <= lim:
        return t
    h = int(lim * 0.6)
    return t[:h] + "\n...[%d chars cut]...\n" % (len(t) - lim) + t[-(lim - h):]


def run_cmd(cmd):
    ready_tools()
    before = set(os.listdir(TOOLS_TMP))
    tf = tempfile.NamedTemporaryFile(delete=False)
    tf.close()
    pre = '__lt(){ local f; for f in "$TOOLS"/*; do [[ -f $f && ! -x $f ]] && chmod +x "$f"; done; return 0; }; trap __lt DEBUG\n'
    script = pre + cmd.rstrip("\n") + '\n__ec=$?\ntrap - DEBUG\npwd > "%s"\nexit $__ec\n' % tf.name
    p = subprocess.Popen(["bash", "-c", script], cwd=st["cwd"], stdin=subprocess.DEVNULL,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         errors="replace", start_new_session=True, env=tool_env())
    flags = {}

    def kill(why):
        flags[why] = True
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except OSError:
            pass

    timer = threading.Timer(S["timeout"], kill, ["timeout"])
    timer.start()
    out, shown = [], 0
    try:
        for ln in p.stdout:
            out.append(ln)
            if shown < 40:
                sys.stdout.write(A(2) + "  " + ln.rstrip("\n")[:300] + RST + "\n")
                shown += 1
            elif shown == 40:
                sys.stdout.write(A(2) + "  ..." + RST + "\n")
                shown += 1
    except KeyboardInterrupt:
        kill("interrupt")
    finally:
        timer.cancel()
    p.wait()
    try:
        nd = open(tf.name).read().strip()
        if nd and os.path.isdir(nd):
            st["cwd"] = nd
        os.unlink(tf.name)
    except OSError:
        pass
    text = "".join(out)
    if flags.get("timeout"):
        text += "\n[timed out after %ds and was killed]" % S["timeout"]
    if flags.get("interrupt"):
        text += "\n[interrupted by user]"
    ready_tools()
    for n in sorted(set(os.listdir(TOOLS_TMP)) - before):
        info('  [new tool: %s - /tools keep %s to save it]' % (n, n))
    return p.returncode, text


def confirm(cmd):
    danger = bool(DANGER.search(cmd))
    if S["auto"] and not danger:
        return True
    q = ("  WARNING destructive? " if danger else "  ") + "▶ Run? [Y/n/a=always] "
    try:
        a = input(rl(A("1;33") + q + RST)).strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return False
    if a == "a" and not danger:
        S["auto"] = True
        return True
    return a in (("y", "yes") if danger else ("", "y", "yes"))


def agent_turn(task):
    amsgs.append({"role": "user", "content": task})
    steps, recent = 0, []
    while True:
        if over_limit():
            return "full"
        md = None if S["raw"] else MD()

        def emit(c, md=md):
            if md:
                md.feed(c)
            else:
                sys.stdout.write(c)
                sys.stdout.flush()

        msgs = [{"role": "system", "content": sys_prompt()}] + amsgs
        t0 = time.time()
        try:
            res = stream_once(msgs, emit, True, S["max"] or -1, lambda t: bool(SHELL_CLOSED.search(t)))
        except ApiError as e:
            if md:
                md.finish()
            err(e)
            if "exceeds" in str(e):
                return "full"
            if amsgs and amsgs[-1]["role"] == "user":
                amsgs.pop()
            return "error"
        if md:
            md.finish()
        text = res["text"]
        m = SHELL_CLOSED.search(text)
        if m:
            text = text[: m.end()]
        amsgs.append({"role": "assistant", "content": text or "(stopped)"})
        st["used"] = used_of(res, msgs)
        show_stats(res, time.time() - t0)
        if res["fin"] == "stopped":
            return "stopped"
        if res["fin"] == "length" and not m:
            return "full"
        cmd = m.group(1) if m else None
        if cmd is None:
            m2 = SHELL_OPEN.search(text)
            cmd = m2.group(1) if m2 else None
        if cmd is None or not cmd.strip():
            return "done"
        steps += 1
        if steps > S["steps"]:
            info("[step limit reached - /steps N changes it]")
            return "steps"
        recent = (recent + [cmd.strip()])[-3:]
        if len(recent) == 3 and len(set(recent)) == 1:
            info("[same command 3 times in a row - stopping]")
            return "loop"
        if not confirm(cmd):
            amsgs.append({"role": "user", "content": "The user declined to run that command. "
                          "Take a different approach or finish."})
            continue
        rc, out = run_cmd(cmd)
        amsgs.append({"role": "user", "content": "Shell output (exit %d):\n%s" % (
            rc, clip(out.strip()) or "(no output)")})


def new_session():
    amsgs.clear()
    chat_hist.clear()
    st["used"] = 0
    info("New session started. Working directory kept: %s" % st["cwd"])


def full_banner(task=None):
    w = min(shutil.get_terminal_size((80, 20)).columns, 64)
    print()
    print(A("1;33") + "┌" + "─" * (w - 2) + "┐")
    print("│" + "Context is full - start a new session".center(w - 2) + "│")
    print("└" + "─" * (w - 2) + "┘" + RST)
    print(A("1;30;42") + "  ▶  NEW SESSION  " + RST + A(2) + "   press Enter  (q = quit)" + RST)
    try:
        a = input().strip().lower()
    except (EOFError, KeyboardInterrupt):
        a = "q"
    if a in ("q", "quit", "exit"):
        raise EOFError
    new_session()
    if task:
        try:
            a = input(rl(A("1;36") + "Resume the unfinished task here? [Y/n] " + RST)).strip().lower()
        except (EOFError, KeyboardInterrupt):
            a = "n"
        if a in ("", "y", "yes"):
            return ("Continue this task. A previous session ran out of context, so first check the "
                    "files/state to see what is already done, then finish it:\n" + task)
    return None


# --------------------------------------------------- server & model manager --
SRV = dict(proc=None, model="", ctxmode=os.environ.get("CTX", "auto"), owned=False)
HF = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
LOGF = "/tmp/lowllm-serve.log"
results = []


def fmt_size(n):
    n = float(n)
    for u in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return "%d B" % n if u == "B" else "%.1f %s" % (n, u)
        n /= 1024
    return "%.1f TB" % n


def model_label():
    return os.path.basename(SRV["model"]).replace(".gguf", "") if SRV["model"] else "server"


def server_up():
    try:
        with urllib.request.urlopen(BASE + "/health", timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


def stop_server():
    p = SRV["proc"]
    if p and p.poll() is None:
        try:
            os.killpg(p.pid, signal.SIGTERM)
        except OSError:
            pass
        try:
            p.wait(15)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except OSError:
                pass
    SRV["proc"], SRV["owned"] = None, False
    for _ in range(20):
        if not server_up():
            break
        time.sleep(0.5)


def kill_foreign():
    for pat in ("anthropic_proxy.py.*--listen-port %d" % PORT, "llama-server.*--port %d" % (PORT + 1)):
        subprocess.run(["pkill", "-f", pat], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(20):
        if not server_up():
            break
        time.sleep(0.5)


def start_server(model):
    cmd = ["lowllm", "serve"] + ([model] if model else []) + ["--port", str(PORT), "--ctx", SRV["ctxmode"]]
    logf = open(LOGF, "wb")
    p = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         start_new_session=True)
    SRV.update(proc=p, owned=True, model=model)
    t0, i = time.time(), 0
    try:
        while not server_up():
            if p.poll() is not None or time.time() - t0 > 1800:
                try:
                    tail = open(LOGF, errors="replace").read().strip().split("\n")[-12:]
                except OSError:
                    tail = []
                print(A(31) + "[server failed to start] full log: " + LOGF + RST)
                print("\n".join(tail))
                stop_server()
                return False
            sys.stdout.write("\r  loading model %s " % "|/-\\"[i % 4])
            sys.stdout.flush()
            i += 1
            time.sleep(0.5)
    except KeyboardInterrupt:
        print()
        stop_server()
        return False
    sys.stdout.write("\r" + " " * 30 + "\r")
    S["ctx"] = get_ctx()
    return True


def relaunch(target, ctxmode=None):
    """Stop the current server and start `target` (reverts to the old model on failure)."""
    old_model, old_ctx = SRV["model"], SRV["ctxmode"]
    if not SRV["owned"] and server_up():
        try:
            a = input("A server not started by this session is running on port %d. Stop it? [y/N] " % PORT)
        except (EOFError, KeyboardInterrupt):
            a = "n"
        if a.strip().lower() not in ("y", "yes"):
            return False
        kill_foreign()
    else:
        stop_server()
    if ctxmode:
        SRV["ctxmode"] = ctxmode
    info("starting %s (context: %s) ..." % (os.path.basename(target) or "default model", SRV["ctxmode"]))
    if start_server(target):
        new_session()
        info("now using %s | context %s tokens" % (model_label(), S["ctx"] or "?"))
        return True
    if old_model or old_ctx:
        info("reverting to the previous model ...")
        SRV["ctxmode"] = old_ctx
        if start_server(old_model):
            new_session()
    return False


def models_dir():
    d = os.environ.get("LOWLLM_MODELS")
    if not d:
        try:
            for ln in open(os.path.join(HOME_DIR, "config", "lowllm.conf")):
                m = re.match(r'\s*(?:export\s+)?\w*MODEL\w*DIR\w*\s*=\s*["\']?([^"\'#\n]+)', ln)
                if m:
                    d = os.path.expandvars(m.group(1).strip())
                    break
        except OSError:
            pass
    return os.path.expanduser(d or os.path.join(HOME_DIR, "models"))


def local_models():
    seen, out = set(), []
    for base in dict.fromkeys([models_dir(), os.path.join(HOME_DIR, "models")]):
        for root, dirs, files in os.walk(base):
            if root[len(base):].count(os.sep) >= 2:
                dirs[:] = []
            for f in files:
                if f.lower().endswith(".gguf") and "mmproj" not in f.lower():
                    p = os.path.realpath(os.path.join(root, f))
                    if p not in seen:
                        seen.add(p)
                        out.append(p)
    return sorted(out)


def list_models():
    ms = local_models()
    cur = os.path.basename(SRV["model"])
    print(A(1) + "Local models" + RST + A(2) + "  (%s)" % models_dir() + RST)
    if not ms:
        info("  none found. Download one:  /search qwen   then  /pull 1   (or /pull owner/repo)")
    for i, m in enumerate(ms, 1):
        on = cur and (os.path.basename(m) == cur or m == SRV["model"])
        print("  %s%d  %s  %s" % (A("1;32") + "● " + RST if on else "  ", i, os.path.basename(m),
                                  A(2) + fmt_size(os.path.getsize(m)) + RST))
    info("  /model N|name   switch    /pull owner/repo[:Q4_K_M]   download    /search WORDS   find on Hugging Face")
    return ms


def switch_model(arg):
    ms = local_models()
    target = arg
    p = os.path.abspath(os.path.expanduser(arg))
    if arg.isdigit() and 1 <= int(arg) <= len(ms):
        target = ms[int(arg) - 1]
    elif os.path.isfile(p):
        target = p
    else:
        hits = [m for m in ms if arg.lower() in os.path.basename(m).lower()]
        if len(hits) == 1:
            target = hits[0]
        elif len(hits) > 1:
            info("ambiguous, use a number:")
            list_models()
            return
    relaunch(target)


# ------------------------------------------------------------- downloading ---
class _Redir(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        nr = super().redirect_request(req, fp, code, msg, headers, newurl)
        if nr is not None and urllib.parse.urlparse(newurl).netloc != urllib.parse.urlparse(req.full_url).netloc:
            nr.headers.pop("Authorization", None)
            nr.unredirected_hdrs.pop("Authorization", None)
        return nr


def hf_headers():
    h = {"User-Agent": "lowllm-agent"}
    if os.environ.get("HF_TOKEN"):
        h["Authorization"] = "Bearer " + os.environ["HF_TOKEN"]
    return h


def hf_json(path):
    req = urllib.request.Request(HF + path, headers=hf_headers())
    with urllib.request.build_opener(_Redir).open(req, timeout=30) as r:
        return json.load(r)


def search_models(q):
    global results
    j = hf_json("/api/models?" + urllib.parse.urlencode(
        {"search": q, "filter": "gguf", "sort": "downloads", "direction": "-1", "limit": "10"}))
    results = [m.get("id") or m.get("modelId") for m in j if m.get("id") or m.get("modelId")]
    for i, m in enumerate(j, 1):
        print("  %d  %s  %s" % (i, m.get("id") or m.get("modelId"),
                                A(2) + "%s downloads" % m.get("downloads", "?") + RST))
    if results:
        info("  /pull N   downloads the best-fit quant (Q4_K_M preferred); /pull N:Q8_0 picks another")


def pick_file(files, quant):
    c = [f for f in files if f.lower().endswith(".gguf") and "mmproj" not in f.lower()
         and "imatrix" not in f.lower() and not re.search(r"-\d{5}-of-\d{5}", f)]
    if quant:
        c = [f for f in c if quant.lower() in f.lower()]
    if not c:
        raise ValueError("no matching single-file .gguf found%s" % (" for '%s'" % quant if quant else ""))
    for pref in ("q4_k_m", "q4_k_s", "q4_0", "q5_k_m", "q4_1", "q5_k_s", "q8_0", "q6_k"):
        for f in c:
            if pref in f.lower():
                return f
    return sorted(c, key=len)[0]


def resolve_hf(spec):
    if re.match(r"^https?://", spec):
        fname = os.path.basename(urllib.parse.urlparse(spec).path)
        if not fname.lower().endswith(".gguf"):
            raise ValueError("the URL must point to a .gguf file")
        return spec, fname
    quant = None
    if ":" in spec:
        spec, quant = spec.rsplit(":", 1)
    parts = spec.strip("/").split("/")
    if len(parts) < 2:
        raise ValueError("use owner/repo[:QUANT], a .gguf URL, or a number from /search")
    repo = "/".join(parts[:2])
    if len(parts) > 2:
        fname = "/".join(parts[2:])
    else:
        files = [s["rfilename"] for s in hf_json("/api/models/" + repo).get("siblings", [])]
        fname = pick_file(files, quant)
    return "%s/%s/resolve/main/%s?download=true" % (HF, repo, urllib.parse.quote(fname)), os.path.basename(fname)


def download(url, dest):
    part = dest + ".part"
    pos = os.path.getsize(part) if os.path.exists(part) else 0
    hdr = hf_headers()
    if pos:
        hdr["Range"] = "bytes=%d-" % pos
    try:
        r = urllib.request.build_opener(_Redir).open(urllib.request.Request(url, headers=hdr), timeout=30)
    except urllib.error.HTTPError as e:
        if e.code == 416 and pos:
            os.replace(part, dest)
            return dest
        if e.code in (401, 403):
            err("access denied (HTTP %d). Gated model? Set HF_TOKEN=hf_... and retry." % e.code)
        else:
            err("download failed: HTTP %d" % e.code)
        return None
    except Exception as e:
        err("download failed: %s" % e)
        return None
    if pos and r.status != 206:
        pos = 0
    total = pos + int(r.headers.get("Content-Length") or 0)
    done, t0, lastp = pos, time.time(), 0
    try:
        with open(part, "ab" if pos else "wb") as f:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                now = time.time()
                if now - lastp > 0.4:
                    lastp = now
                    sp = (done - pos) / max(now - t0, 1e-6)
                    frac = done / total if total else 0
                    eta = (total - done) / sp if sp and total else 0
                    sys.stdout.write("\r  [%s%s] %3d%%  %s / %s  %s/s  ETA %s   " % (
                        "█" * int(frac * 24), "░" * (24 - int(frac * 24)), frac * 100, fmt_size(done),
                        fmt_size(total) if total else "?", fmt_size(sp),
                        "%dm%02ds" % (eta // 60, eta % 60)))
                    sys.stdout.flush()
    except KeyboardInterrupt:
        print()
        info("paused - run the same /pull again to resume (%s kept)" % os.path.basename(part))
        return None
    except Exception as e:
        print()
        err("download interrupted: %s (run /pull again to resume)" % e)
        return None
    sys.stdout.write("\r  [%s] 100%%  %s                                  " % ("█" * 24, fmt_size(done)))
    print()
    if total and os.path.getsize(part) < total:
        err("incomplete download; run /pull again to resume")
        return None
    os.replace(part, dest)
    return dest


def pull(spec):
    spec = spec.strip()
    num, _, q = spec.partition(":")
    if num.isdigit() and results and 1 <= int(num) <= len(results):
        spec = results[int(num) - 1] + (":" + q if q else "")
    try:
        url, fname = resolve_hf(spec)
    except Exception as e:
        err(e)
        return
    dest = os.path.join(models_dir(), fname)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.exists(dest):
        info("already downloaded: %s" % dest)
    else:
        info("downloading %s -> %s" % (fname, models_dir()))
        if not download(url, dest):
            return
        info("saved %s" % dest)
    try:
        a = input(rl(A("1;36") + "Switch to this model now? [Y/n] " + RST)).strip().lower()
    except (EOFError, KeyboardInterrupt):
        a = "n"
    if a in ("", "y", "yes"):
        relaunch(dest)


# --------------------------------------------------------------- custom tools -
TOOLS_TMP = tempfile.mkdtemp(prefix="lowllm-tools-")
TOOLS_KEEP = os.path.join(HOME_DIR, "agent", "tools")
WEB_BIN = os.path.join(HOME_DIR, "agent", "bin")
atexit.register(lambda: shutil.rmtree(TOOLS_TMP, ignore_errors=True))


def tool_desc(path):
    try:
        with open(path, errors="replace") as f:
            for ln in [next(f, "") for _ in range(6)]:
                ln = ln.strip()
                if ln.startswith("#!"):
                    continue
                m = re.match(r"^(?:#+|\"\"\"|''')\s*(.+?)(?:\"\"\"|''')?$", ln)
                if m:
                    return m.group(1)[:70]
    except OSError:
        pass
    return ""


def tool_list():
    out = []
    for kind, d in (("tmp", TOOLS_TMP), ("saved", TOOLS_KEEP)):
        if os.path.isdir(d):
            for f in sorted(os.listdir(d)):
                p = os.path.join(d, f)
                if os.path.isfile(p) and not f.startswith("."):
                    out.append((f, tool_desc(p), kind, p))
    return out


def tool_env():
    env = dict(os.environ)
    env["TOOLS"] = TOOLS_TMP
    env["PATH"] = os.pathsep.join([TOOLS_TMP, TOOLS_KEEP, WEB_BIN, env.get("PATH", "")])
    return env


def ready_tools():
    for d in (TOOLS_TMP,):
        for f in os.listdir(d):
            p = os.path.join(d, f)
            try:
                if os.path.isfile(p):
                    os.chmod(p, os.stat(p).st_mode | 0o111)
            except OSError:
                pass


def tools_cmd(arg):
    parts = arg.split()
    sub = parts[0] if parts else "list"
    name = parts[1] if len(parts) > 1 else ""
    ts = tool_list()
    if sub == "list":
        print(A(1) + "Tools" + RST + A(2) + "  (built-in: web get/search; $TOOLS = %s)" % TOOLS_TMP + RST)
        if not ts:
            info("  none yet - the agent writes them on demand; /tools keep NAME saves one for later")
        for n, d, k, _ in ts:
            print("  %-16s %s %s" % (n, A(2) + "[%s]" % k + RST, d))
    elif sub in ("keep", "rm", "show") and name:
        hit = [t for t in ts if t[0] == name]
        if not hit:
            info("no such tool: %s" % name)
        elif sub == "keep":
            os.makedirs(TOOLS_KEEP, exist_ok=True)
            shutil.copy2(hit[0][3], os.path.join(TOOLS_KEEP, name))
            info("saved %s -> %s" % (name, TOOLS_KEEP))
        elif sub == "rm":
            for t in hit:
                os.unlink(t[3])
            info("removed %s" % name)
        else:
            print(open(hit[0][3], errors="replace").read()[:3000])
    else:
        info("usage: /tools [list] | keep NAME | rm NAME | show NAME")


# ----------------------------------------------------------------- the CLI ---
HELP = """Modes:  /agent (default: shell tool, remembers the session)   /chat (stateless chat)
Models:
  /models               list local models        /model N|name|path   switch (restarts the server)
  /search WORDS         search GGUF models on Hugging Face
  /pull N|owner/repo[:Q4_K_M]|URL   download (resumable; set HF_TOKEN for gated models)
  /restart [auto|max|N] restart the server, optionally with a new context size
Agent:
  /new                  start a fresh session (clears the agent's memory)
  /auto on|off          run commands without asking (destructive ones still ask)
  /tools [keep|rm|show NAME]   custom tools the agent wrote (temporary unless kept)
  /steps N  /timeout N  max tool steps per task (25) / seconds per command (60)
  /cd PATH              change the agent's working directory
  /system [text|off]    extra instructions added to the system prompt
Other:
  /file PATH [question]   /retry   /mem on|off   /cont on|off   /temp N   /max N
  /raw (markdown on/off)  /save [PATH]   /ctx   /quit
Input: end a line with \\ to continue, or wrap a paste in \"\"\" lines. Ctrl-C stops a reply or command."""


def label():
    if S["mode"] == "agent":
        return (A("1;36") + "agent" + RST + A(2) + " %s%s" % (model_label()[:22], " %d%%" % pct() if S["ctx"] else "")
                + RST + A("1;36") + " ▸ " + RST)
    return A("1;32") + "chat" + RST + A(2) + " %s" % model_label()[:22] + RST + A("1;32") + " ▸ " + RST


def read_prompt():
    first = input("\n" + rl(label()))
    if first.strip() == '"""':
        lines = []
        while True:
            l = input("... ")
            if l.strip() == '"""':
                break
            lines.append(l)
        return "\n".join(lines)
    lines = [first]
    while lines[-1].endswith("\\"):
        lines[-1] = lines[-1][:-1]
        lines.append(input("... "))
    return "\n".join(lines)


def command(cmd):
    parts = cmd.split(None, 1)
    name, arg = parts[0].lower(), (parts[1].strip() if len(parts) > 1 else "")
    onoff = lambda key, label_: (S.__setitem__(key, arg == "on") if arg in ("on", "off") else None,
                                 info("%s: %s" % (label_, "on" if S[key] else "off")))
    if name in ("/quit", "/exit", "/q"):
        raise EOFError
    if name == "/help":
        print(HELP)
    elif name == "/new":
        new_session()
    elif name == "/agent":
        S["mode"] = "agent"
        info("agent mode (shell tool, session memory)")
    elif name == "/chat":
        S["mode"] = "chat"
        info("chat mode (stateless unless /mem on)")
    elif name == "/auto":
        onoff("auto", "auto-run commands")
    elif name == "/mem":
        onoff("mem", "chat memory")
        chat_hist.clear()
    elif name == "/cont":
        onoff("cont", "auto-continue")
    elif name == "/raw":
        S["raw"] = not S["raw"]
        info("markdown rendering: %s" % ("off" if S["raw"] else "on"))
    elif name in ("/steps", "/timeout", "/max"):
        key = name[1:]
        try:
            S[key] = int(arg) or (None if key == "max" else S[key])
            info("%s: %s" % (key, S[key] or "unlimited"))
        except ValueError:
            info("usage: %s N" % name)
    elif name == "/temp":
        try:
            S["temp"] = float(arg)
            info("temperature: %s" % S["temp"])
        except ValueError:
            info("usage: /temp 0.7")
    elif name == "/models":
        list_models()
    elif name == "/model":
        switch_model(arg) if arg else list_models()
    elif name == "/search":
        try:
            search_models(arg) if arg else info("usage: /search qwen2.5 coder")
        except Exception as e:
            err("search failed: %s" % e)
    elif name == "/pull":
        pull(arg) if arg else info("usage: /pull owner/repo[:Q4_K_M]  |  /pull N  |  /pull https://.../model.gguf")
    elif name == "/restart":
        relaunch(SRV["model"], arg or None)
    elif name == "/tools":
        tools_cmd(arg)
    elif name == "/cd":
        d = os.path.abspath(os.path.join(st["cwd"], os.path.expanduser(arg or "~")))
        if os.path.isdir(d):
            st["cwd"] = d
        info("cwd: %s" % st["cwd"])
    elif name == "/system":
        if arg == "off":
            S["system"] = ""
        elif arg:
            S["system"] = arg
        info("extra system prompt: %s" % (S["system"] or "(none)"))
    elif name == "/ctx":
        S["ctx"] = get_ctx() or S["ctx"]
        info("context window: %s tokens (%d%% used)" % (S["ctx"] or "unknown", pct()))
    elif name == "/save":
        if not last["reply"]:
            info("nothing to save yet")
        else:
            path = os.path.expanduser(arg or "~/lowllm-reply-%s.md" % time.strftime("%Y%m%d-%H%M%S"))
            with open(path, "w") as f:
                f.write(last["reply"] + "\n")
            info("saved to %s" % path)
    elif name == "/retry":
        if last["prompt"]:
            return last["prompt"]
        info("nothing to retry")
    elif name == "/file":
        if not arg:
            info("usage: /file PATH [question]")
            return None
        fp, _, q = arg.partition(" ")
        fp = os.path.join(st["cwd"], os.path.expanduser(fp))
        try:
            with open(fp, "r", errors="replace") as f:
                txt = f.read()
        except OSError as e:
            info("cannot read file: %s" % e)
            return None
        if S["ctx"] and est(txt) > S["ctx"] * 0.6:
            info("file is ~%d tokens; the context is %d. Send a smaller file." % (est(txt), S["ctx"]))
            return None
        return "%s\n\nFile `%s`:\n```\n%s\n```" % (q.strip() or "Here is a file.", os.path.basename(fp), txt)
    else:
        info("unknown command, try /help")
    return None


def _cleanup():
    if SRV["owned"]:
        stop_server()


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else ""
    if len(sys.argv) > 2 and sys.argv[2] == "chat":
        S["mode"] = "chat"
    if os.environ.get("LOWLLM_API_KEY"):
        HDR["Authorization"] = "Bearer " + os.environ["LOWLLM_API_KEY"]
    os.makedirs(TOOLS_KEEP, exist_ok=True)
    atexit.register(_cleanup)
    for sg in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sg, lambda *a: sys.exit(0))
    if server_up():
        info("Using the server already running on port %d (use /model to replace it)." % PORT)
        S["ctx"] = get_ctx()
    else:
        print("Starting lowllm serve %s..." % model)
        if not start_server(model):
            sys.exit(1)
    hf = os.path.expanduser("~/.lowllm/agent_history")
    if readline:
        try:
            readline.read_history_file(hf)
        except OSError:
            pass
    print(A(1) + "lowllm agent" + RST + A(2) + "  |  %s  |  context %s tokens  |  /help"
          % (model_label(), S["ctx"] or "?") + RST)
    if S["ctx"] and S["ctx"] < 6000:
        info("note: small context (%d). The agent works best with CTX=max or a bigger swap." % S["ctx"])
    pending = None
    while True:
        if pending:
            prompt, pending = pending, None
        else:
            try:
                prompt = read_prompt()
            except EOFError:
                print()
                break
            except KeyboardInterrupt:
                print()
                continue
        prompt = prompt.strip()
        if not prompt:
            continue
        if prompt.startswith("/") and "\n" not in prompt:
            try:
                prompt = command(prompt)
            except EOFError:
                break
            except KeyboardInterrupt:
                print()
                continue
            if not prompt:
                continue
        last["prompt"] = prompt
        try:
            if S["mode"] == "agent":
                res = agent_turn(prompt)
                for m in reversed(amsgs):
                    if m["role"] == "assistant":
                        last["reply"] = m["content"]
                        break
                if res == "full" or over_limit():
                    try:
                        pending = full_banner(prompt if res == "full" else None)
                    except EOFError:
                        break
                elif res == "done" and S["ctx"] and pct() >= 70:
                    info("context %d%% used - /new starts a fresh session" % pct())
            else:
                reply = chat_ask(prompt)
                if reply is not None:
                    last["reply"] = reply
                    if S["mem"]:
                        chat_hist.extend([{"role": "user", "content": prompt},
                                          {"role": "assistant", "content": reply}])
        except KeyboardInterrupt:
            info("\n[stopped]")
    if readline:
        try:
            readline.write_history_file(hf)
        except OSError:
            pass


if __name__ == "__main__":
    main()
PYEOF
chmod +x "$PY"

exec python3 "$PY" "$MODEL" "$MODE"
