#!/usr/bin/env bash
# llama-agent.sh - tiny shell agent for small models, running directly on llama.cpp's llama-server
#
#   ./llama-agent.sh [/path/to/model.gguf] [agent|chat] [--think]     (asks for the path if omitted)
#   ./llama-agent.sh --install          copy to ~/.local/bin/llama-agent
#
# Env: PORT=8080  CTX=8192 (or max)  HF_TOKEN  NO_COLOR=1
#      LLAMA_SERVER=/path/to/llama-server   LLAMA_ARGS="-ngl 99 -t 8"
# Needs: llama-server, python3, curl
set -euo pipefail
if [[ "${1:-}" == "--install" ]]; then
  mkdir -p "$HOME/.local/bin"
  cp -f "$0" "$HOME/.local/bin/llama-agent" && chmod +x "$HOME/.local/bin/llama-agent"
  echo "Installed: llama-agent"; exit 0
fi
command -v python3 >/dev/null || { echo "python3 is required"; exit 1; }
command -v curl >/dev/null || { echo "curl is required"; exit 1; }
command -v "${LLAMA_SERVER:-llama-server}" >/dev/null || { echo "llama-server not found (set LLAMA_SERVER=/path)"; exit 1; }

# the program is passed on fd 3: nothing is written to disk and stdin stays free for typing
exec python3 /dev/fd/3 "$@" 3<<'PYEOF'
import atexit, getpass, json, os, re, shlex, shutil, signal, subprocess, sys, tempfile, time
import urllib.error, urllib.parse, urllib.request
try:
    import readline
except ImportError:
    pass

SERVER = os.environ.get("LLAMA_SERVER") or "llama-server"
PORT = int(os.environ.get("PORT") or 8080)
CTX = os.environ.get("CTX") or "8192"
BASE = "http://127.0.0.1:%d" % PORT
LOG = os.path.join(tempfile.gettempdir(), "llama-agent-%d-%d.log" % (os.getuid(), PORT))
MAX_STEPS, TIMEOUT = 25, 300

# One tool (bash) reaches every Linux program. Short rules plus one example suit small models.
SYSTEM = """You are a Linux agent. You do tasks by running real commands.
System: {osname}, user {user}, package manager {pm}
Installed: {tools}
Folder: {cwd}

Use a command ONLY if you need facts from this machine or must change it.
Greetings, chat and general questions: answer in plain text, no command.

Examples:
User: hello
You: Hi! What should I do on this machine?

User: how much disk space is free?
You:
```bash
df -h /
```
Then you get the output and either run the next command or answer.

Rules:
1. Check first (ls, cat, which, systemctl status), then change, then verify.
2. No interactive programs (nano, top, less). Use -y, --no-pager, head.
3. Missing program: install it with the package manager. Use sudo only if needed.
4. If a command fails, read the error and try a different way.
5. Do only what was asked. When done, answer briefly with no code block."""


def system_facts():
    try:
        with open("/etc/os-release") as f:
            rel = dict(l.strip().split("=", 1) for l in f if "=" in l)
        osname = rel.get("PRETTY_NAME", "Linux").strip('"')
    except OSError:
        osname = "Linux"
    pm = next((x for x in ("apt-get", "dnf", "pacman", "zypper", "apk") if shutil.which(x)), "unknown")
    names = ("python3 git curl wget jq rg gcc make node docker podman systemctl journalctl "
             "ip ss ufw crontab tar unzip rsync ffmpeg").split()
    return dict(osname=osname + " " + os.uname().machine, user=getpass.getuser(), pm=pm,
                tools=" ".join(x for x in names if shutil.which(x)))


FACTS = system_facts()

BLOCK = re.compile(r"```(?:bash|sh|shell|zsh)[ \t]*\n(.*?)\n?```", re.S)
DANGER = re.compile(r"\brm\s+-\w*[rf]|\bmkfs|\bdd\s+.*of=|>\s*/dev/(sd|nvme|mmc)|\bsudo\b"
                    r"|\b(shutdown|reboot|poweroff|userdel|fdisk|parted|wipefs|shred|pkill|killall)\b"
                    r"|\b(remove|purge|autoremove)\b|\bpacman\s+-R|\bapk\s+del\b"
                    r"|\bsystemctl\s+(stop|disable|mask)\b|\b(chmod|chown)\s+-R\b|\bfind\b.*-delete\b"
                    r"|\b(curl|wget)\b.*\|\s*(ba)?sh\b")

COLOR = sys.stdout.isatty() and not os.environ.get("NO_COLOR")
srv = None
model = ""
model_path = ""
mode = "agent"
auto = False
THINK = "--think" in sys.argv
cwd = os.getcwd()
history = []
raw_reply = ""
found = []


def paint(code, t):
    return "\033[%sm%s\033[0m" % (code, t) if COLOR else t


def info(t):
    print(paint("2", t))


def rl(s):
    """Tell readline that colour codes take no space."""
    return re.sub(r"(\033\[[0-9;]*m)", "\001\\1\002", s)


def write(t):
    sys.stdout.write(t)
    sys.stdout.flush()


class Markdown:
    """Renders text as it streams. Shell blocks get their own 'command' box."""

    def __init__(self):
        self.buf, self.fence, self.live = "", "", False
        self.bold = self.code = False

    def feed(self, text):
        for ch in text:
            if ch == "\n":
                self.end_line()
            else:
                self.buf += ch
                self.partial()

    def inline(self, text):
        out = []
        for part in re.split(r"(\*\*|`)", text):
            if part == "`":
                self.code = not self.code
                out.append(("\033[38;5;215m" if self.code else "\033[39m") if COLOR else "")
            elif part == "**" and not self.code:
                self.bold = not self.bold
                out.append(("\033[1m" if self.bold else "\033[22m") if COLOR else "")
            else:
                out.append(part)
        return "".join(out)

    def reset(self):
        self.bold = self.code = False
        return "\033[0m" if COLOR else ""

    def open(self, lang):
        self.fence = "cmd" if mode == "agent" and lang in ("bash", "sh", "shell", "zsh") else "code"
        if self.fence == "cmd":
            write(paint("1;33", "╭─ ⚡ writing command") + "\n")
        else:
            write(paint("2", "╭─ " + (lang or "code")) + "\n")

    def close(self):
        write(paint("33" if self.fence == "cmd" else "2", "╰" + "─" * 30) + "\n")
        self.fence = ""

    def gutter(self):
        return paint("33", "│ ") if self.fence == "cmd" else paint("2", "│ ")

    def body(self, t):
        return paint("1;97" if self.fence == "cmd" else "36", t)

    def partial(self):
        if self.fence:
            if not self.live:
                start = self.buf.lstrip()[:3]
                if "```".startswith(start):
                    return  # may be the closing fence
                write(self.gutter())
                self.live = True
            write(self.body(self.buf))
            self.buf = ""
            return
        if not self.live:
            start = self.buf.lstrip()[:1]
            if not start or start in "#>|`-*+" or start.isdigit():
                return  # needs the whole line before it can be styled
            self.live = True
        cut = self.buf.rfind(" ") + 1
        if cut and "```" not in self.buf:
            write(self.inline(self.buf[:cut]))
            self.buf = self.buf[cut:]

    def end_line(self):
        line, self.buf = self.buf, ""
        live, self.live = self.live, False
        if self.fence:
            if live:
                write(self.body(line) + "\n")
            elif line.strip().startswith("```"):
                self.close()
            else:
                write(self.gutter() + self.body(line) + "\n")
            return
        fence = re.search(r"```([\w+-]*)[ \t]*$", line)
        if fence:
            before = line[:fence.start()]
            if live or before.strip():
                self.text_line(before, live)
            self.open(fence.group(1))
        else:
            self.text_line(line, live)

    def text_line(self, line, live):
        if not live:
            head = re.match(r"^#{1,6}\s+(.*)", line)
            item = re.match(r"^(\s*)([-*+]|\d+[.)])\s+(.*)", line)
            if head:
                write(paint("1;36", head.group(1)) + "\n")
                return
            if re.match(r"^\s*([-*_])(\s*\1){2,}\s*$", line) or re.match(r"^\s*\|[\s|:-]+\|\s*$", line):
                write(paint("2", "─" * 40) + "\n")
                return
            if item:
                mark = "•" if item.group(2) in "-*+" else item.group(2)
                write(item.group(1) + paint("36", mark) + " ")
                line = item.group(3)
            elif line.startswith(">"):
                write(paint("2", "▌ "))
                line = line[1:].lstrip()
            elif line.lstrip().startswith("|"):
                line = " │ ".join(c.strip() for c in line.strip().strip("|").split("|"))
        write(self.inline(line) + self.reset() + "\n")

    def finish(self):
        if self.buf or self.live:
            self.end_line()
        if self.fence:
            self.close()


def show_output(code, out):
    mark = paint("32", "✓ done") if code == 0 else paint("31", "✗ exit %d" % code)
    print(paint("2", "╭─ output ") + mark)
    lines = out.splitlines()
    for line in lines[:20]:
        print(paint("2", "│ " + line))
    if len(lines) > 20:
        print(paint("2", "│ … %d more lines (the agent sees them)" % (len(lines) - 20)))
    print(paint("2", "╰" + "─" * 30))


def ask(q):
    try:
        return input(rl(q)).strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return "n"


# ---------- server ----------
def up():
    try:
        with urllib.request.urlopen(BASE + "/health", timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


def stop():
    global srv
    if srv and srv.poll() is None:
        srv.terminate()
        try:
            srv.wait(10)
        except subprocess.TimeoutExpired:
            srv.kill()
            srv.wait()
    srv = None


def start(path):
    global srv, model
    stop()
    if up():
        info("port %d is already in use; stop that server or set PORT=" % PORT)
        return False
    cmd = [SERVER, "-m", path, "--host", "127.0.0.1", "--port", str(PORT),
           "-c", "0" if CTX == "max" else CTX, "--jinja"]
    if not THINK:
        cmd += ["--reasoning-budget", "0"]
    cmd += shlex.split(os.environ.get("LLAMA_ARGS", ""))
    with open(LOG, "wb") as log:
        srv = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                               stdin=subprocess.DEVNULL, start_new_session=True)
    info("loading %s ..." % os.path.basename(path))
    t0 = time.time()
    try:
        while not up():
            if srv.poll() is not None or time.time() - t0 > 600:
                print(open(LOG, errors="replace").read()[-1500:])
                info("server failed to start (full log: %s)" % LOG)
                stop()
                return False
            time.sleep(0.5)
    except KeyboardInterrupt:
        stop()
        return False
    model = os.path.basename(path)[:-5]
    global model_path
    model_path = path
    history.clear()
    info("ready: %s" % model)
    return True


# ---------- models ----------
def ggufs(folder):
    try:
        names = sorted(os.listdir(folder))
    except OSError:
        return []
    return [os.path.join(folder, f) for f in names
            if f.lower().endswith(".gguf") and "mmproj" not in f.lower()]


def full_path(p):
    p = p.strip().strip("'\"")  # dragged-in paths arrive quoted
    return os.path.abspath(os.path.join(cwd, os.path.expanduser(p)))


def use(arg):
    """Load a .gguf file, or pick one from a folder."""
    path = full_path(arg)
    if os.path.isdir(path):
        ms = ggufs(path)
        if not ms:
            info("no .gguf files in %s" % path)
            return
        for i, m in enumerate(ms, 1):
            print("  %d  %s  (%.1f GB)" % (i, os.path.basename(m), os.path.getsize(m) / 1e9))
        n = ask("number? ")
        if not (n.isdigit() and 0 < int(n) <= len(ms)):
            return
        path = ms[int(n) - 1]
    if not os.path.isfile(path) or not path.lower().endswith(".gguf"):
        info("not a .gguf file: %s" % path)
        return
    start(path)


def hf(path):
    head = {"User-Agent": "llama-agent"}
    if os.environ.get("HF_TOKEN"):
        head["Authorization"] = "Bearer " + os.environ["HF_TOKEN"]
    req = urllib.request.Request("https://huggingface.co" + path, headers=head)
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def search(q):
    found[:] = [m["id"] for m in hf("/api/models?" + urllib.parse.urlencode(
        {"search": q, "filter": "gguf", "sort": "downloads", "limit": 10}))]
    for i, repo in enumerate(found, 1):
        print("  %d  %s" % (i, repo))
    info("/pull N   or   /pull N:Q8_0")


def pull(spec):
    repo, _, quant = spec.partition(":")
    if repo.isdigit() and 0 < int(repo) <= len(found):
        repo = found[int(repo) - 1]
    files = [s["rfilename"] for s in hf("/api/models/" + repo)["siblings"]]
    files = [f for f in files if f.endswith(".gguf") and "mmproj" not in f.lower()
             and not re.search(r"-\d{5}-of-\d{5}", f)]
    want = (quant or "q4_k_m").lower()
    hits = [f for f in files if want in f.lower()]
    if not hits:
        info("no '%s' file. Available:\n  %s" % (want, "\n  ".join(files) or "(no single-file gguf)"))
        return
    here = os.path.dirname(model_path) or cwd
    try:
        folder = input("save to folder [%s]: " % here).strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return
    folder = full_path(folder or here)
    os.makedirs(folder, exist_ok=True)
    dest = os.path.join(folder, os.path.basename(hits[0]))
    if not os.path.exists(dest):
        cmd = ["curl", "-L", "--fail", "-C", "-", "-o", dest + ".part",
               "https://huggingface.co/%s/resolve/main/%s" % (repo, urllib.parse.quote(hits[0]))]
        if os.environ.get("HF_TOKEN"):
            cmd += ["-H", "Authorization: Bearer " + os.environ["HF_TOKEN"]]
        if subprocess.call(cmd) != 0:
            info("download failed; run the same /pull to resume")
            return
        os.replace(dest + ".part", dest)
    if ask("Use it now? [Y/n] ") in ("", "y"):
        start(dest)


# ---------- chat ----------
# Many models are trained to call tools in XML or JSON. Turn those calls into a bash block.
XML_OPEN = re.compile(r"(?:<tool_call>\s*)?<function=[\w.-]+>\s*<parameter=(?:command|cmd)>\s*")
XML_END = re.compile(r"\s*</parameter>(?:\s*</function>)?(?:\s*</tool_call>)?")
JSON_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
TAGS = ("<think>", "<tool_call>", "<function=", "</parameter>")


def json_to_block(m):
    try:
        call = json.loads(m.group(1))
        args = call.get("arguments") or call.get("parameters") or {}
        return "```bash\n%s\n```" % (args.get("command") or args["cmd"])
    except (ValueError, KeyError, TypeError, AttributeError):
        return m.group(0)


def visible(raw):
    """What to show and remember. Holds back half-received tags so text never changes later."""
    out = raw if THINK else re.sub(r"<think>.*?(</think>\s*|$)", "", raw, flags=re.S)
    if mode == "agent":
        out = JSON_CALL.sub(json_to_block, out)
        out, opened = XML_OPEN.subn("```bash\n", out)
        if opened:
            out, closed = XML_END.subn("\n```", out)
            if not closed:
                out = out.rstrip()
        # a call that has started but cannot be converted yet
        start = re.search(r"<tool_call>(?!.*</tool_call>)|<function=(?![^<]*<parameter=[^>]*>)", out, re.S)
        if start:
            return out[:start.start()]
    for tag in TAGS:
        for n in range(len(tag) - 1, 0, -1):
            if out.endswith(tag[:n]):
                return out[:-n].rstrip() if tag == "</parameter>" else out[:-n]
    return out


def stream(messages):
    body = {"messages": messages, "stream": True, "cache_prompt": True,
            "temperature": 0.2 if mode == "agent" else 0.7, "max_tokens": 2048}
    if not THINK:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    raw = text = ""
    md = Markdown()
    thought_shown = False
    try:
        with urllib.request.urlopen(req) as r:
            for line in r:
                line = line.strip()
                if not line.startswith(b"data:") or line.endswith(b"[DONE]"):
                    continue
                choices = json.loads(line[5:]).get("choices") or [{}]
                delta = choices[0].get("delta") or {}
                thought = delta.get("reasoning_content")
                if thought and THINK:
                    print(paint("2", thought), end="", flush=True)
                    thought_shown = True
                raw += delta.get("content") or ""
                new = visible(raw)[len(text):]
                if new:
                    if thought_shown:
                        print()
                        thought_shown = False
                    md.feed(new)
                    text += new
                done = BLOCK.search(text) if mode == "agent" else None
                if done:
                    text = text[:done.end()]
                    break  # stop before the model invents the output
    finally:
        md.finish()
        global raw_reply
        raw_reply = raw
    return text


def reply(system):
    """Ask the model; if the context is full, forget old steps but keep the task."""
    while True:
        try:
            return stream(([{"role": "system", "content": system}] if system else []) + history)
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")
            if "context" in detail and len(history) > 3:
                del history[1:3]
                info("[context full: dropped an old step]")
                continue
            raise RuntimeError(detail[:300])


def run(cmd):
    global cwd
    with tempfile.NamedTemporaryFile() as where, tempfile.TemporaryFile() as out:
        # sudo needs the real terminal to ask for a password, so it stays in our session
        tty = bool(re.search(r"\bsudo\b", cmd))
        script = "trap 'pwd > %s' EXIT\n%s\n" % (shlex.quote(where.name), cmd)
        p = subprocess.Popen(["bash", "-c", script], cwd=cwd, stdin=subprocess.DEVNULL,
                             stdout=out, stderr=subprocess.STDOUT, start_new_session=not tty)
        note = ""
        try:
            p.wait(TIMEOUT)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            if tty:
                p.kill()
            else:
                os.killpg(p.pid, signal.SIGKILL)
            p.wait()
            note = "\n[stopped: timeout or Ctrl-C]"
        out.seek(0)
        text = out.read().decode(errors="replace").strip() + note
        new = open(where.name).read().strip()
        if os.path.isdir(new):
            cwd = new
    if len(text) > 2000:
        text = text[:1200] + "\n...[cut]...\n" + text[-700:]
    return p.returncode, text or "(no output)"


def agent(task):
    history.append({"role": "user", "content": task})
    last, retried = None, False
    for _ in range(MAX_STEPS):
        text = reply(SYSTEM.format(cwd=cwd, **FACTS))
        history.append({"role": "assistant", "content": text})
        m = BLOCK.search(text)
        if not m:
            # a call in a shape we cannot read: ask once more in the right one
            if ("<tool_call>" in raw_reply or "<function=" in raw_reply) and not retried:
                retried = True
                history.append({"role": "user", "content": "Wrong format. Reply with a ```bash code block."})
                continue
            return
        cmd = m.group(1).strip()
        if cmd == last:
            info("[same command twice: stopping]")
            return
        last = cmd
        risky = bool(DANGER.search(cmd))
        if risky or not auto:
            a = ask(paint("1;31", "⚠  risky command, run it? [y/N] ") if risky else paint("1;32", "▶  run it? [Y/n] "))
            if a not in (("y",) if risky else ("", "y")):
                history.append({"role": "user", "content": "I refused that command. Stop or try another."})
                continue
        info("running…")
        code, out = run(cmd)
        show_output(code, out)
        history.append({"role": "user", "content": "OUTPUT (exit %d):\n%s" % (code, out)})
    info("[step limit reached]")


HELP = """/model PATH (file or folder)  /search WORDS  /pull N|owner/repo[:QUANT]
/agent  /chat  /new  /auto  /cd DIR  /quit"""


def main():
    global mode, auto, cwd
    signal.signal(signal.SIGTERM, lambda *a: sys.exit(0))
    atexit.register(stop)
    args = [a for a in sys.argv[1:] if a != "--think"]
    arg = args[0] if args and args[0] not in ("agent", "chat") else ""
    if "chat" in args:
        mode = "chat"
    if arg:
        use(arg)
    while not model:
        try:
            path = input("path to .gguf file or folder (Enter to skip): ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not path:
            break
        use(path)
    info("/help for commands")
    while True:
        try:
            line = input(rl("\n%s %s %s " % (paint("1;36", mode), paint("2", model[:24]), paint("1;36", "❯")))).strip()
        except EOFError:
            break
        except KeyboardInterrupt:
            print()
            continue
        if not line:
            continue
        name, _, rest = line.partition(" ")
        rest = rest.strip()
        try:
            if name in ("/quit", "/q", "/exit"):
                break
            elif name == "/help":
                print(HELP)
            elif name == "/model":
                if rest:
                    use(rest)
                else:
                    info("current: %s\nusage: /model /path/to/model.gguf" % (model_path or "none"))
            elif name == "/search" and rest:
                search(rest)
            elif name == "/pull" and rest:
                pull(rest)
            elif name in ("/agent", "/chat"):
                mode = name[1:]
                history.clear()
            elif name == "/new":
                history.clear()
            elif name == "/auto":
                auto = not auto
                info("auto-run: %s" % auto)
            elif name == "/cd":
                d = os.path.join(cwd, os.path.expanduser(rest or "~"))
                if os.path.isdir(d):
                    cwd = os.path.abspath(d)
                info(cwd)
            elif name in ("/search", "/pull"):
                print(HELP)
            elif not model:
                info("no model loaded: /model /path/to/model.gguf")
            elif mode == "agent":
                agent(line)
            else:
                history.append({"role": "user", "content": line})
                history.append({"role": "assistant", "content": reply("")})
        except KeyboardInterrupt:
            info("\n[stopped]")
        except Exception as e:
            info("error: %s" % e)


main()
PYEOF
