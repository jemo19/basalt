"""Mistral 5 Nano Preview text turns (Tekken v15) and streaming reply parser."""
from __future__ import annotations

import json

from serve import frontend
from serve.frontend import Event, ToolCall
from serve.models import Dialect

OPEN, CLOSE = "[THINK]", "[/THINK]"
CALL, ARGS = "[TOOL_CALLS]", "[ARGS]"


def _json(x):
    return json.dumps(x, ensure_ascii=False, allow_nan=False)


def _text(value):
    if isinstance(value, list):
        if any(not isinstance(x, dict) or x.get("type") not in ("text", "input_text", "output_text") for x in value):
            raise ValueError("Mistral 5 Nano supports text only")
        return "".join(x.get("text", "") for x in value)
    return value or ""


class Template:
    source = "Mistral 5 Nano v15 encoder (serve/models/mistral5.py)"

    def render(self, messages, tools=None, **kwargs):
        return self.render_spans(messages, tools, **kwargs)[0]

    def render_spans(self, messages, tools=None, add_generation_prompt=True, enable_thinking=True,
                     reasoning_effort=None, preserve_thinking=False, **_):
        if not messages:
            raise ValueError("expected a nonempty conversation")
        parts, plain, cuts = [], [], []
        length = 0

        def add(text, data=False):
            nonlocal length
            if not text:
                return
            if length:
                cuts.append(length)
            if data:
                plain.append((length, length + len(text)))
            parts.append(text)
            length += len(text)

        def block(name, value):
            add("[" + name + "]")
            add(value, True)
            add("[/" + name + "]")

        add("<s>")
        i = 0
        system = []
        while i < len(messages) and messages[i]["role"] in ("system", "developer"):
            system.append(_text(messages[i].get("content")))
            i += 1
        if system:
            block("SYSTEM_PROMPT", "\n\n".join(system))
        if tools:
            block("AVAILABLE_TOOLS", _json(tools))
        if enable_thinking is not False:
            effort = reasoning_effort or "high"
            if effort not in ("low", "high", "max"):
                raise ValueError("expected low, high or max")
            block("MODEL_SETTINGS", _json({"reasoning_effort": effort}))
        for m in messages[i:]:
            role = m["role"]
            text = _text(m.get("content"))
            if role == "user":
                block("INST", text)
            elif role == "assistant":
                if preserve_thinking and m.get("reasoning_content"):
                    block("THINK", m["reasoning_content"])
                add(text, True)
                for call in m.get("tool_calls") or []:
                    fn = call["function"]
                    args = fn.get("arguments", {})
                    add(CALL)
                    add(fn["name"], True)
                    add(ARGS)
                    add(_json(json.loads(args) if isinstance(args, str) else args), True)
                add("</s>")
            elif role == "tool":
                block("TOOL_RESULTS", text)
            else:
                raise ValueError(f"unsupported role in conversation: {role}")
        # Explicit off is a local empty-reasoning prefix. The official default is high.
        if add_generation_prompt and enable_thinking is False:
            block("THINK", "")
        return "".join(parts), plain, cuts


class Parser:
    def __init__(self, tools, stream_tools):
        self.buf = ""
        self.state = "content"
        self.allowed = {t.get("function", t).get("name") for t in tools or []}
        self.stream_tools = stream_tools

    def feed(self, delta):
        self.buf += delta
        out = []
        while self.buf:
            if self.state == "call":
                name, sep, args = self.buf.partition(ARGS)
                if not sep:
                    break
                args = args.lstrip()
                try:
                    obj, end = json.JSONDecoder().raw_decode(args)
                except ValueError:
                    break
                if not isinstance(obj, dict) or name not in self.allowed:
                    self.buf = ""
                    self.state = "invalid"
                    break
                call = ToolCall(name, obj)
                if self.stream_tools:
                    out.extend([Event("tool_start", call=call), Event("tool_args", args[:end], call=call)])
                out.append(Event("tool_call", call=call))
                self.buf = args[end:]
                self.state = "content"
                continue
            if self.state == "invalid":
                self.buf = ""
                break
            tags = {CLOSE: "content"} if self.state == "reasoning" else {OPEN: "reasoning", CLOSE: "content"}
            if self.allowed and self.state == "content":
                tags[CALL] = "call"
            first = min(((self.buf.find(tag), tag) for tag in tags if tag in self.buf), default=None)
            if first is None:
                keep = max((i for tag in tags for i in range(1, len(tag)) if self.buf.endswith(tag[:i])), default=0)
                n = len(self.buf) - keep
                if n:
                    out.append(Event(self.state, self.buf[:n]))
                    self.buf = self.buf[n:]
                break
            i, tag = first
            if i:
                out.append(Event(self.state, self.buf[:i]))
            self.state = tags[tag]
            self.buf = self.buf[i + len(tag):]
        return out

    def finish(self, capped=False):
        tail, self.buf = self.buf, ""
        if tail and self.state in ("reasoning", "content"):
            return [Event(self.state, tail)]
        return []


class Mistral5(Dialect):
    name = "mistral5"
    uses_template_source = False
    stop_texts = ("</s>",)
    reasoning_close = CLOSE
    call_newlines = 0
    caps = {"supports_tool_calls": True, "supports_parallel_tool_calls": True, "supports_reasoning_effort": True,
            "supports_system_role": True, "supports_preserve_reasoning": True}

    def effort_level(self, level):
        if isinstance(level, int):
            raise ValueError("expected a named reasoning effort")
        return {"xhigh": "max", "medium": "high"}.get(level, level)

    def template(self, source):
        return Template()

    def parser(self, thinking, tools, stream_tools=True):
        return Parser(tools, stream_tools)

    def literal_tags(self, controls):
        return frontend.literal_tags(controls)

    def forced_opening(self, name):
        raise ValueError("Mistral 5 Nano supports automatic tool choice only")
