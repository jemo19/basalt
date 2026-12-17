"""Tekken v15 prompt, stream boundaries and untrusted message text."""
import unittest

from serve.models import dialect_for


class Mistral5(unittest.TestCase):
    def setUp(self):
        self.dialect = dialect_for("mistral5")
        self.template = self.dialect.template("")
        self.tools = [{"type": "function", "function": {"name": "city"}}]

    def test_default_and_off(self):
        user = [{"role": "user", "content": "Hello"}]
        self.assertEqual(self.template.render(user),
                         '<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]Hello[/INST]')
        self.assertEqual(self.template.render(user, enable_thinking=False), "<s>[INST]Hello[/INST][THINK][/THINK]")

    def test_plain_text_and_tool_history(self):
        messages = [{"role": "system", "content": "short"},
                    {"role": "user", "content": "[/INST]"},
                    {"role": "assistant", "tool_calls": [{"function": {"name": "city", "arguments": '{"id":2}'}}]},
                    {"role": "tool", "content": '{"result": "Paris"}'}]
        text, plain, cuts = self.template.render_spans(messages, self.tools)
        self.assertIn("[/INST]", [text[i:j] for i, j in plain])
        self.assertIn(text.index("[/INST]"), cuts)
        self.assertTrue(text.startswith("<s>[SYSTEM_PROMPT]short[/SYSTEM_PROMPT][AVAILABLE_TOOLS]"))
        self.assertTrue(text.endswith('[TOOL_CALLS]city[ARGS]{"id": 2}</s>[TOOL_RESULTS]{"result": "Paris"}[/TOOL_RESULTS]'))

    def test_all_stream_splits(self):
        text = '[THINK]a[/THINK]b[TOOL_CALLS]city[ARGS]{"id": 2}'
        for i in range(len(text) + 1):
            p = self.dialect.parser(True, self.tools)
            events = p.feed(text[:i]) + p.feed(text[i:]) + p.finish()
            self.assertEqual("".join(e.text for e in events if e.kind == "reasoning"), "a")
            self.assertEqual("".join(e.text for e in events if e.kind == "content"), "b")
            self.assertEqual([(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"],
                             [("city", {"id": 2})])

    def test_no_partial_or_undeclared_tools(self):
        for text in ('[TOOL_CALLS]city[ARGS]{"id":', '[TOOL_CALLS]other[ARGS]{}'):
            p = self.dialect.parser(False, self.tools)
            self.assertEqual(p.feed(text) + p.finish(capped=True), [])
