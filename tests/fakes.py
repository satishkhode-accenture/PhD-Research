"""Shared test doubles."""


class _Block:
    def __init__(self, text):
        self.text = text


class _Resp:
    def __init__(self, text):
        self.content = [_Block(text)]


class _Messages:
    def __init__(self, owner):
        self._o = owner

    def create(self, **kwargs):
        self._o.calls.append(kwargs)
        r = self._o.reply
        if isinstance(r, Exception):
            raise r
        return _Resp(r)


class FakeClient:
    """Minimal stand-in for anthropic.Anthropic: client.messages.create(...)."""

    def __init__(self, reply):
        self.reply = reply
        self.calls = []
        self.messages = _Messages(self)
