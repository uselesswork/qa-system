import asyncio
import json
from types import SimpleNamespace
from unittest.mock import patch
import pytest
from src.observability import business_usage as usage


def test_calls_recorded_separately_and_no_prompt(monkeypatch):
    events = []
    monkeypatch.setenv('HUB_BUSINESS_USAGE_ENABLED', 'true')
    monkeypatch.setenv('HUB_BUSINESS_USAGE_PROVIDER', 'openai')
    monkeypatch.setattr(usage, 'submit', events.append)
    async def fake():
        return SimpleNamespace(model=None, usage=None)
    async def run():
        marker = usage.business_request.set(True)
        try:
            with usage.kind('query_rewrite'):
                await usage.observe(fake)
            with usage.kind('evidence_analysis'):
                await usage.observe(fake)
        finally:
            usage.business_request.reset(marker)
    asyncio.run(run())
    assert len(events) == 2 and events[0]['requestId'] != events[1]['requestId']
    assert [e['callType'] for e in events] == ['query_rewrite', 'evidence_analysis']
    assert all(e['modelId'] is None and e['inputTokens'] is None for e in events)
    assert 'prompt' not in json.dumps(events)


def test_timeout_and_cancellation_preserve_semantics(monkeypatch):
    events = []
    monkeypatch.setenv('HUB_BUSINESS_USAGE_ENABLED', 'true')
    monkeypatch.setenv('HUB_BUSINESS_USAGE_PROVIDER', 'openai')
    monkeypatch.setattr(usage, 'submit', events.append)
    async def fail():
        raise TimeoutError('sensitive')
    async def cancel():
        raise asyncio.CancelledError()
    async def run():
        marker = usage.business_request.set(True)
        try:
            with pytest.raises(TimeoutError):
                await usage.observe(fail)
            with pytest.raises(asyncio.CancelledError):
                await usage.observe(cancel)
        finally:
            usage.business_request.reset(marker)
    asyncio.run(run())
    assert len(events) == 1 and events[0]['errorType'] == 'timeout'
    assert 'sensitive' not in json.dumps(events)


def test_outbox_conflict_and_first_five_do_not_block(tmp_path, monkeypatch):
    monkeypatch.setenv('HUB_BUSINESS_USAGE_PROVIDER', 'openai')
    box = usage.Outbox(tmp_path / 'outbox.sqlite')
    events = [usage.new_call('answer_generation') for _ in range(6)]
    for e in events:
        box.enqueue(e)
    assert box.enqueue(events[0]) is False
    with pytest.raises(ValueError):
        box.enqueue({**events[0], 'latencyMs': 42})
    class Reply:
        status = 201
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def read(self, size): return json.dumps({'accepted': True, 'requestId': events[5]['requestId']}).encode()
    def send(request, timeout):
        body = json.loads(request.data)
        if body['requestId'] != events[5]['requestId']:
            raise TimeoutError()
        return Reply()
    with patch.object(usage, 'urlopen', send):
        assert usage.send_pending(box, 'http://example.test', 5) == (0, 5)
        assert usage.send_pending(box, 'http://example.test', 5) == (1, 0)
    with box.connect() as db:
        assert db.execute('SELECT count(*) FROM pending').fetchone()[0] == 5


def test_disabled_does_not_submit(monkeypatch):
    monkeypatch.delenv('HUB_BUSINESS_USAGE_ENABLED', raising=False)
    monkeypatch.setattr(usage, 'submit', lambda event: pytest.fail('unexpected submission'))
    async def fake(): return 'result'
    marker = usage.business_request.set(True)
    try:
        assert asyncio.run(usage.observe(fake)) == 'result'
    finally:
        usage.business_request.reset(marker)


def test_stream_cancel_does_not_report_success(monkeypatch):
    from src.llms.openai_chat import OpenAIChatLLM
    events = []
    monkeypatch.setenv('HUB_BUSINESS_USAGE_ENABLED', 'true')
    monkeypatch.setenv('HUB_BUSINESS_USAGE_PROVIDER', 'openai')
    monkeypatch.setattr('src.llms.openai_chat.submit', events.append)
    async def create(**kwargs):
        async def stream():
            yield SimpleNamespace(model='test-model', usage=None, choices=[SimpleNamespace(delta=SimpleNamespace(content='text'))])
            yield SimpleNamespace(model='test-model', usage=None, choices=[])
        return stream()
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    async def run():
        marker = usage.business_request.set(True)
        try:
            stream = OpenAIChatLLM(client=client).stream_generate('secret')
            assert await anext(stream) == 'text'
            await stream.aclose()
        finally:
            usage.business_request.reset(marker)
    asyncio.run(run())
    assert events == []
