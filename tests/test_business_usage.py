import asyncio
import json
import concurrent.futures
from types import SimpleNamespace
from urllib.error import HTTPError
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
    monkeypatch.setattr(usage, 'submit', events.append)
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


def test_web_request_generates_distinct_private_events(monkeypatch):
    import httpx
    from fastapi import FastAPI
    from src.llms.openai_chat import OpenAIChatLLM
    from src.observability.http import request_log_middleware

    events = []
    monkeypatch.setenv('HUB_BUSINESS_USAGE_ENABLED', 'true')
    monkeypatch.setenv('HUB_BUSINESS_USAGE_PROVIDER', 'openai')
    monkeypatch.setattr(usage, 'submit', events.append)
    async def create(**kwargs):
        return SimpleNamespace(model='provider-model', usage=SimpleNamespace(prompt_tokens=7, completion_tokens=3, total_tokens=10),
                               choices=[SimpleNamespace(message=SimpleNamespace(content='private-answer'))])
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    llm = OpenAIChatLLM(client=client)
    app = FastAPI()
    app.middleware('http')(request_log_middleware)

    @app.post('/test')
    async def endpoint():
        await usage.generate_as(llm, 'private-query private-document private-key', 'query_rewrite')
        await usage.generate_as(llm, 'private-prompt', 'evidence_analysis')
        answer = await llm.generate('private-prompt')
        return {'answer': answer.content}

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as http:
            result = await http.post('/test')
            assert result.status_code == 200 and result.json()['answer'] == 'private-answer'
    asyncio.run(scenario())
    assert [e['callType'] for e in events] == ['query_rewrite', 'evidence_analysis', 'answer_generation']
    assert len({e['requestId'] for e in events}) == 3
    assert all(e['modelId'] == 'provider-model' and e['inputTokens'] == 7 and e['outputTokens'] == 3 for e in events)
    assert 'private' not in json.dumps(events)


def test_metadata_capture_failure_does_not_change_provider_result(monkeypatch):
    events = []
    monkeypatch.setenv('HUB_BUSINESS_USAGE_ENABLED', 'true')
    monkeypatch.setenv('HUB_BUSINESS_USAGE_PROVIDER', 'openai')
    monkeypatch.setattr(usage, 'submit', events.append)
    class BrokenMetadata:
        @property
        def model(self): raise RuntimeError('sensitive')
    response = BrokenMetadata()
    async def provider(): return response
    marker = usage.business_request.set(True)
    try:
        assert asyncio.run(usage.observe(provider)) is response
    finally:
        usage.business_request.reset(marker)
    assert events[0]['status'] == 'success' and events[0]['modelId'] is None


def test_conflict_is_recorded_and_retry_preserves_id(tmp_path, monkeypatch):
    monkeypatch.setenv('HUB_BUSINESS_USAGE_PROVIDER', 'openai')
    box = usage.Outbox(tmp_path / 'queue.sqlite')
    event = usage.new_call('answer_generation')
    box.enqueue(event)
    sent_ids = []
    def conflict(request, timeout):
        sent_ids.append(json.loads(request.data)['requestId'])
        raise HTTPError(request.full_url, 409, 'conflict', {}, None)
    with patch.object(usage, 'urlopen', conflict):
        assert usage.send_pending(box, 'http://example.test') == (0, 1)
    with box.connect() as db:
        assert db.execute('SELECT last_error FROM pending').fetchone()[0] == 'conflict'
        db.execute('UPDATE pending SET next_attempt=0')
    class Reply:
        status = 200
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def read(self, size): return json.dumps({'accepted': True, 'requestId': event['requestId']}).encode()
    def confirm(request, timeout):
        sent_ids.append(json.loads(request.data)['requestId'])
        return Reply()
    with patch.object(usage, 'urlopen', confirm):
        assert usage.send_pending(box, 'http://example.test') == (1, 0)
    assert sent_ids == [event['requestId'], event['requestId']]
    assert box.pending() == []


def test_queue_capacity_and_concurrent_writes(tmp_path, monkeypatch):
    monkeypatch.setenv('HUB_BUSINESS_USAGE_PROVIDER', 'openai')
    box = usage.Outbox(tmp_path / 'queue.sqlite', limit=20)
    box.connect().close()
    events = [usage.new_call('answer_generation') for _ in range(20)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        assert all(executor.map(box.enqueue, events))
    with pytest.raises(OverflowError):
        box.enqueue(usage.new_call('answer_generation'))
    assert len(box.pending()) == 20


def test_outbox_survives_reopen_and_rejects_unexpected_fields(tmp_path, monkeypatch):
    monkeypatch.setenv('HUB_BUSINESS_USAGE_PROVIDER', 'openai')
    path = tmp_path / 'queue.sqlite'
    event = usage.new_call('answer_generation')
    first = usage.Outbox(path)
    with pytest.raises(ValueError):
        first.enqueue({**event, 'prompt': 'private-prompt'})
    first.enqueue(event)
    assert usage.Outbox(path).pending() == [event]
    assert b'private-prompt' not in path.read_bytes()
