"""Optional business-call metadata. Never accepts prompt or response content."""
import json
import asyncio
import logging
import os
import queue
import re
import sqlite3
import threading
import time
from contextlib import closing, contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from uuid import uuid4
from openai import APIError, APITimeoutError

logger = logging.getLogger(__name__)
call_type = ContextVar('business_call_type', default=None)
business_request = ContextVar('business_request', default=False)
FIELDS = frozenset({'requestId', 'source', 'callType', 'provider', 'modelId', 'startedAt', 'latencyMs', 'status', 'errorType', 'inputTokens', 'outputTokens', 'priceVersion'})
TYPES = frozenset({'query_rewrite', 'answer_generation', 'evidence_analysis', 'web_search', 'web_context', 'stream_answer'})
_events = queue.Queue(maxsize=256)
_lock = threading.Lock()
_started = False


@contextmanager
def kind(value):
    token = call_type.set(value)
    try:
        yield
    finally:
        call_type.reset(token)


def configured():
    return (os.getenv('HUB_BUSINESS_USAGE_ENABLED', '').lower() in ('1', 'true', 'yes')
            and os.getenv('HUB_BUSINESS_USAGE_PROVIDER') in ('openai', 'deepseek'))


def enabled():
    return business_request.get() and configured()


def new_call(kind_name):
    return {'requestId': uuid4().hex, 'source': 'qa-system', 'callType': kind_name,
            'provider': os.getenv('HUB_BUSINESS_USAGE_PROVIDER', ''), 'modelId': None,
            'startedAt': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%S.%fZ'),
            'latencyMs': None, 'status': 'error', 'errorType': 'unexpected_error',
            'inputTokens': None, 'outputTokens': None,
            'priceVersion': os.getenv('HUB_BUSINESS_USAGE_PRICE_VERSION') or None}


def safe_model(value, length=128):
    return value if isinstance(value, str) and re.fullmatch(r'[A-Za-z0-9._:-]{1,' + str(length) + r'}', value) else None


def tokens(value):
    return value if type(value) is int and 0 <= value <= 1000000000 else None


def capture_response(event, response, response_api=False):
    """Untrusted provider metadata must never change business behaviour."""
    try:
        event['modelId'] = safe_model(getattr(response, 'model', None)) or event['modelId']
        metadata = getattr(response, 'usage', None)
        if metadata is not None:
            event['inputTokens'] = tokens(getattr(metadata, 'input_tokens' if response_api else 'prompt_tokens', None))
            event['outputTokens'] = tokens(getattr(metadata, 'output_tokens' if response_api else 'completion_tokens', None))
    except Exception:
        logger.warning('Business usage metadata unavailable.')


def finish(event, started):
    try:
        event['latencyMs'] = min(1000000000, max(0, round((time.perf_counter() - started) * 1000)))
        submit(event)
    except Exception:
        logger.warning('Business usage metadata could not be submitted.')


async def observe(invoke, fallback_type='answer_generation', response_api=False):
    """Record a single provider request, without changing its return or exception."""
    if not enabled():
        return await invoke()
    event = new_call(call_type.get() or fallback_type)
    started = time.perf_counter()
    try:
        response = await invoke()
        capture_response(event, response, response_api)
        event['status'], event['errorType'] = 'success', None
        return response
    except BaseException as exc:
        if isinstance(exc, (asyncio.CancelledError, GeneratorExit)):
            # Cancellation does not prove a provider-side failure.
            event = None
        elif isinstance(exc, (APITimeoutError, TimeoutError)):
            event['errorType'] = 'timeout'
        elif isinstance(exc, APIError):
            event['errorType'] = 'provider_error'
        else:
            event['errorType'] = 'unexpected_error'
        raise
    finally:
        if event is not None:
            finish(event, started)


async def generate_as(llm, prompt, name):
    with kind(name):
        return await llm.generate(prompt)


class Outbox:
    def __init__(self, path, limit=10000):
        self.path, self.limit = Path(path), limit

    def connect(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.path, timeout=0.1)
        db.execute('PRAGMA busy_timeout=100')
        db.execute('CREATE TABLE IF NOT EXISTS pending (request_id TEXT PRIMARY KEY, payload TEXT NOT NULL, next_attempt REAL NOT NULL DEFAULT 0, attempts INTEGER NOT NULL DEFAULT 0, last_error TEXT)')
        return db

    def enqueue(self, event):
        if set(event) != FIELDS or event['source'] != 'qa-system' or event['callType'] not in TYPES or event['provider'] not in ('openai', 'deepseek'):
            raise ValueError('invalid event')
        if not re.fullmatch(r'[a-f0-9]{32}', event['requestId']):
            raise ValueError('invalid id')
        if event['status'] not in ('success', 'error') or (event['status'] == 'success' and event['errorType'] is not None) or (event['status'] == 'error' and event['errorType'] not in ('timeout', 'provider_error', 'invalid_response', 'unexpected_error')):
            raise ValueError('invalid status')
        if not isinstance(event['startedAt'], str) or not re.fullmatch(r'\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{6}Z', event['startedAt']):
            raise ValueError('invalid timestamp')
        for field in ('latencyMs', 'inputTokens', 'outputTokens'):
            if event[field] is not None and tokens(event[field]) is None:
                raise ValueError('invalid numeric field')
        if event['modelId'] is not None and safe_model(event['modelId']) is None:
            raise ValueError('invalid model')
        if event['priceVersion'] is not None and safe_model(event['priceVersion'], 64) is None:
            raise ValueError('invalid price version')
        data = json.dumps(event, sort_keys=True, separators=(',', ':'), ensure_ascii=True)
        with closing(self.connect()) as db, db:
            db.execute('BEGIN IMMEDIATE')
            old = db.execute('SELECT payload FROM pending WHERE request_id=?', (event['requestId'],)).fetchone()
            if old:
                if old[0] != data:
                    raise ValueError('request id conflict')
                return False
            if db.execute('SELECT count(*) FROM pending').fetchone()[0] >= self.limit:
                raise OverflowError('outbox full')
            db.execute('INSERT INTO pending(request_id,payload) VALUES (?,?)', (event['requestId'], data))
            return True

    def pending(self, limit=100):
        with closing(self.connect()) as db:
            return [json.loads(row[0]) for row in db.execute('SELECT payload FROM pending WHERE next_attempt<=? ORDER BY rowid LIMIT ?', (time.time(), limit))]

    def complete(self, event, accepted, reason='unconfirmed'):
        data = json.dumps(event, sort_keys=True, separators=(',', ':'), ensure_ascii=True)
        with closing(self.connect()) as db, db:
            if accepted:
                db.execute('DELETE FROM pending WHERE request_id=? AND payload=?', (event['requestId'], data))
            else:
                db.execute('UPDATE pending SET attempts=attempts+1, next_attempt=?, last_error=? WHERE request_id=? AND payload=?', (time.time()+60, reason, event['requestId'], data))


def send_pending(outbox, url, limit=5):
    sent = failed = 0
    for event in outbox.pending(limit):
        request = Request(url.rstrip('/') + '/api/business-calls', data=json.dumps(event).encode(), headers={'Content-Type': 'application/json'}, method='POST')
        reason = 'unconfirmed'
        try:
            with urlopen(request, timeout=2) as response:
                payload = json.loads(response.read(8193))
                accepted = response.status in (200, 201) and payload.get('accepted') is True and payload.get('requestId') == event['requestId']
        except HTTPError as exc:
            accepted = False
            reason = 'conflict' if exc.code == 409 else 'http_error'
        except (URLError, TimeoutError, OSError, ValueError, TypeError, AttributeError):
            accepted = False
            reason = 'delivery_error'
        outbox.complete(event, accepted, reason)
        sent += int(accepted)
        failed += int(not accepted)
    return sent, failed


def outbox():
    return Outbox(os.getenv('HUB_BUSINESS_USAGE_PATH', '.runtime/business-usage/outbox.sqlite'))


def _worker():
    while True:
        try:
            try:
                event = _events.get(timeout=10)
            except queue.Empty:
                event = None
            if event is not None:
                try:
                    outbox().enqueue(event)
                finally:
                    _events.task_done()
            url = os.getenv('HUB_BUSINESS_USAGE_URL', '')
            if url:
                send_pending(outbox(), url)
        except Exception:
            logger.warning('Business usage enqueue or delivery failed; check local outbox and configuration.')


def start_sender():
    global _started
    try:
        with _lock:
            if not _started:
                threading.Thread(target=_worker, name='business-usage', daemon=True).start()
                _started = True
    except Exception:
        logger.warning('Business usage sender could not be started.')


def submit(event):
    try:
        start_sender()
        _events.put_nowait(event)
    except Exception:
        logger.warning('Business usage in-memory queue unavailable or full.')
