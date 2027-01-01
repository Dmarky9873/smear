"""Exercise the dashboard read endpoint through ASGI without live Git requests."""

import asyncio
from email.message import Message
import json
from threading import Event
import unittest
from unittest.mock import patch

from backend import shmir_revision as revision
from backend.server import create_app

SHA = "a1" * 20
PACKET = b"0046" + SHA.encode() + b" refs/heads/shmir-history\n"


class RevisionSourceTests(unittest.TestCase):
    def setUp(self):
        self.client = self.enterContext(patch.object(revision, "HTTPSConnection"))
        self.connection = self.client.return_value
        self.response = self.connection.getresponse.return_value
        self.response.status = 200
        self.response.headers = Message()
        self.response.headers["Content-Type"] = "application/x-git-upload-pack-advertisement"
        self.response.read.return_value = b"001e# service=git-upload-pack\n0000" + PACKET + b"0000"

    def test_fixed_anonymous_request_and_bounded_read(self):
        self.assertEqual(revision._fetch_revision(), SHA)
        self.client.assert_called_once_with("github.com", timeout=3)
        self.connection.request.assert_called_once_with(
            "GET", "/Dmarky9873/smear.git/info/refs?service=git-upload-pack",
            headers={"User-Agent": "Shmir-Dashboard/1"},
        )
        self.response.read.assert_called_once_with(512 * 1024 + 1)
        self.connection.close.assert_called_once()

    def test_redirect_and_unexpected_responses_are_rejected(self):
        self.response.status = 302
        self.response.headers["Location"] = "https://example.invalid/"
        self.assertIsNone(revision._fetch_revision())
        self.connection.request.assert_called_once()
        self.response.read.assert_not_called()
        self.response.status = 200
        for body in (b"", PACKET * 2, PACKET.replace(b"a", b"z", 1),
                     PACKET.replace(b"history", b"history-test"), PACKET + bytes(512 * 1024)):
            self.response.read.return_value = body
            self.assertIsNone(revision._fetch_revision())
        self.response.read.side_effect = TimeoutError()
        self.assertIsNone(revision._fetch_revision())


async def request(app, method="GET", path="/shmir/revision"):
    messages = []

    async def receive():
        return {"type": "http.request", "body": b""}

    async def send(message):
        messages.append(message)

    await app({
        "type": "http", "method": method, "path": path, "query_string": b"",
        "scheme": "https", "headers": [(b"origin", b"https://dashboard.invalid")],
    }, receive, send)
    start, body = messages
    return start["status"], dict(start["headers"]), json.loads(body["body"])


class RevisionRouteTests(unittest.IsolatedAsyncioTestCase):
    async def test_get_only_public_headers_and_cached_failure(self):
        with patch.object(revision, "_fetch_revision", side_effect=[None, SHA]) as fetch, \
                patch.object(revision, "monotonic", return_value=5) as clock:
            app = create_app()
            self.assertEqual((await request(app, "POST"))[0], 405)
            health, headers, _ = await request(app, path="/health")
            self.assertEqual(health, 200)
            self.assertNotIn(b"access-control-allow-origin", headers)
            fetch.assert_not_called()
            for _ in range(2):
                status, headers, _ = await request(app)
                self.assertEqual(status, 503)
                self.assertEqual(headers[b"access-control-allow-origin"], b"*")
                self.assertEqual(headers[b"cache-control"], b"no-store")
            fetch.assert_called_once_with()
            clock.return_value += 10
            status, headers, payload = await request(app)
            self.assertEqual((status, payload), (200, {"revision": SHA}))
            self.assertEqual(headers[b"access-control-allow-origin"], b"*")
            self.assertEqual(headers[b"cache-control"], b"no-store")
            self.assertEqual(fetch.call_count, 2)

    async def test_overlapping_requests_share_one_fetch_without_blocking_health(self):
        entered, finish = Event(), Event()

        def lookup():
            entered.set()
            return SHA if finish.wait(2) else None

        app = create_app()
        with patch.object(revision, "_fetch_revision", side_effect=lookup) as fetch:
            group = asyncio.gather(*(request(app) for _ in range(6)))
            try:
                self.assertTrue(await asyncio.to_thread(entered.wait, 1))
                self.assertEqual((await request(app, path="/health"))[0], 200)
            finally:
                finish.set()
            responses = await group
            self.assertTrue(all(status == 200 for status, _, _ in responses))
            fetch.assert_called_once_with()
