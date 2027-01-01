"""Public dashboard pointer to the latest immutable simulation results."""

from __future__ import annotations

import asyncio
from http.client import HTTPException, HTTPSConnection
import re
from time import monotonic

from fastapi import FastAPI
from fastapi.responses import JSONResponse

_PATH = "/Dmarky9873/smear.git/info/refs?service=git-upload-pack"
_LIMIT = 512 * 1024
_HEADERS = {"Access-Control-Allow-Origin": "*", "Cache-Control": "no-store"}


def _fetch_revision() -> str | None:
    # Read only the public Git ref advertisement. HTTPSConnection never follows
    # redirects or forwards any cookies, credentials or client-supplied URLs.
    connection = HTTPSConnection("github.com", timeout=3)
    try:
        connection.request("GET", _PATH, headers={"User-Agent": "Shmir-Dashboard/1"})
        response = connection.getresponse()
        if response.status != 200 or response.headers.get_content_type() != "application/x-git-upload-pack-advertisement":
            return None
        body = response.read(_LIMIT + 1)
        if len(body) > _LIMIT:
            return None
        # Git prefixes this SHA-1 ref line with the four-byte packet length.
        matches = re.findall(rb"0046([0-9a-f]{40}) refs/heads/shmir-history\n", body)
        return matches[0].decode("ascii") if len(matches) == 1 else None
    except (OSError, HTTPException):
        return None
    finally:
        connection.close()


def install_revision_route(app: FastAPI) -> None:
    pending: asyncio.Task | None = None
    expires = 0.0

    @app.get("/shmir/revision")
    async def shmir_revision() -> JSONResponse:
        nonlocal pending, expires
        # Each server process shares one on-demand lookup across viewers.
        # There is no suspension between checking the cache and filling it.
        now = monotonic()
        if pending is None or (now >= expires and pending.done()):
            pending = asyncio.create_task(asyncio.to_thread(_fetch_revision))
            expires = now + 10
        try:
            revision = await asyncio.wait_for(asyncio.shield(pending), timeout=4)
        except asyncio.TimeoutError:
            revision = None
        if revision is None:
            return JSONResponse({"detail": "Results temporarily unavailable"}, 503, headers=_HEADERS)
        return JSONResponse({"revision": revision}, headers=_HEADERS)
