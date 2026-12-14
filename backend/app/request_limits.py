"""Small ASGI guards for request bodies that need a hard streaming-size bound."""
from __future__ import annotations

import json
from typing import Any, Awaitable, Callable

ASGIApp = Callable[[dict[str, Any], Callable, Callable], Awaitable[None]]


class RequestBodySizeLimitMiddleware:
    """Cap actual ASGI request bytes before framework parsers spool upload files.

    Content-Length checks are useful fast rejections but do not cover chunked or
    headerless requests. This middleware counts incoming request messages for
    selected paths and replaces an oversized request's response with a 413.
    """

    def __init__(self, app: ASGIApp, limits: dict[tuple[str, str], tuple[int, str]]):
        self.app = app
        self.limits = dict(limits)

    async def __call__(self, scope: dict[str, Any], receive: Callable, send: Callable) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        limit_entry = self.limits.get((str(scope.get("method", "")).upper(),
                                       str(scope.get("path", ""))))
        if limit_entry is None:
            await self.app(scope, receive, send)
            return

        max_bytes, detail = limit_entry
        received_bytes = 0
        oversized = False
        rejection_sent = False
        downstream_response_started = False

        async def limited_receive():
            nonlocal received_bytes, oversized
            if oversized:
                return {"type": "http.request", "body": b"", "more_body": False}
            message = await receive()
            if message.get("type") == "http.request":
                body = message.get("body", b"")
                if received_bytes + len(body) > max_bytes:
                    oversized = True
                    return {"type": "http.request", "body": b"", "more_body": False}
                received_bytes += len(body)
            return message

        async def send_rejection(original_headers=()):
            nonlocal rejection_sent
            if rejection_sent:
                return
            body = json.dumps({"detail": detail}, separators=(",", ":")).encode("utf-8")
            headers = [(key, value) for key, value in original_headers
                       if key.lower() not in {b"content-length", b"content-type", b"transfer-encoding"}]
            headers.extend([
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode("ascii")),
                (b"cache-control", b"no-store, private"),
            ])
            await send({"type": "http.response.start", "status": 413, "headers": headers})
            await send({"type": "http.response.body", "body": body, "more_body": False})
            rejection_sent = True

        async def limited_send(message):
            nonlocal downstream_response_started
            if not oversized:
                if message.get("type") == "http.response.start":
                    downstream_response_started = True
                await send(message)
                return
            if message.get("type") == "http.response.start":
                if not downstream_response_started:
                    await send_rejection(message.get("headers", ()))
                return
            if message.get("type") == "http.response.body":
                if not downstream_response_started:
                    await send_rejection()
                return
            if not rejection_sent:
                await send_rejection()

        try:
            await self.app(scope, limited_receive, limited_send)
        except Exception:
            if not oversized:
                raise
        if oversized and not rejection_sent and not downstream_response_started:
            await send_rejection()
