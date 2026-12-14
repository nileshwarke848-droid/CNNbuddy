import asyncio

from app.request_limits import RequestBodySizeLimitMiddleware


def _run_asgi(path, chunks, headers=()):
    messages = [
        {"type": "http.request", "body": chunk,
         "more_body": index < len(chunks) - 1}
        for index, chunk in enumerate(chunks)
    ]
    if not messages:
        messages = [{"type": "http.request", "body": b"", "more_body": False}]
    received = []
    sent = []

    async def receive():
        message = messages.pop(0)
        received.append(message)
        return message

    async def send(message):
        sent.append(message)

    async def echo_app(_scope, inner_receive, inner_send):
        body = bytearray()
        while True:
            message = await inner_receive()
            if message["type"] != "http.request":
                break
            body.extend(message.get("body", b""))
            if not message.get("more_body", False):
                break
        await inner_send({"type": "http.response.start", "status": 200, "headers": []})
        await inner_send({"type": "http.response.body", "body": bytes(body), "more_body": False})

    middleware = RequestBodySizeLimitMiddleware(
        echo_app,
        {("POST", "/api/agent/gguf-import"): (10, "GGUF request is too large.")},
    )
    scope = {"type": "http", "method": "POST", "path": path,
             "headers": list(headers)}
    asyncio.run(middleware(scope, receive, send))
    return sent, received



def test_request_body_limit_rejects_headerless_chunked_upload_and_returns_413():
    sent, _received = _run_asgi(
        "/api/agent/gguf-import", [b"12345", b"67890", b"overflow"]
    )
    assert [message.get("status") for message in sent if message["type"] == "http.response.start"] == [413]
    body = b"".join(message.get("body", b"") for message in sent
                    if message["type"] == "http.response.body")
    assert body == b'{"detail":"GGUF request is too large."}'


def test_request_body_limit_allows_exact_limit_and_does_not_affect_other_paths():
    exact, _ = _run_asgi("/api/agent/gguf-import", [b"12345", b"67890"])
    assert next(message["status"] for message in exact if message["type"] == "http.response.start") == 200

    unrelated, _ = _run_asgi("/api/agent/other", [b"12345", b"67890", b"overflow"])
    assert next(message["status"] for message in unrelated if message["type"] == "http.response.start") == 200
