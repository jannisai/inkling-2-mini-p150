"""Carry Inkling's requested tool mode from rendering into the same ASGI response."""
from contextvars import ContextVar
from dataclasses import dataclass


@dataclass
class ParserRequest:
    allow_tools: bool | None = None


current_request: ContextVar[ParserRequest | None] = ContextVar("inkling_parser_request", default=None)


class InklingParserMiddleware:
    """Parent, rendering and response-stream tasks inherit a reference to one HTTP request."""
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        token = current_request.set(ParserRequest())
        try:
            return await self.app(scope, receive, send)
        finally:
            current_request.reset(token)
