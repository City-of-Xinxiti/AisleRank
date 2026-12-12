"""Request tracing and error responses for the service shell."""

import logging
import time
from uuid import uuid4

from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from aislerank.schemas.common import ErrorDetail, ErrorResponse, ValidationIssue


def configure_logging(level: str) -> logging.Logger:
    logger = logging.getLogger("aislerank")
    logger.setLevel(level)
    logger.propagate = False
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
        logger.addHandler(handler)
    return logger


def install_http_handlers(app: FastAPI, logger: logging.Logger) -> None:
    def error_response(request: Request, status: int, detail: ErrorDetail, headers=None):
        payload = ErrorResponse(error=detail, request_id=request.state.request_id)
        return JSONResponse(
            status_code=status, content=payload.model_dump(mode="json"), headers=headers
        )

    @app.middleware("http")
    async def trace_request(request: Request, call_next) -> Response:
        request.state.request_id = uuid4().hex
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception as exc:
            # Do not expose exception messages, which may contain future provider credentials.
            logger.error(
                "request_id=%s exception_type=%s", request.state.request_id, type(exc).__name__
            )
            response = error_response(
                request,
                500,
                ErrorDetail(
                    code="internal_error",
                    message="Internal server error",
                ),
            )
        response.headers["X-Request-ID"] = request.state.request_id
        # Deliberately omit query strings, request bodies, settings, and credentials.
        logger.info(
            "request_id=%s method=%s path=%s status=%s duration_ms=%.2f",
            request.state.request_id,
            request.method,
            request.url.path,
            response.status_code,
            (time.perf_counter() - started) * 1000,
        )
        return response

    @app.exception_handler(NotImplementedError)
    async def unfinished(request: Request, exc: NotImplementedError) -> JSONResponse:
        return error_response(request, 501, ErrorDetail(code="not_implemented", message=str(exc)))

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError) -> JSONResponse:
        issues = [
            ValidationIssue(loc=list(item["loc"]), msg=item["msg"], type=item["type"])
            for item in exc.errors()
        ]
        return error_response(
            request,
            422,
            ErrorDetail(
                code="validation_error",
                message="Request does not match the API contract",
                issues=issues,
            ),
        )

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException) -> JSONResponse:
        return error_response(
            request,
            exc.status_code,
            ErrorDetail(code="http_error", message=str(exc.detail)),
            exc.headers,
        )
