import json
import time
import types
from functools import lru_cache

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.security import HTTPBearer
from starlette.responses import JSONResponse

security = HTTPBearer()
import asyncio
import logging
import sys
import uuid
from typing import List, Optional

sys.path.append("src/deployment")
from pathlib import Path
from pydantic import BaseModel
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from Maschinenbot import (
    Pipeline,  # <------- set this if ready for deployment image building
)

from services.pipeline_service import (
    PipelineService,  # <-------- set this if ready for deployment image building
    pipeline_service,
)

# from src.deployment.Maschinenbot import Pipeline  # <------- set this for local testing
# from src.deployment.services.pipeline_service import (
#     PipelineService,  # <-------- set this for local testing
#     pipeline_service,
# )
from starlette.middleware.base import BaseHTTPMiddleware

log_path = Path("logs") / "maschinenbot_api.log"
log_path.parent.mkdir(parents=True, exist_ok=True)
logger = logging.getLogger("maschinenbot_api")
logger.setLevel(logging.INFO)
fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
file_handler = logging.FileHandler(log_path, encoding="utf-8")
file_handler.setFormatter(fmt)

console_handler = logging.StreamHandler()
console_handler.setFormatter(fmt)
if not logger.handlers:
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)


class LoggingMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        request_id = str(uuid.uuid4())[:8]
        start_time = time.time()

        logger.info(f"[{request_id}] {request.method} {request.url.path}")

        try:
            response = await call_next(request)
            duration = (time.time() - start_time) * 1000
            logger.info(
                f"[{request_id}] {request.method} {request.url.path} "
                f"- {response.status_code} ({duration:.0f}ms)"
            )
            return response
        except Exception as e:
            duration = (time.time() - start_time) * 1000
            logger.error(
                f"[{request_id}] {request.method} {request.url.path} "
                f"FAILED ({duration:.0f}ms): {str(e)}"
            )
            raise


class Message(BaseModel):
    role: str
    content: str


class ChatCompletionForm(BaseModel):
    model: str
    messages: List[Message]
    stream: Optional[bool] = False


app = FastAPI()
app.add_middleware(LoggingMiddleware)


@app.on_event("startup")
async def startup_event():
    logger.info("Starting up api...")

    await pipeline_service.initialize()
    logger.info("Start up finished successfully")


@app.get("/v1/models")
async def get_models():
    return {
        "object": "list",
        "data": [
            {
                "id": "Salvagnini S4/P4 Bot",
                "object": "model",
                "created": int(time.time()),
                "owned_by": "Team Data Science",
            }
        ],
    }


@lru_cache(maxsize=1)
def get_pipeline():
    return pipeline_service.get_pipeline()


@app.get("/health")
async def health_check():
    "Endpoint for health check"
    try:
        pipeline = pipeline_service.get_pipeline()
        return {"status": "healthy", "pipeline": "initialized"}
    except RuntimeError as e:
        return JSONResponse(
            status_code=503, content={"status": "unhealthy", "error": str(e)}
        )


def is_streamable(obj):
    return isinstance(obj, (types.GeneratorType, types.AsyncGeneratorType)) or (
        hasattr(obj, "__iter__") and not isinstance(obj, (str, dict, list))
    )


@app.post("/v1/chat/completions")
@app.post("/chat/completions")
async def chat(
    form_data: ChatCompletionForm,
    raw: Request,
    pipeline_instance: Pipeline = Depends(get_pipeline),
):
    try:
        # track user information
        user_id = raw.headers.get("X-OpenWebUI-User-Id")
        user_name = raw.headers.get("X-OpenWebUI-User-Name")
        user_email = raw.headers.get("X-OpenWebUI-User-Email")
        user_role = raw.headers.get("X-OpenWebUI-User-Role")

        username = user_name or user_id or "anonymous"

        trace_metadata = {
            "user_name": user_name,
            "user_email": user_email,
            "user_id": user_id,
            "user_role": user_role,
        }

        has_openwebui_headers = any([user_id, user_name, user_email, user_role])

        user_agent = raw.headers.get("user-agent", "")
        is_aiohttp_client = "aiohttp" in user_agent.lower()

        is_from_openwebui = has_openwebui_headers or is_aiohttp_client

        logger.info(
            f"Request from OpenWebUI: {is_from_openwebui} (headers={has_openwebui_headers}, aiohttp={is_aiohttp_client})"
        )
        logger.info(f"User-Agent: {user_agent}")
        logger.info(
            f"OpenWebUI user: id={user_id}, name={user_name}, email={user_email}, role={user_role}"
        )

        user_message = None
        for m in reversed(form_data.messages):
            if m.role == "user":
                user_message = m.content
                break

        if not user_message:
            raise HTTPException(status_code=400, detail="No user message found")

        res = pipeline_instance.pipe(
            user_message,
            form_data.model,
            [],
            {},
            user_data_for_langfuse=trace_metadata,
            username=username,
        )

        def safe_next(iterator):
            """Calls next(iterator) and handles StopIteration by returning None."""
            try:
                return next(iterator)
            except StopIteration:
                return None

        async def stream_content():
            def create_chunk(content):
                return {
                    "id": f"{form_data.model}-{str(uuid.uuid4())}",
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": form_data.model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": content},
                            "finish_reason": None,
                        }
                    ],
                }

            loop = asyncio.get_event_loop()

            if is_streamable(res):
                iterator = iter(res)
            elif isinstance(res, list):
                iterator = iter(res)
            else:
                iterator = iter([res])

            while True:
                token = await loop.run_in_executor(None, lambda: safe_next(iterator))
                if token is None:
                    break
                yield f"data: {json.dumps(create_chunk(str(token)), ensure_ascii=False)}\n\n"
                await asyncio.sleep(0.05)

            finish_message = {
                "id": f"{form_data.model}-{uuid.uuid4()}",
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": form_data.model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
            yield f"data: {json.dumps(finish_message)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(stream_content(), media_type="text/event-stream")

    except Exception as e:
        logging.exception("Chat completion failed")
        logger.error(f"chat completion failed: {e}")
        raise HTTPException(status_code=500, detail="Internal Server Error")
