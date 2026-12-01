import asyncio
import io
import logging
import os
from typing import Optional

from fastapi import Depends, FastAPI, File, Form, HTTPException, Path, Query, Request, UploadFile
from openai import OpenAI
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from app.cache import SlidingWindowRateLimiter
from app.config import Settings, load_settings
from app.features import (
    answer_multi_file,
    evaluate_rag,
    generate_quiz,
    solve_question_bank,
    stream_answer_events,
    summarize_material,
)
from app.markdown_converter import convert_bytes_to_markdown
from app.rag import VerityRAGEngine
from app.schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    AskRequest,
    AskResponse,
    CardsRequest,
    CardsResponse,
    DeleteVectorsResponse,
    EvaluateRequest,
    EvaluateResponse,
    FeedbackRequest,
    IngestRequest,
    IngestResponse,
    MultiAskRequest,
    QuestionBankRequest,
    QuestionBankResponse,
    QuizRequest,
    QuizResponse,
    SummaryRequest,
    SummaryResponse,
    TranscribeResponse,
    sanitize_text,
    validate_object_id,
)
from app.security import SecurityGuardMiddleware, make_internal_auth_dependency

logger = logging.getLogger("verity.ml")


def create_app(custom_settings: Optional[Settings] = None) -> FastAPI:
    cfg = custom_settings or load_settings()

    # Rule #19: Disable /docs, /redoc, and /openapi.json in production
    application = FastAPI(
        title="Verity ML Service",
        version="2.0.0",
        docs_url=None if cfg.is_prod else "/docs",
        redoc_url=None if cfg.is_prod else "/redoc",
        openapi_url=None if cfg.is_prod else "/openapi.json",
    )

    # Rule #15: Restrict CORS solely to trusted BACKEND_URL origins (never '*' or frontend)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.backend_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type", "X-Internal-API-Key"],
    )
    application.add_middleware(SecurityGuardMiddleware, settings=cfg)

    rag_engine = VerityRAGEngine(cfg)
    user_limiter = SlidingWindowRateLimiter(max_requests=60, window_seconds=60.0)
    require_internal_key = make_internal_auth_dependency(cfg)

    application.state.settings = cfg
    application.state.rag = rag_engine
    application.state.user_limiter = user_limiter

    def _enforce_user_rate(user_id: str) -> None:
        if not user_limiter.allow(user_id):
            raise HTTPException(status_code=429, detail="Per-user ML request rate limit exceeded. Please wait a moment.")

    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(_request: Request, exc: RequestValidationError):
        details = [
            f"{'.'.join(str(p) for p in err.get('loc', []) if p != 'body')}: {err.get('msg', 'invalid value')}"
            for err in exc.errors()
        ]
        return JSONResponse(status_code=400, content={"error": "Validation failed", "details": details})

    @application.exception_handler(HTTPException)
    async def http_exception_handler(_request: Request, exc: HTTPException):
        return JSONResponse(status_code=exc.status_code, content={"error": str(exc.detail)})

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(_request: Request, exc: Exception):
        logger.error("Unhandled ML Service error: %s", type(exc).__name__)
        msg = "Internal ML service error" if cfg.is_prod else f"ML processing error: {type(exc).__name__}"
        return JSONResponse(status_code=500, content={"error": msg})

    @application.get("/health")
    async def health():
        return {
            "status": "ok",
            "service": "verity-ml-services",
            "version": "2.0.0",
            "embeddingProvider": cfg.embedding_provider,
            "llmActive": bool(rag_engine.llm_client),
        }

    @application.get("/metrics", dependencies=[Depends(require_internal_key)])
    async def metrics():
        return await asyncio.to_thread(rag_engine.get_metrics_snapshot)

    @application.post("/convert", dependencies=[Depends(require_internal_key)])
    async def convert_document(file: UploadFile = File(...)):
        data = await file.read()
        try:
            return await asyncio.to_thread(convert_bytes_to_markdown, data, file.filename or "document.txt")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    ALLOWED_AUDIO_EXTS = {".webm", ".wav", ".mp3", ".m4a", ".mp4", ".ogg", ".oga", ".flac"}
    MAX_AUDIO_BYTES = 20 * 1024 * 1024

    def _transcribe_audio_bytes(data: bytes, filename: str, language: Optional[str]) -> tuple[str, str]:
        if not data:
            raise ValueError("Audio file is empty.")
        if len(data) > MAX_AUDIO_BYTES:
            raise ValueError("Audio file exceeds 20 MB limit.")

        safe_name = os.path.basename(filename or "recording.webm")
        _, ext = os.path.splitext(safe_name.lower())
        if ext not in ALLOWED_AUDIO_EXTS:
            safe_name = "recording.webm"

        if cfg.has_valid_openai_key:
            stt_client = OpenAI(
                api_key=cfg.openai_api_key,
                base_url=cfg.openai_base_url,
                timeout=35.0,
            )
            audio_buf = io.BytesIO(data)
            audio_buf.name = safe_name
            kwargs = {"model": cfg.openai_stt_model, "file": audio_buf}
            if language:
                kwargs["language"] = language[:12]
            resp = stt_client.audio.transcriptions.create(**kwargs)
            return sanitize_text(getattr(resp, "text", "") or ""), f"openai:{cfg.openai_stt_model}"

        raise RuntimeError(
            "Speech-to-text requires OPENAI_API_KEY (or a Whisper-compatible endpoint) configured in ml-service."
        )

    @application.post("/transcribe", response_model=TranscribeResponse, dependencies=[Depends(require_internal_key)])
    async def transcribe_audio(
        file: UploadFile = File(...),
        userId: Optional[str] = Form(default=None),
        language: Optional[str] = Form(default=None),
    ):
        if userId:
            try:
                clean_uid = validate_object_id(userId, "userId")
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            _enforce_user_rate(clean_uid)

        data = await file.read()
        try:
            text, provider = await asyncio.to_thread(
                _transcribe_audio_bytes,
                data,
                file.filename or "recording.webm",
                language,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        return TranscribeResponse(text=text, provider=provider)

    @application.post("/ingest", response_model=IngestResponse, dependencies=[Depends(require_internal_key)])
    async def ingest(payload: IngestRequest):
        _enforce_user_rate(payload.userId)
        return await asyncio.to_thread(
            rag_engine.ingest_document,
            payload.userId,
            payload.fileId,
            payload.fileName,
            payload.markdown,
        )

    @application.post("/analyze", response_model=AnalyzeResponse, dependencies=[Depends(require_internal_key)])
    async def analyze(payload: AnalyzeRequest):
        _enforce_user_rate(payload.userId)
        return await asyncio.to_thread(
            rag_engine.analyze_document,
            payload.userId,
            payload.fileId,
            payload.originalName,
            payload.markdown,
        )

    @application.post("/cards", response_model=CardsResponse, dependencies=[Depends(require_internal_key)])
    async def generate_cards(payload: CardsRequest):
        _enforce_user_rate(payload.userId)
        return await asyncio.to_thread(
            rag_engine.generate_study_cards,
            payload.userId,
            payload.fileId,
            payload.topicName,
            payload.startPage,
            payload.endPage,
        )

    @application.post("/quiz", response_model=QuizResponse, dependencies=[Depends(require_internal_key)])
    async def quiz(payload: QuizRequest):
        _enforce_user_rate(payload.userId)
        return await asyncio.to_thread(
            generate_quiz,
            rag_engine,
            payload.userId,
            payload.fileId,
            payload.topicName,
            payload.startPage,
            payload.endPage,
            payload.count,
        )

    @application.post("/summarize", response_model=SummaryResponse, dependencies=[Depends(require_internal_key)])
    async def summarize(payload: SummaryRequest):
        _enforce_user_rate(payload.userId)
        return await asyncio.to_thread(
            summarize_material,
            rag_engine,
            payload.userId,
            payload.fileId,
            payload.topicName,
            payload.startPage,
            payload.endPage,
        )

    @application.post("/ask", response_model=AskResponse, dependencies=[Depends(require_internal_key)])
    async def ask(payload: AskRequest):
        _enforce_user_rate(payload.userId)
        history_dicts = [{"role": h.role, "text": h.text} for h in payload.history]
        return await asyncio.to_thread(
            rag_engine.answer_question,
            payload.userId,
            payload.fileId,
            payload.fileName,
            payload.question,
            history_dicts,
        )

    @application.post("/ask/multi", response_model=AskResponse, dependencies=[Depends(require_internal_key)])
    async def ask_multi(payload: MultiAskRequest):
        _enforce_user_rate(payload.userId)
        history_dicts = [{"role": h.role, "text": h.text} for h in payload.history]
        return await asyncio.to_thread(
            answer_multi_file,
            rag_engine,
            payload.userId,
            payload.fileIds,
            payload.question,
            history_dicts,
        )

    @application.post("/ask/stream", dependencies=[Depends(require_internal_key)])
    async def ask_stream(payload: AskRequest):
        _enforce_user_rate(payload.userId)
        history_dicts = [{"role": h.role, "text": h.text} for h in payload.history]
        events = await asyncio.to_thread(
            lambda: list(
                stream_answer_events(
                    rag_engine,
                    payload.userId,
                    payload.fileId,
                    payload.fileName,
                    payload.question,
                    history_dicts,
                )
            )
        )

        async def _event_gen():
            for frame in events:
                yield frame

        return StreamingResponse(_event_gen(), media_type="text/event-stream")

    @application.post(
        "/question-bank",
        response_model=QuestionBankResponse,
        dependencies=[Depends(require_internal_key)],
    )
    async def question_bank(payload: QuestionBankRequest):
        _enforce_user_rate(payload.userId)
        return await asyncio.to_thread(
            solve_question_bank,
            rag_engine,
            payload.userId,
            payload.questionFileId,
            payload.supportFileIds,
            payload.markdown,
            payload.maxQuestions,
        )

    @application.post("/evaluate", response_model=EvaluateResponse, dependencies=[Depends(require_internal_key)])
    async def evaluate(payload: EvaluateRequest):
        _enforce_user_rate(payload.userId)
        cases_dicts = [c.model_dump() for c in payload.cases]
        return await asyncio.to_thread(
            evaluate_rag,
            rag_engine,
            payload.userId,
            payload.fileId,
            payload.fileName,
            cases_dicts,
        )

    @application.post("/feedback", dependencies=[Depends(require_internal_key)])
    async def feedback(payload: FeedbackRequest):
        rag_engine.telemetry.record_feedback(payload.helpful)
        return {"status": "recorded", "helpful": payload.helpful}

    @application.delete(
        "/files/{file_id}",
        response_model=DeleteVectorsResponse,
        dependencies=[Depends(require_internal_key)],
    )
    async def delete_file(
        file_id: str = Path(...),
        user_id: str = Query(..., alias="userId"),
    ):
        try:
            clean_file_id = validate_object_id(file_id, "fileId")
            clean_user_id = validate_object_id(user_id, "userId")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return await asyncio.to_thread(rag_engine.delete_file_vectors, clean_user_id, clean_file_id)

    return application


app = create_app()
