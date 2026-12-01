import re
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

OBJECT_ID_RE = re.compile(r"^[a-fA-F0-9]{24}$")
CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def sanitize_text(value: str, preserve_newlines: bool = False) -> str:
    """Rule #8: Strip null bytes and non-printable control characters."""
    cleaned = CONTROL_CHARS_RE.sub("", value or "")
    if not preserve_newlines:
        cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def validate_object_id(value: str, field_name: str = "id") -> str:
    cleaned = (value or "").strip()
    if not OBJECT_ID_RE.match(cleaned):
        raise ValueError(f"{field_name} must be a valid 24-character hex ObjectId.")
    return cleaned.lower()


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class IngestRequest(StrictModel):
    userId: str
    fileId: str
    fileName: str = Field(..., min_length=1, max_length=255)
    markdown: str = Field(..., min_length=10, max_length=8_000_000)

    @field_validator("userId")
    @classmethod
    def _check_user_id(cls, v: str) -> str:
        return validate_object_id(v, "userId")

    @field_validator("fileId")
    @classmethod
    def _check_file_id(cls, v: str) -> str:
        return validate_object_id(v, "fileId")

    @field_validator("fileName")
    @classmethod
    def _clean_file_name(cls, v: str) -> str:
        return sanitize_text(v.replace("..", "").replace("/", "_").replace("\\", "_"))[:255]

    @field_validator("markdown")
    @classmethod
    def _clean_markdown(cls, v: str) -> str:
        return sanitize_text(v, preserve_newlines=True)


class IngestResponse(BaseModel):
    status: Literal["ok"] = "ok"
    chunksCount: int
    pageCount: int


class AnalyzeRequest(StrictModel):
    userId: str
    fileId: str
    originalName: str = Field(..., min_length=1, max_length=255)
    markdown: Optional[str] = Field(default=None, max_length=8_000_000)

    @field_validator("userId")
    @classmethod
    def _check_user_id(cls, v: str) -> str:
        return validate_object_id(v, "userId")

    @field_validator("fileId")
    @classmethod
    def _check_file_id(cls, v: str) -> str:
        return validate_object_id(v, "fileId")

    @field_validator("originalName")
    @classmethod
    def _clean_original_name(cls, v: str) -> str:
        return sanitize_text(v)[:255]

    @field_validator("markdown")
    @classmethod
    def _clean_optional_md(cls, v: Optional[str]) -> Optional[str]:
        return sanitize_text(v, preserve_newlines=True) if v else None


class TopicItem(BaseModel):
    name: str
    startPage: int = Field(..., ge=1)
    endPage: int = Field(..., ge=1)


class AnalyzeResponse(BaseModel):
    subject: str
    purpose: str
    topics: list[TopicItem]


class CardsRequest(StrictModel):
    userId: str
    fileId: str
    topicName: str = Field(..., min_length=1, max_length=200)
    startPage: int = Field(..., ge=1, le=5000)
    endPage: int = Field(..., ge=1, le=5000)
    markdown: Optional[str] = Field(default=None, max_length=8_000_000)

    @field_validator("userId")
    @classmethod
    def _check_user_id(cls, v: str) -> str:
        return validate_object_id(v, "userId")

    @field_validator("fileId")
    @classmethod
    def _check_file_id(cls, v: str) -> str:
        return validate_object_id(v, "fileId")

    @field_validator("topicName")
    @classmethod
    def _clean_topic(cls, v: str) -> str:
        return sanitize_text(v)[:200]

    @model_validator(mode="after")
    def _validate_page_range(self):
        if self.endPage < self.startPage:
            self.endPage = self.startPage
        return self


class StudyCardItem(BaseModel):
    question: str
    answer: str
    keyPoints: list[str]
    sourcePage: int = Field(..., ge=1)


class CardsResponse(BaseModel):
    cards: list[StudyCardItem]


class QuizRequest(StrictModel):
    userId: str
    fileId: str
    topicName: str = Field(..., min_length=1, max_length=200)
    startPage: int = Field(default=1, ge=1, le=5000)
    endPage: int = Field(default=5000, ge=1, le=5000)
    count: int = Field(default=5, ge=1, le=10)

    @field_validator("userId")
    @classmethod
    def _check_user_id(cls, v: str) -> str:
        return validate_object_id(v, "userId")

    @field_validator("fileId")
    @classmethod
    def _check_file_id(cls, v: str) -> str:
        return validate_object_id(v, "fileId")

    @field_validator("topicName")
    @classmethod
    def _clean_topic(cls, v: str) -> str:
        return sanitize_text(v)[:200]

    @model_validator(mode="after")
    def _validate_page_range(self):
        if self.endPage < self.startPage:
            self.endPage = self.startPage
        return self


class QuizQuestionItem(BaseModel):
    question: str
    options: list[str]
    correctIndex: int = Field(..., ge=0, le=3)
    explanation: str
    difficulty: Literal["easy", "medium", "hard"]
    sourcePage: int = Field(..., ge=1)


class QuizResponse(BaseModel):
    questions: list[QuizQuestionItem]


class SummaryRequest(StrictModel):
    userId: str
    fileId: str
    topicName: Optional[str] = Field(default=None, max_length=200)
    startPage: Optional[int] = Field(default=None, ge=1, le=5000)
    endPage: Optional[int] = Field(default=None, ge=1, le=5000)

    @field_validator("userId")
    @classmethod
    def _check_user_id(cls, v: str) -> str:
        return validate_object_id(v, "userId")

    @field_validator("fileId")
    @classmethod
    def _check_file_id(cls, v: str) -> str:
        return validate_object_id(v, "fileId")

    @field_validator("topicName")
    @classmethod
    def _clean_topic(cls, v: Optional[str]) -> Optional[str]:
        return sanitize_text(v)[:200] if v else None


class TakeawayItem(BaseModel):
    point: str
    page: int


class GlossaryItem(BaseModel):
    term: str
    definition: str
    sourcePage: int


class SummaryResponse(BaseModel):
    title: str
    summary: str
    keyTakeaways: list[TakeawayItem]
    glossary: list[GlossaryItem]
    studyStats: dict[str, Any]


class HistoryTurn(StrictModel):
    role: Literal["user", "assistant"]
    text: str = Field(..., min_length=1, max_length=4000)

    @field_validator("text")
    @classmethod
    def _clean_turn(cls, v: str) -> str:
        return sanitize_text(v, preserve_newlines=True)[:4000]


class AskRequest(StrictModel):
    userId: str
    fileId: str
    fileName: str = Field(default="Uploaded Material", min_length=1, max_length=255)
    question: str = Field(..., min_length=1, max_length=1000)
    history: list[HistoryTurn] = Field(default_factory=list, max_length=12)

    @field_validator("userId")
    @classmethod
    def _check_user_id(cls, v: str) -> str:
        return validate_object_id(v, "userId")

    @field_validator("fileId")
    @classmethod
    def _check_file_id(cls, v: str) -> str:
        return validate_object_id(v, "fileId")

    @field_validator("fileName")
    @classmethod
    def _clean_file_name(cls, v: str) -> str:
        return sanitize_text(v)[:255]

    @field_validator("question")
    @classmethod
    def _clean_question(cls, v: str) -> str:
        cleaned = sanitize_text(v)
        if not cleaned:
            raise ValueError("question cannot be empty.")
        return cleaned


class CitationItem(BaseModel):
    fileId: Optional[str] = None
    fileName: str
    page: int
    quote: str
    score: float


class AskResponse(BaseModel):
    status: Literal["ok", "no_match"]
    answer: str
    citations: list[CitationItem]


class MultiAskRequest(StrictModel):
    userId: str
    fileIds: list[str] = Field(..., min_length=1, max_length=12)
    question: str = Field(..., min_length=1, max_length=1000)
    history: list[HistoryTurn] = Field(default_factory=list, max_length=12)

    @field_validator("userId")
    @classmethod
    def _check_user_id(cls, v: str) -> str:
        return validate_object_id(v, "userId")

    @field_validator("fileIds")
    @classmethod
    def _check_file_ids(cls, v: list[str]) -> list[str]:
        return [validate_object_id(fid, "fileIds[]") for fid in v]

    @field_validator("question")
    @classmethod
    def _clean_question(cls, v: str) -> str:
        cleaned = sanitize_text(v)
        if not cleaned:
            raise ValueError("question cannot be empty.")
        return cleaned


class QuestionBankRequest(StrictModel):
    userId: str
    questionFileId: str
    supportFileIds: list[str] = Field(default_factory=list, max_length=10)
    markdown: Optional[str] = Field(default=None, max_length=8_000_000)
    maxQuestions: int = Field(default=10, ge=1, le=20)

    @field_validator("userId")
    @classmethod
    def _check_user_id(cls, v: str) -> str:
        return validate_object_id(v, "userId")

    @field_validator("questionFileId")
    @classmethod
    def _check_q_file_id(cls, v: str) -> str:
        return validate_object_id(v, "questionFileId")

    @field_validator("supportFileIds")
    @classmethod
    def _check_support_ids(cls, v: list[str]) -> list[str]:
        return [validate_object_id(fid, "supportFileIds[]") for fid in v]


class QuestionBankItem(BaseModel):
    question: str
    questionPage: int
    status: Literal["answered", "unanswered_in_material"]
    answer: str
    citations: list[CitationItem]


class QuestionBankResponse(BaseModel):
    totalExtracted: int
    answeredCount: int
    unansweredCount: int
    items: list[QuestionBankItem]


class EvalCaseItem(StrictModel):
    question: str = Field(..., min_length=2, max_length=500)
    expectedPage: Optional[int] = Field(default=None, ge=1, le=5000)
    shouldMatch: bool = True

    @field_validator("question")
    @classmethod
    def _clean_q(cls, v: str) -> str:
        return sanitize_text(v)


class EvaluateRequest(StrictModel):
    userId: str
    fileId: str
    fileName: str = Field(default="Evaluated Material", min_length=1, max_length=255)
    cases: list[EvalCaseItem] = Field(..., min_length=1, max_length=30)

    @field_validator("userId")
    @classmethod
    def _check_user_id(cls, v: str) -> str:
        return validate_object_id(v, "userId")

    @field_validator("fileId")
    @classmethod
    def _check_file_id(cls, v: str) -> str:
        return validate_object_id(v, "fileId")


class EvaluateResponse(BaseModel):
    fileId: str
    fileName: str
    metrics: dict[str, float]
    cases: list[dict[str, Any]]


class FeedbackRequest(StrictModel):
    userId: str
    fileId: str
    helpful: bool

    @field_validator("userId")
    @classmethod
    def _check_user_id(cls, v: str) -> str:
        return validate_object_id(v, "userId")

    @field_validator("fileId")
    @classmethod
    def _check_file_id(cls, v: str) -> str:
        return validate_object_id(v, "fileId")


class DeleteVectorsResponse(BaseModel):
    status: Literal["deleted"] = "deleted"
    fileId: str
    deletedCount: int


class TranscribeResponse(BaseModel):
    text: str
    provider: str = "openai"
