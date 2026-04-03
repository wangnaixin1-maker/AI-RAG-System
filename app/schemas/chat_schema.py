from typing import List
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str


class SearchItem(BaseModel):
    score: float
    file_name: str
    chunk_id: int
    text: str


class SearchResponse(BaseModel):
    question: str
    results: List[SearchItem]


class MessageItem(BaseModel):
    role: str
    content: str


class AskRequest(BaseModel):
    question: str
    history: List[MessageItem] = Field(default_factory=list)