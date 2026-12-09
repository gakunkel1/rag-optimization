from pydantic import BaseModel, HttpUrl, field_serializer
from datetime import datetime
from typing import Any

class MultihopEvidenceItem(BaseModel):
  author: str | None = None
  category: str
  fact: str
  published_at: datetime
  source: str
  title: str
  url: HttpUrl

  @field_serializer("url", when_used="always")
  def serialize_url(self, url: HttpUrl) -> str:
      return str(url)

class MultihopQuery(BaseModel):
  answer: str
  evidence_list: list[MultihopEvidenceItem]
  query: str
  question_type: str
  
class MultihopDocument(BaseModel):
  author: str | None = None
  body: str
  category: str
  published_at: datetime
  source: str
  title: str
  url: HttpUrl

  @field_serializer("url", when_used="always")
  def serialize_url(self, url: HttpUrl) -> str:
      return str(url)