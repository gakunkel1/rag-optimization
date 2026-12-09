import itertools
from typing import Optional
from pydantic import BaseModel, Field, computed_field, field_validator
from typing import Any

from utils.chunking.mapping import locate_in_text

# papers collection
class QasperAnswer(BaseModel):
  unanswerable: bool
  extractive_spans: list[str]
  yes_no: bool | None = None
  free_form_answer: str
  evidence: list[str]
  highlighted_evidence: list[str]

class QasperAnswers(BaseModel):
  answer: list[QasperAnswer]
  annotation_id: list[str]
  worker_id: list[str]

class QasperQas(BaseModel):
  question: list[str]
  question_id: list[str]
  nlp_background: list[str]
  topic_background: list[str]
  paper_read: list[str]
  search_query: list[str]
  question_writer: list[str]
  answers: list[QasperAnswers]

class QasperFiguresAndTables(BaseModel):
  caption: list[str]
  file: list[str]

class QasperFullText(BaseModel):
  section_name: list | None = []
  paragraphs: list[list[str]]
  
class QasperPaper(BaseModel):
  id: str = Field(..., serialization_alias="_id")
  title: str
  abstract: str
  full_text: QasperFullText
  qas: QasperQas
  figures_and_tables: QasperFiguresAndTables
  
  # Reconstruct entire document text using section names and paragraphs
  @computed_field
  def document_text(self) -> Optional[str]:
    section_names = self.full_text.section_name or []
    section_texts = ["\n".join(p_list) for p_list in self.full_text.paragraphs]
    
    lines = []
    for name, body in itertools.zip_longest(
      section_names, section_texts, fillvalue=""
    ):
      if name:
        lines.append(str(name))
      if body:
        lines.append(body)
    
    return "\n".join(lines)
  
  
# questions collection

class QasperUniqueEvidenceParagraph(BaseModel):
  text: str
  text_start_char: int
  text_end_char: int # Exclusive

class QasperQuestion(BaseModel):
  paper_id: str
  question_text: str
  question_id: str = Field(..., serialization_alias="_id")
  nlp_background: str | None = ""
  topic_background: str | None = ""
  paper_read: str | None = ""
  search_query: str | None = ""
  question_writer: str
  answers: QasperAnswers
  document_text: str | None = ""
  
  @field_validator('nlp_background')
  @classmethod
  def validate_nlp_background(cls, v: str) -> str:
    allowed_values = ["zero", "two", "five", "infinity", ""]
    if v not in allowed_values:
      raise ValueError(f"nlp_background must be one of {allowed_values}")
    
  @computed_field
  def unique_evidence_paragraphs(self) -> Optional[list[QasperUniqueEvidenceParagraph]]:
    evidence_paragraphs = set()
    for a in self.answers.answer:
      evidence_paragraphs.update([e for e in a.evidence if not e.startswith('FLOAT SELECTED')])
    
    unique_evidence_paragraphs: list[QasperUniqueEvidenceParagraph] = []
    
    for ep in evidence_paragraphs:
      location = locate_in_text(self.document_text, ep)
      unique_evidence_paragraphs.append(
        QasperUniqueEvidenceParagraph(
          text=ep,
          text_start_char=location['start_char'],
          text_end_char=location['end_char']
        )
      )
      
    return unique_evidence_paragraphs