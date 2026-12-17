import hashlib
import uuid
from dataclasses import dataclass, field

from langchain_text_splitters import RecursiveCharacterTextSplitter

POINT_NAMESPACE = uuid.UUID('5d3c1f0e-6a0b-4c58-9b7e-2f1a4e8d9c11')


@dataclass
class Chunk:
    doc_id: str
    chunk_index: int
    text: str
    title: str = ''
    source: str = 'squad'
    owner: str = ''
    metadata: dict = field(default_factory=dict)

    @property
    def point_id(self):
        # Deterministic ids make re-ingestion an idempotent upsert.
        return str(uuid.uuid5(POINT_NAMESPACE, f'{self.source}:{self.doc_id}:{self.chunk_index}'))

    @property
    def content_hash(self):
        return hashlib.sha256(self.text.encode('utf-8')).hexdigest()

    def embedding_text(self):
        # A short contextual header (document title) makes otherwise ambiguous
        # chunks ("He was born in 1879...") retrievable.
        return f'{self.title}\n\n{self.text}' if self.title else self.text

    def payload(self):
        return {
            'doc_id': self.doc_id, 'chunk_index': self.chunk_index, 'text': self.text,
            'title': self.title, 'source': self.source, 'owner': self.owner,
            'content_hash': self.content_hash, **self.metadata,
        }


def make_splitter(chunk_size, chunk_overlap):
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap, add_start_index=True,
        separators=['\n\n', '\n', '. ', ' ', ''],
    )


def chunk_document(doc_id, text, *, title='', source='squad', owner='', splitter, metadata=None,
                   start_index=0):
    """Split one text into Chunks. ``start_index`` continues numbering across
    pages of the same document."""
    chunks = []
    for offset, piece in enumerate(splitter.create_documents([text])):
        content = piece.page_content.strip()
        if not content:
            continue
        chunks.append(Chunk(
            doc_id=doc_id, chunk_index=start_index + offset, text=content, title=title,
            source=source, owner=owner,
            metadata={**(metadata or {}), 'char_start': piece.metadata.get('start_index')},
        ))
    return chunks
