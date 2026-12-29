"""Reciprocal Rank Fusion (RRF) engine for combining vector and graph retrieval.

Deduplicates vector chunks and graph triples, scores items by rank, boosts
chunks corroborated by graph evidence, collects source documents, and builds a
character-budgeted prompt context. Exists to unify both retrieval signals cleanly.
"""

import re
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.schemas.chat import GraphFact, SourceCitation


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


class MergedEvidenceItem(BaseModel):
    source_type: Literal["vector", "graph", "both"]
    rrf_score: float
    text: str
    document_id: str = ""
    filename: str = ""
    page_number: int | None = None
    chunk_index: int | None = None


class HybridFusionResult(BaseModel):
    vector_results: list[SourceCitation] = Field(default_factory=list)
    graph_results: list[GraphFact] = Field(default_factory=list)
    source_documents: list[str] = Field(default_factory=list)
    merged_context: list[MergedEvidenceItem] = Field(default_factory=list)
    retrieval_metadata: dict[str, Any] = Field(default_factory=dict)
    formatted_context: str = ""


class HybridContextFusionEngine:
    """Combines vector and graph retrieval outputs using Reciprocal Rank Fusion (RRF)."""

    def __init__(self, rrf_k: int = 60, max_context_chars: int = 12000) -> None:
        self._rrf_k = rrf_k
        self._max_context_chars = max_context_chars

    def fuse(
        self,
        *,
        question: str,
        vector_results: list[SourceCitation],
        graph_results: list[GraphFact],
    ) -> HybridFusionResult:
        dedup_vectors = self._deduplicate_vectors(vector_results)
        dedup_graphs = self._deduplicate_graphs(graph_results)

        merged_by_key: dict[str, MergedEvidenceItem] = {}

        # 1. Score vector chunks by rank: 1 / (k + rank)
        for rank, cit in enumerate(dedup_vectors, start=1):
            rrf = 1.0 / (self._rrf_k + rank)
            key = f"chunk:{cit.chunk_id}"
            loc = f"page {cit.page_number}, " if cit.page_number is not None else ""
            merged_by_key[key] = MergedEvidenceItem(
                source_type="vector",
                rrf_score=rrf,
                text=f"[{cit.filename}, {loc}chunk {cit.chunk_index}]: {cit.excerpt}",
                document_id=cit.document_id,
                filename=cit.filename,
                page_number=cit.page_number,
                chunk_index=cit.chunk_index,
            )

        # 2. Score graph facts by rank & boost overlapping vector chunks
        for rank, fact in enumerate(dedup_graphs, start=1):
            rrf = 1.0 / (self._rrf_k + rank)
            norm_evidence = _normalize_text(fact.evidence)

            matched_chunk_key: str | None = None
            if norm_evidence and len(norm_evidence) >= 12:
                for cit in dedup_vectors:
                    same_doc = not fact.document_id or fact.document_id == cit.document_id
                    if same_doc and norm_evidence in _normalize_text(cit.excerpt):
                        matched_chunk_key = f"chunk:{cit.chunk_id}"
                        break

            if matched_chunk_key and matched_chunk_key in merged_by_key:
                existing = merged_by_key[matched_chunk_key]
                existing.rrf_score += rrf
                existing.source_type = "both"

            fact_key = (
                f"graph:{fact.source.lower()}|{fact.relationship.upper()}|{fact.target.lower()}"
            )
            src_label = f" | source: {fact.filename}" if fact.filename else ""
            ev_label = f" | evidence: {fact.evidence}" if fact.evidence else ""
            merged_by_key[fact_key] = MergedEvidenceItem(
                source_type="graph",
                rrf_score=rrf,
                text=(
                    f"({fact.source}) -[{fact.relationship}]-> ({fact.target}) "
                    f"[hop {fact.hop_distance}{src_label}{ev_label}]"
                ),
                document_id=fact.document_id,
                filename=fact.filename,
            )

        ranked_items = sorted(
            merged_by_key.values(), key=lambda item: item.rrf_score, reverse=True
        )

        # 3. Collect unique source documents
        source_docs: list[str] = []
        seen_docs: set[str] = set()
        for item in ranked_items:
            if item.filename and item.filename not in seen_docs:
                seen_docs.add(item.filename)
                source_docs.append(item.filename)

        # 4. Build budget-bounded prompt context
        formatted_context = self._build_formatted_context(
            question=question,
            dedup_vectors=dedup_vectors,
            dedup_graphs=dedup_graphs,
            source_docs=source_docs,
        )

        entities_seen: set[str] = set()
        for f in dedup_graphs:
            entities_seen.add(f.source.lower())
            entities_seen.add(f.target.lower())

        return HybridFusionResult(
            vector_results=dedup_vectors,
            graph_results=dedup_graphs,
            source_documents=source_docs,
            merged_context=ranked_items,
            retrieval_metadata={
                "vector_chunks": len(dedup_vectors),
                "graph_entities": len(entities_seen),
                "graph_relationships": len(dedup_graphs),
                "source_documents": source_docs,
                "rrf_k": self._rrf_k,
            },
            formatted_context=formatted_context,
        )

    def _deduplicate_vectors(
        self, items: list[SourceCitation]
    ) -> list[SourceCitation]:
        seen: set[str] = set()
        unique: list[SourceCitation] = []
        for item in items:
            if item.chunk_id not in seen:
                seen.add(item.chunk_id)
                unique.append(item)
        return unique

    def _deduplicate_graphs(self, items: list[GraphFact]) -> list[GraphFact]:
        best_by_triple: dict[tuple[str, str, str], GraphFact] = {}
        for item in items:
            key = (
                item.source.strip().lower(),
                item.relationship.strip().upper(),
                item.target.strip().lower(),
            )
            existing = best_by_triple.get(key)
            if existing is None or item.hop_distance < existing.hop_distance:
                best_by_triple[key] = item
        return sorted(best_by_triple.values(), key=lambda f: f.hop_distance)

    def _build_formatted_context(
        self,
        *,
        question: str,
        dedup_vectors: list[SourceCitation],
        dedup_graphs: list[GraphFact],
        source_docs: list[str],
    ) -> str:
        sections: list[str] = [f"USER QUESTION:\n{question}"]
        remaining = max(0, self._max_context_chars - len(sections[0]))

        if dedup_vectors and remaining > 100:
            vec_lines: list[str] = []
            for cit in dedup_vectors:
                loc = f"page {cit.page_number}, " if cit.page_number is not None else ""
                line = f"- [{cit.filename}, {loc}chunk {cit.chunk_index}]: {cit.excerpt}"
                if len(line) + 2 > remaining:
                    break
                vec_lines.append(line)
                remaining -= len(line) + 1
            if vec_lines:
                sections.append("VECTOR RETRIEVAL:\n" + "\n".join(vec_lines))

        if dedup_graphs and remaining > 100:
            graph_lines: list[str] = []
            for f in dedup_graphs:
                src = f" (source: {f.filename})" if f.filename else ""
                ev = f" | Evidence: {f.evidence}" if f.evidence else ""
                line = f"- ({f.source}) -[{f.relationship}]-> ({f.target}) [hop {f.hop_distance}]{src}{ev}"
                if len(line) + 2 > remaining:
                    break
                graph_lines.append(line)
                remaining -= len(line) + 1
            if graph_lines:
                sections.append("GRAPH RETRIEVAL:\n" + "\n".join(graph_lines))

        if source_docs:
            sections.append(
                "SOURCE EVIDENCE:\n" + "\n".join(f"- {doc}" for doc in source_docs)
            )

        return "\n\n".join(sections)
