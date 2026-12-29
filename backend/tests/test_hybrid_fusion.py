"""Unit tests for `HybridContextFusionEngine` RRF merging and budgeting.

Verifies deduplication, boosting of vector chunks corroborated by graph facts,
source document tracking, and context character limits. Exists to guarantee
consistent prompt context assembly.
"""

from app.schemas.chat import GraphFact, SourceCitation
from app.services.hybrid_fusion import HybridContextFusionEngine


def test_hybrid_fusion_deduplicates_and_boosts_overlapping_evidence() -> None:
    engine = HybridContextFusionEngine(rrf_k=60, max_context_chars=5000)

    vectors = [
        SourceCitation(
            document_id="doc-1",
            filename="atlas.pdf",
            chunk_id="doc-1_chunk_0",
            chunk_index=0,
            page_number=2,
            excerpt="Maya Chen leads Enterprise Platforms at Northstar.",
            score=0.91,
        ),
        SourceCitation(
            document_id="doc-1",
            filename="atlas.pdf",
            chunk_id="doc-1_chunk_0",  # duplicate chunk
            chunk_index=0,
            page_number=2,
            excerpt="Maya Chen leads Enterprise Platforms at Northstar.",
            score=0.91,
        ),
    ]
    graphs = [
        GraphFact(
            source="Maya Chen",
            relationship="LEADS",
            target="Enterprise Platforms",
            evidence="Maya Chen leads Enterprise Platforms",
            document_id="doc-1",
            filename="atlas.pdf",
            hop_distance=1,
        ),
        GraphFact(
            source="Maya Chen",
            relationship="LEADS",
            target="Enterprise Platforms",
            evidence="Duplicate hop-2 triple",
            document_id="doc-1",
            filename="atlas.pdf",
            hop_distance=2,
        ),
    ]

    result = engine.fuse(
        question="Who leads Enterprise Platforms?",
        vector_results=vectors,
        graph_results=graphs,
    )

    assert len(result.vector_results) == 1
    assert len(result.graph_results) == 1
    assert result.graph_results[0].hop_distance == 1
    assert result.source_documents == ["atlas.pdf"]

    # Overlapping chunk should be promoted to source_type="both" with combined RRF
    chunk_items = [m for m in result.merged_context if m.chunk_index == 0]
    assert len(chunk_items) == 1
    assert chunk_items[0].source_type == "both"
    assert chunk_items[0].rrf_score > (1.0 / 61)

    assert "VECTOR RETRIEVAL:" in result.formatted_context
    assert "GRAPH RETRIEVAL:" in result.formatted_context
    assert "page 2" in result.formatted_context
    assert result.retrieval_metadata["vector_chunks"] == 1
    assert result.retrieval_metadata["graph_relationships"] == 1


def test_hybrid_fusion_respects_context_character_budget() -> None:
    engine = HybridContextFusionEngine(rrf_k=60, max_context_chars=250)
    vectors = [
        SourceCitation(
            document_id="doc-1",
            filename="long.txt",
            chunk_id=f"c-{i}",
            chunk_index=i,
            excerpt="A" * 180,
            score=0.8,
        )
        for i in range(5)
    ]

    result = engine.fuse(
        question="Summarize",
        vector_results=vectors,
        graph_results=[],
    )

    assert len(result.formatted_context) <= 350
