"""检索链路单测：切分策略、BM25、精排、哈希嵌入、融合与父块回填。"""
from __future__ import annotations

import math

from backend.app.retrieval.bm25 import BM25Index
from backend.app.retrieval.chunking import (
    chunk_document,
    chunk_faq_pairs,
    chunk_manual_parent_child,
    chunk_policy_clauses,
)
from backend.app.retrieval.embedding import HashEmbedder, tokenize
from backend.app.retrieval.hybrid import HybridRetriever, SearchHit, rrf_fuse
from backend.app.retrieval.milvus_store import InMemoryVectorStore
from backend.app.retrieval.rerank import LexicalOverlapReranker, get_reranker

MANUAL = """\
# 规格参数
型号 ZP-ZT-001，白橡木升降书桌，桌面 120cm。

升降范围 72cm 至 118cm。

# 售后说明
整机质保 3 年。
"""
POLICY = """\
售后总则

第一条 签收后 7 天内可无理由退货。
第二条 定制类商品不支持无理由退货。
"""
FAQ = "问：发票怎么开？\n答：确认收货后在订单页申请，1 个工作日开出。"


# --- 切分 ---


def test_manual_parent_child_backfill_pointer():
    chunks = chunk_manual_parent_child("M-ZP-ZT-001", MANUAL)
    parents = [c for c in chunks if c.meta["is_parent"]]
    leaves = [c for c in chunks if not c.meta["is_parent"]]
    assert len(parents) == 2 and len(leaves) == 3
    assert all(c.parent_id in {p.chunk_id for p in parents} for c in leaves)
    # 父块 = 标题 + 全章节正文；子块只保留段落本身，回填后语境才完整
    assert parents[1].text == "售后说明\n整机质保 3 年。"
    assert leaves[-1].text == "整机质保 3 年。"


def test_policy_clauses_keep_clause_number():
    chunks = chunk_policy_clauses("POLICY-RMA", POLICY)
    assert chunks[0].meta["clause"] == "总则"
    clauses = [c for c in chunks if c.meta["clause"] != "总则"]
    assert [c.meta["clause"] for c in clauses] == ["第一条", "第二条"]
    assert clauses[0].text.startswith("第一条 签收后 7 天内")


def test_faq_pairs_split_question_and_answer():
    chunks = chunk_faq_pairs("FAQ-004", FAQ)
    assert len(chunks) == 1
    assert chunks[0].meta["question"] == "发票怎么开？"
    assert chunks[0].text.startswith("问：") and "答：" in chunks[0].text


def test_unknown_doc_type_falls_back_to_single_chunk():
    chunks = chunk_document("RAW-1", "misc", "原样保留")
    assert len(chunks) == 1 and chunks[0].chunk_id == "RAW-1#0"


def test_chunk_document_routes_by_type():
    assert chunk_document("M-X", "manual", MANUAL)[0].doc_type == "manual"
    assert chunk_document("POLICY-X", "policy", POLICY)[0].doc_type == "policy"
    assert chunk_document("FAQ-X", "faq", FAQ)[0].doc_type == "faq"


# --- BM25 ---


def test_bm25_empty_index_returns_nothing():
    assert BM25Index().search("乳胶枕") == []


def test_bm25_ranks_term_frequency_higher():
    idx = BM25Index()
    idx.add("d1", "乳胶枕 乳胶枕 乳胶枕 售价")
    idx.add("d2", "乳胶枕 床垫 沙发")
    idx.add("d3", "台灯 书桌")
    ranked = idx.search("乳胶枕")
    assert [d for d, _ in ranked] == ["d1", "d2"]
    assert ranked[0][1] > ranked[1][1]


def test_bm25_unknown_term_ignored_and_top_k_truncated():
    idx = BM25Index()
    for i in range(5):
        idx.add(f"d{i}", "乳胶枕 库存")
    assert idx.search("乳胶枕", top_k=2) != []
    assert len(idx.search("乳胶枕", top_k=2)) == 2
    assert idx.search("不存在的词") == []  # idf=0 的查询词不产生分数


def test_bm25_incremental_size():
    idx = BM25Index()
    idx.add("d1", "a b")
    idx.add("d2", "c d")
    assert idx.size == 2


# --- 精排 / 嵌入 ---


def test_reranker_empty_query_returns_zeros():
    assert LexicalOverlapReranker().rerank("", ["任意文本"]) == [0.0]


def test_reranker_prefers_overlap_and_penalizes_length():
    r = LexicalOverlapReranker()
    scores = r.rerank("白橡木 升降 书桌", ["白橡木升降书桌", "白橡木升降书桌" + "，备注" * 40,
                                          "乳胶枕 库存 540 件"])
    assert scores[0] > scores[1]  # 长度平滑惩罚冗长文本
    assert scores[0] > scores[2]


def test_get_reranker_falls_back_to_lexical():
    assert isinstance(get_reranker(), LexicalOverlapReranker)


def test_tokenize_handles_single_cjk_and_latin():
    tokens = tokenize("ZP 台灯 120cm")
    assert "zp" in tokens and "120cm" in tokens and "台灯" in tokens
    assert tokenize("台") == ["台"]  # 单字成词
    assert "乳胶" in tokenize("乳胶枕")


def test_hash_embedder_is_deterministic_and_normalized():
    emb = HashEmbedder(dim=32)
    a, b = emb.embed(["乳胶枕 售价 249 元", "乳胶枕 售价 249 元"])
    assert a == b
    assert len(a) == 32
    assert abs(math.sqrt(sum(v * v for v in a)) - 1.0) < 1e-9


# --- 融合与检索编排 ---


def test_rrf_tie_broken_by_doc_id():
    fused = rrf_fuse([["b"], ["a"]])
    assert [d for d, _ in fused] == ["a", "b"]
    assert fused[0][1] == fused[1][1]


def make_retriever(reranker=None) -> HybridRetriever:
    r = HybridRetriever(HashEmbedder(dim=64), InMemoryVectorStore(), reranker)
    r.add_documents(chunk_document("M-ZP-ZT-001", "manual", MANUAL)
                    + chunk_document("POLICY-RMA", "policy", POLICY)
                    + chunk_document("FAQ-004", "faq", FAQ))
    return r


def test_add_documents_counts_only_leaf_chunks():
    r = HybridRetriever(HashEmbedder(dim=64), InMemoryVectorStore())
    added = r.add_documents(chunk_manual_parent_child("M-ZP-ZT-001", MANUAL))
    assert added == 3  # 2 个父块不进索引，只回填


def test_search_respects_top_k_and_returns_hits():
    hits = make_retriever(LexicalOverlapReranker()).search("书桌 升降 120cm", top_k=2)
    assert len(hits) == 2 and all(isinstance(h, SearchHit) for h in hits)
    assert hits[0].doc_id == "M-ZP-ZT-001"
    assert hits[0].score >= hits[1].score


def test_search_without_reranker_uses_rrf_scores():
    hits = make_retriever().search("书桌 升降", top_k=3)
    assert hits and all(h.score > 0 for h in hits)
    # 单路召回最多 1/61，两路共识最多 2/61
    assert all(h.score <= 2 / 61 + 1e-12 for h in hits)
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


def test_evidence_block_respects_char_budget():
    hits = [
        SearchHit("c1", "DOC-1", "manual", "售价 249 元", 0.5,
                  {"snippet": "售价 249 元，库存 540 件，型号 ZP-ZC-001"}),
        SearchHit("c2", "DOC-2", "policy", "签收后 7 天", 0.4,
                  {"snippet": "签收后 7 天内可无理由退货，需保持商品完好"}),
    ]
    full = make_retriever().evidence_block(hits)
    assert len(full.splitlines()) == 2
    narrow = make_retriever().evidence_block(hits, max_chars=10)
    assert narrow == ""
