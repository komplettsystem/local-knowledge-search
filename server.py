#!/usr/bin/env python3
"""Local hybrid (BM25 + vector) search MCP server. Pure in-process math,
no LLM calls, no network calls, no Docker. Rebuild the index with
build_index.py after the mirror changes; this process serves queries
against the index on disk and reloads it when build_index.py has rewritten it.
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from fastembed import TextEmbedding
from mcp.server.fastmcp import FastMCP

from lib import tokenize, BM25, INDEX_DIR, searchable_text

RRF_K = 60
TOP_N_PER_METHOD = 30
N_RARE_TERMS = 3

# Verdict thresholds. STRONG requires coverage to be decisive on its own, or
# z to be decisive with at least some coverage (Z_STRONG_MIN_COVERAGE below);
# WEAK requires both to be decisively low; anything else is MODERATE -
# the two cheap signals don't always resolve "topically adjacent but wrong"
# from "genuinely relevant with little shared vocabulary" (see README), so
# that ambiguous zone is reported as such rather than forced to a verdict
# the numbers don't support.
#
# Z_STRONG=3.0 was picked for margin against a *measured* confirmed miss
# (max z 2.61 across its full returned set, on a regression case - a
# query about an entity absent from the whole corpus that still
# lands on a topically-adjacent chunk), not fitted to split it from the
# confirmed hits (which measured max z >= 3.55). A miss mislabeled STRONG is
# the exact failure this tool exists to prevent; a hit mislabeled MODERATE
# costs little, since MODERATE still shows every number and the full chunk.
Z_STRONG = 3.0
Z_WEAK = 1.0
COVERAGE_STRONG = 0.6
COVERAGE_WEAK = 0.25

# z alone used to be enough for STRONG. Queries made of rare words from
# unrelated notes, each word present somewhere in the corpus, reached z 3.4-4.7
# at coverage 0.30-0.40, so 11 of 14 no-answer queries read STRONG. 0.45 is
# margin above the highest such coverage measured (0.395), not fitted to the
# hits; it demotes 2 of 21 hits (coverage 0.345, 0.39) to MODERATE. See
# docs/relevance-signal-followup.md, "Coverage floor" (2026-10-09).
Z_STRONG_MIN_COVERAGE = 0.45

# A query term with zero corpus documents is close to proof the query names
# something the corpus never covers - it must not be outvoted by common
# terms that happen to match. See docs/relevance-signal-followup.md #1:
# measured absent_mass 0.577 on a confirmed miss whose coverage (42%) and z
# (2.4) otherwise landed in the MODERATE zone. A semantic-only paraphrase
# hit measured 0.462 - close enough to the 0.5 gate to be worth watching
# (see the follow-up doc's status section), but not yet crossing it.
ABSENT_MASS_WEAK = 0.5

# Cross-encoder reranking: the fused top RERANK_CANDIDATES chunks are scored by
# a small local model that reads the query and each chunk together, and the
# results are reordered by that score. z and coverage say whether a chunk is
# about the query's topic; on a gold set of 103 questions they could not tell
# "on topic" from "holds the answer" (no threshold improved one without
# hurting the other), while the reranker could. STRONG now also needs the
# reranker's score for the top chunk to reach RERANK_STRONG_MIN. A first value
# (4.26), fitted on 67 questions, cut wrong STRONGs on 40 fresh questions but
# also cut right ones (11 -> 7), mostly where the right chunk was first with a
# score of 1.3 to 2.6.
# Refitted on all 143: 1.0, a round value below that (1.0 and 1.25 score the same).
# On all 143: right STRONGs 34 -> 38, wrong 38 -> 21. It is a fitted value, not
# a margin like Z_STRONG's, and no unseen question has tested it yet.
# See docs/relevance-signal-followup.md, "Reranker". Set LKS_RERANK_MODEL=off to
# turn reranking off (the verdict then works as before).
RERANK_MODEL = os.environ.get("LKS_RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-12-v2")
RERANK_CANDIDATES = 20
RERANK_STRONG_MIN = 1.0

mcp = FastMCP("local-knowledge-search")

_state: dict = {}


def _index_dirs():
    """The index folders to serve: those in LOCAL_SEARCH_INDEX_DIRS (separated like PATH) plus those
    listed one per line in the file named by LOCAL_SEARCH_INDEX_DIRS_FILE, joined in that order; else
    the one INDEX_DIR. One folder per project lets a search scope be a list of projects without a copy
    of their chunks per scope. A list file is read on every query, so a project added to the scope later
    is picked up without editing the server's config; an empty one raises instead of falling back to
    the default index, which the scope may not be meant to see."""
    names = [p for p in os.environ.get("LOCAL_SEARCH_INDEX_DIRS", "").split(os.pathsep) if p]
    listing = os.environ.get("LOCAL_SEARCH_INDEX_DIRS_FILE")
    if listing:
        names += [line.strip() for line in Path(listing).read_text().splitlines() if line.strip()]
        if not names:
            raise RuntimeError(f"{listing} lists no index folders")
    return [Path(p) for p in names] or [INDEX_DIR]


def _index_signature():
    dirs = _index_dirs()
    stats = [(d / "records.json").stat() for d in dirs]
    return tuple(dirs), tuple((st.st_mtime_ns, st.st_size) for st in stats)


def _read_index():
    records, parts = [], []
    for d in _index_dirs():
        recs = json.loads((d / "records.json").read_text()) if (d / "records.json").exists() else None
        if not recs:
            raise RuntimeError(
                f"No index found in {d}. Run build_index.py first: "
                "~/.local-search/venv/bin/python3 ~/.local-search/build_index.py"
            )
        emb = np.load(d / "embeddings.npy")
        if len(emb) != len(recs):
            raise RuntimeError(f"index in {d} is mid-rebuild: {len(recs)} records, {len(emb)} embeddings")
        records += recs
        parts.append(emb)
    embeddings = np.concatenate(parts)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    embeddings = embeddings / norms
    bm25 = BM25([tokenize(searchable_text(r)) for r in records])
    # Coverage counts a chunk's own words only: counting its context too made
    # more questions with no answer in the corpus read STRONG.
    chunk_terms = [set(tokenize(r["text"])) for r in records]
    return dict(records=records, embeddings=embeddings, bm25=bm25, chunk_terms=chunk_terms)


def _load_index():
    signature = _index_signature()
    index = _read_index()
    embedder = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
    reranker = None
    if RERANK_MODEL.lower() not in ("", "off", "none"):
        from fastembed.rerank.cross_encoder import TextCrossEncoder
        reranker = TextCrossEncoder(model_name=RERANK_MODEL)
    _state.update(index, embedder=embedder, reranker=reranker, signature=signature)


def _refresh_index():
    """Load the index again if build_index.py has rewritten it since it was loaded. The models stay
    loaded. A rebuild caught half-written raises and leaves the loaded index in place; the next query
    tries again. build_index.py runs every few minutes and rewrites the files even when nothing
    changed, so that query pays a reload of about a third of a second (measured: 6,900 chunks)."""
    signature = _index_signature()
    if signature == _state.get("signature"):
        return
    _state.update(_read_index(), signature=signature)


def _verdict(z_best: float, coverage_best: float, absent_mass: float, rerank_top: float | None = None) -> str:
    if absent_mass >= ABSENT_MASS_WEAK:
        return "WEAK"
    if (z_best >= Z_STRONG and coverage_best >= Z_STRONG_MIN_COVERAGE) or coverage_best >= COVERAGE_STRONG:
        # Any corpus-absent term caps the label: the best chunk may match only the
        # query's common words. See docs/relevance-signal-followup.md, "Partial matches".
        if absent_mass > 0:
            return "MODERATE"
        # On topic is not the same as holding the answer: the reranker decides that.
        if rerank_top is not None and rerank_top < RERANK_STRONG_MIN:
            return "MODERATE"
        return "STRONG"
    if z_best < Z_WEAK and coverage_best < COVERAGE_WEAK:
        return "WEAK"
    return "MODERATE"


def _apply_rerank(results: list, scores: list, top_k: int) -> list:
    """Reorder results by reranker score (ties keep the fused order), cut to top_k, renumber."""
    order = sorted(range(len(results)), key=lambda i: -scores[i])[:top_k]
    out = []
    for rank, i in enumerate(order, start=1):
        out.append({**results[i], "rank": rank, "rerank": round(float(scores[i]), 3)})
    return out


def _search(query: str, top_k: int) -> dict:
    records = _state["records"]
    bm25 = _state["bm25"]
    bm25_scores = bm25.scores_for_query(tokenize(query))
    bm25_ranked = sorted(range(len(records)), key=lambda i: bm25_scores[i], reverse=True)[:TOP_N_PER_METHOD]

    query_vec = next(iter(_state["embedder"].embed([query])))
    query_vec = np.asarray(query_vec, dtype=np.float32)
    query_vec = query_vec / max(np.linalg.norm(query_vec), 1e-9)
    sims = _state["embeddings"] @ query_vec
    vec_ranked = sorted(range(len(records)), key=lambda i: sims[i], reverse=True)[:TOP_N_PER_METHOD]

    # Query-conditional background: how a random chunk in this corpus scores
    # against this query, so a hit's cosine can be read as "how far above
    # background" rather than as a meaningless absolute number.
    bg_mean = float(sims.mean())
    bg_std = float(sims.std())
    if bg_std < 1e-9:
        bg_std = 1e-9

    rrf_scores: dict[int, float] = {}
    for rank, idx in enumerate(bm25_ranked):
        rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (RRF_K + rank + 1)
    for rank, idx in enumerate(vec_ranked):
        rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (RRF_K + rank + 1)

    reranker = _state.get("reranker")
    pool = max(top_k, RERANK_CANDIDATES) if reranker else top_k
    best = sorted(rrf_scores.items(), key=lambda kv: kv[1], reverse=True)[:pool]

    # Distinct query terms weighted by corpus IDF. Coverage is reported as
    # the fraction of this IDF *mass* that literally appears in a chunk -
    # not a plain k/n count - so that matching one rare term (e.g. a proper
    # noun) counts for more than matching several common ones, and partial
    # overlap on mid-rarity terms isn't invisible just because it misses the
    # single rarest term. A handful of rarest terms are also picked out
    # purely for a human-readable display label (tie-broken on the term
    # itself so the label is reproducible run to run).
    distinct_terms = sorted(set(tokenize(query)))
    term_idf = {t: bm25.idf_for_term(t) for t in distinct_terms}
    total_idf_mass = sum(term_idf.values()) or 1e-9
    rare_terms = sorted(distinct_terms, key=lambda t: (-term_idf[t], t))[:N_RARE_TERMS]

    # Terms with zero corpus documents, and the share of the query's IDF
    # mass they hold - corpus-wide absence (not per-chunk absence), so this
    # is computed once here rather than per result below.
    absent_terms = [t for t in distinct_terms if t not in bm25.idf]
    absent_mass = sum(term_idf[t] for t in absent_terms) / total_idf_mass

    results = []
    for rank, (idx, score) in enumerate(best, start=1):
        r = records[idx]
        tf = _state["chunk_terms"][idx]
        matched_terms = [t for t in distinct_terms if t in tf]
        coverage = sum(term_idf[t] for t in matched_terms) / total_idf_mass
        matched_rare = [t for t in rare_terms if t in tf]
        z = (float(sims[idx]) - bg_mean) / bg_std
        results.append({
            "path": r["path"],
            "chunk_index": r["chunk_index"],
            "content": searchable_text(r),
            "score": round(score, 5),
            "rank": rank,
            "bm25": round(float(bm25_scores[idx]), 4),
            "cos": round(float(sims[idx]), 4),
            "z_raw": z,
            "z": round(z, 2),
            "coverage_raw": coverage,
            "coverage": round(coverage, 3),
            "rare_terms_matched": matched_rare,
            "rare_terms_total": rare_terms,
        })

    rerank_top = None
    if results and reranker:
        scores = list(reranker.rerank(query, [r["content"] for r in results]))
        results = _apply_rerank(results, scores, top_k)
        rerank_top = float(max(scores))

    if results:
        # The verdict looks at the best signal anywhere in the returned set,
        # not rank 1's - RRF rank is a fusion of both methods and is not
        # guaranteed to put the highest-z or highest-coverage chunk first.
        # Tried restricting both to the top-ranked chunk instead (see
        # docs/relevance-signal-followup.md #2); reverted after measuring it
        # against 25 real queries - it demonstrably drops real hits from
        # STRONG to MODERATE when fusion buries the actually-relevant chunk
        # below rank 1 (a query about disputing a parking ticket ranked the
        # matching procedure doc 6th, at z=3.13, behind an unrelated
        # doc at rank 1, z=2.45), with no observed case of the theorized
        # opposite failure (a spurious non-top-ranked z manufacturing a
        # false STRONG).
        z_best = max(r["z_raw"] for r in results)
        coverage_best = max(r["coverage_raw"] for r in results)
        verdict = _verdict(z_best, coverage_best, absent_mass, rerank_top)
    else:
        z_best = 0.0
        coverage_best = 0.0
        verdict = "WEAK"

    return {
        "results": results,
        "verdict": verdict,
        "z_best": round(z_best, 2),
        "coverage_best": round(coverage_best, 3),
        "rare_terms": rare_terms,
        "absent_terms": absent_terms,
        "absent_mass": round(absent_mass, 3),
        "rerank_top": round(rerank_top, 3) if rerank_top is not None else None,
        "bm25_spread": round(float(np.std([r["bm25"] for r in results])), 4) if results else 0.0,
        "cos_spread": round(float(np.std([r["cos"] for r in results])), 4) if results else 0.0,
    }


@mcp.tool()
def search_local_docs(query: str, top_k: int = 8) -> str:
    """Search the user's own personal notes, project docs, and work history
    (markdown files: strategy docs, session handovers, technical research,
    decisions made, past incidents, etc.).

    Call this FIRST - before web search, before any other knowledge-base or
    document-search tool - for any question that touches the user's own
    projects, prior decisions, past work, or anything they or their team
    wrote down. Only fall back to web search if this returns nothing
    relevant, or the question is clearly about public/external information
    (news, public documentation, general facts) that could not possibly be
    in the user's own notes.

    Hybrid BM25 + vector similarity search, pure local computation - no LLM
    calls, no network calls, single-digit-ms per query. Returns raw ranked
    chunks annotated with relevance signals (IDF-weighted term coverage,
    background-relative z-score) for you to read and judge yourself -
    nothing is filtered out, including weak matches, so a "WEAK" or
    "MODERATE" verdict means judge the chunks skeptically, not that
    anything was hidden. With the local reranker on (the default), results
    are ordered by it, and "STRONG" means the first chunk usually holds the
    answer, at least partly (about 2 times in 3 on the test set); a chunk
    that is only on the topic is more likely to read "MODERATE"."""
    _refresh_index()
    out = _search(query, top_k)
    results = out["results"]
    if not results:
        return "No results."

    rare_terms = out["rare_terms"]
    rare_label = ", ".join(rare_terms) if rare_terms else "(no distinctive terms in query)"
    header = (
        f'query: "{query}"\n'
        f'relevance: {out["verdict"]} — best-in-set z {out["z_best"]:+.1f}σ above background, '
        f'best-in-set IDF-weighted coverage {out["coverage_best"]*100:.0f}% '
        f'(rarest query terms: [{rare_label}])\n'
        f'spread across returned set: bm25 σ={out["bm25_spread"]}, cos σ={out["cos_spread"]}'
    )
    if out["rerank_top"] is not None:
        header += (
            f'\nordered by local reranker; its score for the first chunk: {out["rerank_top"]:+.2f} '
            f'(STRONG needs >= {RERANK_STRONG_MIN})'
        )
    if out["absent_terms"]:
        header += (
            f'\n{len(out["absent_terms"])} query term(s) absent from the entire corpus: '
            f'{out["absent_terms"]} ({out["absent_mass"]*100:.0f}% of query IDF mass)'
        )
    if out["verdict"] == "STRONG" and out["rerank_top"] is not None:
        header += "\n(the first chunk usually holds the answer, at least partly - about 2 in 3 on the test set; still read it)"
    elif out["verdict"] == "WEAK":
        header += "\n(corpus likely contains little or nothing on this topic - all results still shown below)"
    elif out["verdict"] == "MODERATE":
        header += "\n(signals are ambiguous - could be a real but loosely-worded match, or a topically adjacent false positive; read the chunks below before trusting them)"

    lines = [header]
    for r in results:
        rare_str = f'{len(r["rare_terms_matched"])}/{len(rare_terms)} {rare_terms}' if rare_terms else "n/a"
        lines.append(
            f"### {r['path']} (chunk {r['chunk_index']})\n"
            f'    rank {r["rank"]} | z {r["z"]:+.1f}σ | coverage {r["coverage"]*100:.0f}% | '
            f'rare_terms {rare_str} | bm25 {r["bm25"]} | cos {r["cos"]} | fused {r["score"]}'
            + (f' | rerank {r["rerank"]}' if "rerank" in r else "") + "\n"
            f"{r['content']}"
        )
    return "\n\n---\n\n".join(lines)


if __name__ == "__main__":
    _load_index()
    mcp.run(transport="stdio")
