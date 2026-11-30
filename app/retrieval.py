"""纯 Python BM25 检索（不依赖付费大模型 API，不需要 GPU）。

中文分词：优先使用 jieba（如果环境里装了），否则只用汉字单字 + 双字
（bigram）。单字保证短查询的召回，双字保证“拖欠工资”“违法解除”
这类词组的区分度。
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

# 尝试导入 jieba，失败也不影响运行
try:
    import jieba  # type: ignore
except Exception:  # pragma: no cover
    jieba = None

DATA_DIR = Path(__file__).resolve().parent / "data"

# 中文标点 + ASCII 标点，用于切分
_PUNCT = re.compile(r"[^\w\u4e00-\u9fff]+", re.UNICODE)
_CHINESE_RUN = re.compile(r"[\u4e00-\u9fff]+")


def tokenize(text: str) -> list[str]:
    """把文本切成检索词元：英文/数字按词切分，中文用单字+双字。"""
    if not text:
        return []
    text = text.lower()
    tokens: list[str] = []
    # 1. jieba 分词（如果可用），补充词级别的词元
    if jieba is not None:
        try:
            tokens.extend(w for w in jieba.lcut(text) if len(w.strip()) > 0)
        except Exception:
            pass
    # 2. 英文/数字词
    for word in re.findall(r"[a-z0-9]+", text):
        tokens.append(word)
    # 3. 中文单字 + 双字（保证召回与区分度）
    for run in _CHINESE_RUN.findall(text):
        tokens.extend(list(run))  # 单字
        tokens.extend(run[i:i + 2] for i in range(len(run) - 1))  # 双字
    return tokens


class BM25:
    """经典 BM25，k1=1.5, b=0.75。"""

    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.docs = docs
        self.k1 = k1
        self.b = b
        self.n = len(docs)
        self.doc_lens = [len(d) for d in docs]
        self.avgdl = sum(self.doc_lens) / self.n if self.n else 0.0
        # 文档频率
        df: dict[str, int] = {}
        for doc in docs:
            for term in set(doc):
                df[term] = df.get(term, 0) + 1
        self.df = df
        # 逆文档频率（加 1 平滑，避免负值）
        self.idf = {
            term: math.log(1 + (self.n - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def score(self, query_tokens: list[str], doc_idx: int) -> float:
        doc = self.docs[doc_idx]
        if not doc:
            return 0.0
        tf: dict[str, int] = {}
        for term in doc:
            tf[term] = tf.get(term, 0) + 1
        doc_len = self.doc_lens[doc_idx]
        denom_base = self.k1 * (1 - self.b + self.b * doc_len / self.avgdl) if self.avgdl else self.k1
        total = 0.0
        for term in set(query_tokens):
            if term not in tf:
                continue
            f = tf[term]
            total += self.idf.get(term, 0.0) * f * (self.k1 + 1) / (f + denom_base)
        return total


def load_data() -> tuple[list[dict], list[dict]]:
    """读取法条与案例 JSON。"""
    statutes = json.loads((DATA_DIR / "statutes.json").read_text(encoding="utf-8"))
    cases = json.loads((DATA_DIR / "cases.json").read_text(encoding="utf-8"))
    return statutes, cases


def _statute_text(s: dict) -> str:
    return " ".join([s.get("law", ""), s.get("article", ""), s.get("title", ""),
                     s.get("text", ""), " ".join(s.get("keywords", []))])


def _case_text(c: dict) -> str:
    return " ".join([c.get("title", ""), c.get("case_type", ""), c.get("facts", ""),
                     c.get("key_issue", ""), c.get("reasoning", ""), c.get("outcome", "")])


class Retriever:
    """法条 + 案例检索器，两个语料库各自建 BM25 索引。"""

    def __init__(self, statutes: list[dict] | None = None, cases: list[dict] | None = None):
        if statutes is None or cases is None:
            statutes, cases = load_data()
        self.statutes = statutes
        self.cases = cases
        # 标题 + 关键词 + 案由重复 2 次参与索引：让“拖欠工资”先命中
        # 第 30 条而不是反复出现“工资”二字的长条文，提升排序相关性。
        self._statute_bm25 = BM25([
            tokenize(_statute_text(s))
            + tokenize(" ".join([s.get("title", ""), " ".join(s.get("keywords", []))])) * 2
            for s in statutes
        ])
        self._case_bm25 = BM25([
            tokenize(_case_text(c))
            + tokenize(" ".join([c.get("title", ""), c.get("case_type", "")])) * 2
            for c in cases
        ])

    def _top(self, bm25: BM25, docs: list[dict], query_tokens: list[str], top_k: int) -> list[dict]:
        scored = [(bm25.score(query_tokens, i), i) for i in range(len(docs))]
        scored.sort(key=lambda x: x[0], reverse=True)
        out = []
        for score, i in scored[:top_k]:
            if score <= 0:
                continue
            out.append({"score": round(float(score), 4), "doc": docs[i]})
        return out

    def search(self, query: str, top_k: int = 5, kind: str = "all") -> dict:
        """检索。kind: all | statute | case。"""
        query = (query or "").strip()
        if not query:
            return {"query": query, "statutes": [], "cases": []}
        top_k = max(1, min(int(top_k), 20))
        tokens = tokenize(query)
        result: dict = {"query": query, "statutes": [], "cases": []}
        if kind in ("all", "statute"):
            result["statutes"] = [
                {"score": r["score"], "id": r["doc"]["id"], "law": r["doc"]["law"],
                 "article": r["doc"]["article"], "title": r["doc"]["title"],
                 "text": r["doc"]["text"], "text_type": r["doc"].get("text_type", ""),
                 "source": r["doc"].get("source", "")}
                for r in self._top(self._statute_bm25, self.statutes, tokens, top_k)
            ]
        if kind in ("all", "case"):
            result["cases"] = [
                {"score": r["score"], "id": r["doc"]["id"], "title": r["doc"]["title"],
                 "case_type": r["doc"].get("case_type", ""), "facts": r["doc"].get("facts", ""),
                 "key_issue": r["doc"].get("key_issue", ""),
                 "outcome": r["doc"].get("outcome", ""),
                 "related_statutes": r["doc"].get("related_statutes", []),
                 "source_note": r["doc"].get("source_note", "")}
                for r in self._top(self._case_bm25, self.cases, tokens, top_k)
            ]
        return result
