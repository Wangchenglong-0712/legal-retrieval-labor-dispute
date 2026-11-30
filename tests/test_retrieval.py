"""检索测试：pytest。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient

from app.main import app
from app.retrieval import Retriever, tokenize

client = TestClient(app)
retriever = Retriever()


def test_tokenize_contains_bigrams():
    tokens = tokenize("拖欠工资")
    assert "拖欠" in tokens
    assert "工资" in tokens


def test_search_unpaid_wages_returns_ldc30():
    """查询拖欠工资，劳动合同法第30条应在前列。"""
    result = retriever.search("公司拖欠我三个月工资", top_k=5)
    ids = [s["id"] for s in result["statutes"]]
    assert "ldc-30" in ids, f"ldc-30 不在结果中：{ids}"
    assert ids.index("ldc-30") <= 2


def test_search_illegal_termination_returns_ldc87():
    """查询违法解除，第87条应在前列。"""
    result = retriever.search("公司违法解除劳动合同，要赔偿金", top_k=5)
    ids = [s["id"] for s in result["statutes"]]
    assert "ldc-87" in ids, f"ldc-87 不在结果中：{ids}"
    assert ids.index("ldc-87") <= 2


def test_search_scores_sorted_descending():
    """分数应按降序排列。"""
    result = retriever.search("拖欠工资解除劳动合同加班", top_k=5)
    scores = [s["score"] for s in result["statutes"]]
    assert scores == sorted(scores, reverse=True)
    case_scores = [c["score"] for c in result["cases"]]
    assert case_scores == sorted(case_scores, reverse=True)
    assert result["cases"], "应返回相似案例"


def test_search_kind_filter():
    only_statute = retriever.search("拖欠工资", top_k=3, kind="statute")
    assert only_statute["statutes"] and not only_statute["cases"]
    only_case = retriever.search("拖欠工资", top_k=3, kind="case")
    assert only_case["cases"] and not only_case["statutes"]


def test_api_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"
    assert resp.json()["statutes"] == 11
    assert resp.json()["cases"] == 8


def test_api_search_sample():
    resp = client.post(
        "/api/search",
        json={"query": "公司拖欠我三个月工资，还把我辞退了", "top_k": 5, "kind": "all"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["statutes"] and data["cases"]
    assert "ldc-30" in [s["id"] for s in data["statutes"]]


def test_api_case_detail_and_404():
    resp = client.get("/api/cases/case-01")
    assert resp.status_code == 200
    assert resp.json()["id"] == "case-01"
    assert client.get("/api/cases/no-such-case").status_code == 404
