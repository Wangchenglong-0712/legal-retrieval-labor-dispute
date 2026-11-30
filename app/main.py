"""劳动纠纷法律检索与案例推荐 MVP（FastAPI）。

接口：
- GET  /              静态搜索页
- GET  /health        健康检查
- GET  /api/statutes  全部法条
- GET  /api/cases/{id} 单个案例详情
- POST /api/search    检索法条 + 相似案例
"""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .models import SearchRequest, SearchResponse
from .retrieval import Retriever

app = FastAPI(title="劳动纠纷法律检索与案例推荐", version="0.1.0")
_retriever = Retriever()

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

# 静态文件（搜索页的 CSS/JS 如有需要可放这里）
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def index():
    """搜索页。"""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health():
    """健康检查。"""
    return {"status": "ok", "statutes": len(_retriever.statutes), "cases": len(_retriever.cases)}


@app.get("/api/statutes")
def list_statutes():
    """返回全部法条。"""
    return _retriever.statutes


@app.get("/api/cases/{case_id}")
def get_case(case_id: str):
    """返回单个案例详情，找不到返回 404。"""
    for case in _retriever.cases:
        if case["id"] == case_id:
            return case
    raise HTTPException(status_code=404, detail=f"未找到案例：{case_id}")


@app.post("/api/search", response_model=SearchResponse)
def search(req: SearchRequest):
    """输入案情，返回相关法条 + 相似案例（按 BM25 分数降序）。"""
    return _retriever.search(query=req.query, top_k=req.top_k, kind=req.kind)
