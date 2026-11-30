"""请求 / 响应模型（Pydantic）。"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class SearchRequest(BaseModel):
    """搜索请求。"""

    query: str = Field(..., min_length=1, description="案情或问题描述，例如：公司拖欠我三个月工资")
    top_k: int = Field(5, ge=1, le=20, description="每类最多返回条数")
    kind: Literal["all", "statute", "case"] = Field("all", description="all=法条+案例，statute=只看法条，case=只看案例")


class StatuteResult(BaseModel):
    score: float
    id: str
    law: str
    article: str
    title: str
    text: str
    text_type: str = ""
    source: str = ""


class CaseResult(BaseModel):
    score: float
    id: str
    title: str
    case_type: str = ""
    facts: str = ""
    key_issue: str = ""
    outcome: str = ""
    related_statutes: list[str] = []
    source_note: str = ""


class SearchResponse(BaseModel):
    query: str
    statutes: list[StatuteResult] = []
    cases: list[CaseResult] = []
