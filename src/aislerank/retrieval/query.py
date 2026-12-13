"""Boundary for future multilingual/structured query understanding."""

import re


def normalize_keyword_query(query: str) -> str:
    """Accept lexical keywords; never pretend to understand hard natural-language constraints."""
    normalized = " ".join(query.split())
    if re.search(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]", normalized):
        raise ValueError("请输入英文商品名称，例如 guitar。")
    if re.search(r"\b(must|without|exclude|excluding)\b|\bdo not\b", normalized, re.I):
        raise ValueError("请使用商品名称或功能关键词搜索。")
    if re.search(r"\b(under|below|budget|less than)\s*[:$€£]?\s*\d", normalized, re.I):
        raise ValueError("请在预算筛选中填写金额和币种。")
    return normalized
