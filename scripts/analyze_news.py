#!/usr/bin/env python3
"""
基于结构化新闻数据生成 AI 日报分析。

输出：
- Markdown 日报
- PDF 日报（如果本地具备 reportlab）
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests


SOURCE_WEIGHT = {
    "official": 1.0,
    "media": 0.8,
    "aggregator": 0.6,
    "social": 0.5,
}

TECH_TOPICS = {"agent", "reasoning_model", "multimodal", "embodied_ai", "ai_infrastructure"}
APP_TOPICS = {"ai_application"}
POLICY_TOPICS = {"ai_policy", "ai_security"}
CAPITAL_TOPICS = {"ai_capital"}
DEFAULT_ENV_FILE = ".env.report"
DEFAULT_CHUNK_SIZE = 20
DEFAULT_CHUNK_PROMPT_FILE = Path("prompts/report_chunk_analysis_prompt.json")
DEFAULT_FINAL_PROMPT_FILE = Path("prompts/report_final_generation_prompt.json")


@dataclass
class RankedRecord:
    record: dict[str, Any]
    hot_score: float
    recency_score: float
    topic_frequency: int
    anchor_frequency: int


def load_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip("'").strip('"')
    return values


def resolve_setting(cli_value, env_key: str, file_env: dict[str, str], default):
    if cli_value is not None:
        return cli_value
    if env_key in os.environ:
        return os.environ[env_key]
    if env_key in file_env:
        return file_env[env_key]
    return default


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            raw = line.strip()
            if raw:
                items.append(json.loads(raw))
    return items


def load_prompt_template(path: Path) -> dict[str, str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    system_prompt = data.get("system_prompt", "").strip()
    user_prompt_template = data.get("user_prompt_template", "").strip()
    if not system_prompt or not user_prompt_template:
        raise ValueError(f"Prompt 模版格式不正确: {path}")
    return {
        "system_prompt": system_prompt,
        "user_prompt_template": user_prompt_template,
    }


def render_template(template: str, context: dict[str, Any]) -> str:
    rendered = template
    for key, value in context.items():
        rendered = rendered.replace(f"{{{{{key}}}}}", str(value))
    return rendered


def chunk_records(records: list[dict[str, Any]], chunk_size: int) -> list[list[dict[str, Any]]]:
    size = max(1, chunk_size)
    return [records[index : index + size] for index in range(0, len(records), size)]


def compact_record_for_llm(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "news_id": record.get("news_id"),
        "title": record.get("title"),
        "source": record.get("source"),
        "source_type": record.get("source_type"),
        "published_at": record.get("published_at"),
        "event_type": record.get("event_type"),
        "main_topic": record.get("main_topic"),
        "subtopics": record.get("subtopics", []),
        "companies": record.get("companies", []),
        "products_models": record.get("products_models", []),
        "persons": record.get("persons", []),
        "regions": record.get("regions", []),
        "summary_structured": record.get("summary_structured"),
        "key_facts": record.get("key_facts", []),
        "impact_scope": record.get("impact_scope"),
        "sentiment": record.get("sentiment"),
        "risk_signal": record.get("risk_signal"),
        "opportunity_signal": record.get("opportunity_signal"),
        "importance_score": record.get("importance_score"),
        "confidence": record.get("confidence"),
        "mention_array": record.get("mention_array", []),
        "evidence": record.get("evidence", []),
    }


def call_chat_completion(
    api_key: str,
    base_url: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
) -> str:
    endpoint = base_url.rstrip("/") + "/chat/completions"
    response = requests.post(
        endpoint,
        timeout=120,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": model,
            "temperature": 0.3,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        },
    )
    response.raise_for_status()
    data = response.json()
    return data["choices"][0]["message"]["content"].strip() + "\n"


def extract_json_object(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]*\}", stripped)
        if not match:
            raise ValueError("模型返回中未找到有效 JSON 对象")
        parsed = json.loads(match.group(0))
    if not isinstance(parsed, dict):
        raise ValueError("模型返回的 JSON 根节点必须是对象")
    return parsed


def normalize_chunk_analysis_result(
    parsed: dict[str, Any],
    chunk_index: int,
    total_chunks: int,
    chunk: list[dict[str, Any]],
) -> dict[str, Any]:
    hotspot_candidates = parsed.get("hotspot_candidates", [])
    if not isinstance(hotspot_candidates, list):
        hotspot_candidates = []

    normalized_hotspots: list[dict[str, Any]] = []
    for item in hotspot_candidates:
        if not isinstance(item, dict):
            continue
        hot_score = item.get("hot_score", 0)
        try:
            hot_score = float(hot_score)
        except (TypeError, ValueError):
            hot_score = 0.0
        score_breakdown = item.get("score_breakdown", {})
        if not isinstance(score_breakdown, dict):
            score_breakdown = {}
        normalized_hotspots.append(
            {
                "news_id": item.get("news_id", ""),
                "title": item.get("title", ""),
                "hot_score": max(0.0, min(100.0, round(hot_score, 2))),
                "reason": item.get("reason", ""),
                "event_type": item.get("event_type", ""),
                "main_topic": item.get("main_topic", ""),
                "source": item.get("source", ""),
                "score_breakdown": {
                    "event_importance": float(score_breakdown.get("event_importance", 0) or 0),
                    "source_authority": float(score_breakdown.get("source_authority", 0) or 0),
                    "numeric_signal": float(score_breakdown.get("numeric_signal", 0) or 0),
                    "impact_scope": float(score_breakdown.get("impact_scope", 0) or 0),
                    "timeliness": float(score_breakdown.get("timeliness", 0) or 0),
                },
            }
        )

    return {
        "chunk_index": chunk_index,
        "total_chunks": total_chunks,
        "sample_count": len(chunk),
        "titles": [record.get("title", "") for record in chunk],
        "chunk_summary": parsed.get("chunk_summary", ""),
        "hotspot_candidates": normalized_hotspots,
        "trend_signals": parsed.get("trend_signals", []),
        "risk_signals": parsed.get("risk_signals", []),
        "opportunity_signals": parsed.get("opportunity_signals", []),
        "notable_numbers": parsed.get("notable_numbers", []),
        "raw_response": parsed,
    }


def aggregate_hotspots(chunk_results: list[dict[str, Any]], top_n: int) -> list[dict[str, Any]]:
    all_hotspots: list[dict[str, Any]] = []
    for chunk in chunk_results:
        all_hotspots.extend(chunk.get("hotspot_candidates", []))

    merged: dict[str, dict[str, Any]] = {}
    for item in all_hotspots:
        title = str(item.get("title", "")).strip().lower()
        if not title:
            continue
        if title not in merged:
            merged[title] = {
                **item,
                "support_count": 1,
                "reasons": [item.get("reason", "")] if item.get("reason") else [],
            }
            continue

        current = merged[title]
        current["support_count"] += 1
        if item.get("reason"):
            current["reasons"] = list(dict.fromkeys(current.get("reasons", []) + [item["reason"]]))
        if float(item.get("hot_score", 0.0)) > float(current.get("hot_score", 0.0)):
            current.update(
                {
                    "news_id": item.get("news_id", current.get("news_id", "")),
                    "title": item.get("title", current.get("title", "")),
                    "hot_score": item.get("hot_score", current.get("hot_score", 0.0)),
                    "reason": item.get("reason", current.get("reason", "")),
                    "event_type": item.get("event_type", current.get("event_type", "")),
                    "main_topic": item.get("main_topic", current.get("main_topic", "")),
                    "source": item.get("source", current.get("source", "")),
                    "score_breakdown": item.get("score_breakdown", current.get("score_breakdown", {})),
                }
            )

    selected = sorted(merged.values(), key=lambda item: item.get("hot_score", 0.0), reverse=True)
    for item in selected:
        item["reasons"] = item.get("reasons", [])[:3]
    if len(selected) > top_n:
        selected = selected[:top_n]
    return selected


def latest_structured_file(processed_dir: Path) -> Path:
    candidates = sorted(processed_dir.glob("*_structured.jsonl"))
    if not candidates:
        raise FileNotFoundError(f"未找到结构化文件: {processed_dir}/*_structured.jsonl")
    return candidates[-1]


def today_structured_file(data_dir: Path) -> Path:
    today_part = datetime.now().strftime("%Y%m%d")
    return data_dir / f"{today_part}_structured.jsonl"


def parse_datetime(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)


def primary_anchor(record: dict[str, Any]) -> str:
    products = record.get("products_models") or []
    companies = record.get("companies") or []
    if products:
        return products[0].lower()
    if companies:
        return companies[0].lower()
    return (record.get("main_topic") or record.get("event_type") or "general").lower()


def diversity_key(record: dict[str, Any]) -> tuple[str, str]:
    return (record.get("event_type", "market"), primary_anchor(record))


def compute_ranked_records(records: list[dict[str, Any]]) -> list[RankedRecord]:
    topic_counts = Counter(record.get("main_topic", "general") for record in records)
    anchor_counts = Counter(primary_anchor(record) for record in records)
    latest_time = max(parse_datetime(record["published_at"]) for record in records)
    oldest_time = min(parse_datetime(record["published_at"]) for record in records)
    total_window_hours = max((latest_time - oldest_time).total_seconds() / 3600.0, 1.0)
    max_topic_frequency = max(topic_counts.values()) if topic_counts else 1
    max_anchor_frequency = max(anchor_counts.values()) if anchor_counts else 1

    ranked: list[RankedRecord] = []
    for record in records:
        published_at = parse_datetime(record["published_at"])
        age_hours = (latest_time - published_at).total_seconds() / 3600.0
        recency_score = max(0.0, 1.0 - (age_hours / total_window_hours))
        topic_frequency = topic_counts[record.get("main_topic", "general")]
        anchor_frequency = anchor_counts[primary_anchor(record)]
        importance_norm = float(record.get("importance_score", 3)) / 5.0
        source_norm = SOURCE_WEIGHT.get(record.get("source_type", ""), 0.5)
        topic_norm = topic_frequency / max_topic_frequency
        cross_source_bonus = anchor_frequency / max_anchor_frequency
        specificity_bonus = 0.0
        title = record.get("title", "")
        event_type = record.get("event_type", "")
        main_topic = record.get("main_topic", "")
        products = record.get("products_models", [])

        if event_type in {"model_release", "product_update", "funding", "policy", "security", "partnership", "research"}:
            specificity_bonus += 0.12
        if products:
            specificity_bonus += 0.06
        if event_type == "market":
            specificity_bonus -= 0.12
        if main_topic == "market":
            specificity_bonus -= 0.08
        if re.search(r"\bwhy\b|\bhow\b|\bquestions\b|\bpodcast\b|\bepisode\b|观点|评论|illusion", title, flags=re.I):
            specificity_bonus -= 0.08

        hot_score = (
            0.40 * importance_norm
            + 0.20 * source_norm
            + 0.20 * topic_norm
            + 0.10 * recency_score
            + 0.10 * cross_source_bonus
            + specificity_bonus
        ) * 100.0
        ranked.append(
            RankedRecord(
                record=record,
                hot_score=round(hot_score, 2),
                recency_score=round(recency_score, 3),
                topic_frequency=topic_frequency,
                anchor_frequency=anchor_frequency,
            )
        )
    ranked.sort(key=lambda item: item.hot_score, reverse=True)
    return ranked


def select_top_events(ranked_records: list[RankedRecord], top_n: int) -> list[RankedRecord]:
    selected: list[RankedRecord] = []
    seen = set()
    prioritized = [
        item
        for item in ranked_records
        if item.record.get("event_type") != "market" or item.record.get("main_topic") != "market"
    ]
    fallback = [item for item in ranked_records if item not in prioritized]

    for bucket in (prioritized, fallback):
        for item in bucket:
            key = diversity_key(item.record)
            if key in seen:
                continue
            selected.append(item)
            seen.add(key)
            if len(selected) >= top_n:
                return selected
    return selected


def summarize_sources(records: list[dict[str, Any]]) -> str:
    counts = Counter(record.get("source", "") for record in records)
    return "，".join(f"{source} {count} 条" for source, count in counts.most_common())


def build_hotspot_line(item: RankedRecord, index: int) -> str:
    record = item.record
    companies = " / ".join(record.get("companies", [])[:2]) or "未识别核心公司"
    return (
        f"{index}. **{record['title']}**"
        f"  \n   - 来源：{record['source']} | 事件类型：`{record['event_type']}` | 主题：`{record['main_topic']}`"
        f" | 热点分：`{item.hot_score}`"
        f"  \n   - 逻辑支撑：重要性 {record['importance_score']} / 5，主题出现 {item.topic_frequency} 次，"
        f"主锚点出现 {item.anchor_frequency} 次，核心主体 {companies}。"
    )


def build_deep_dive(item: RankedRecord) -> str:
    record = item.record
    background = record.get("summary_structured", "")
    facts = record.get("key_facts", [])[:3]
    impact_parts = []
    if record.get("impact_scope"):
        impact_parts.append(f"影响面偏向 `{record['impact_scope']}`")
    if record.get("risk_signal"):
        impact_parts.append(record["risk_signal"])
    if record.get("opportunity_signal"):
        impact_parts.append(record["opportunity_signal"])
    if not impact_parts:
        impact_parts.append("当前更多体现为行业动态信号，需要结合后续多源报道继续验证影响扩散程度。")

    fact_text = "；".join(facts) if facts else "暂无更多结构化事实。"
    impact_text = "；".join(impact_parts)
    return (
        f"### {record['title']}\n"
        f"- 背景：{background}\n"
        f"- 关键事实：{fact_text}\n"
        f"- 影响分析：{impact_text}\n"
    )


def top_entities(records: list[dict[str, Any]], key: str, limit: int = 3) -> list[str]:
    counter = Counter()
    for record in records:
        for value in record.get(key, []):
            counter[value] += 1
    return [name for name, _ in counter.most_common(limit)]


def trend_records(records: list[dict[str, Any]], dimension: str) -> list[dict[str, Any]]:
    matched: list[dict[str, Any]] = []
    for record in records:
        subtopics = set(record.get("subtopics", []))
        event_type = record.get("event_type", "")
        impact_scope = record.get("impact_scope", "")
        text = " ".join([record.get("title", ""), record.get("summary_structured", "")])
        if dimension == "technology":
            if subtopics & TECH_TOPICS or event_type in {"model_release", "research", "security"}:
                matched.append(record)
        elif dimension == "application":
            if subtopics & APP_TOPICS or impact_scope == "business" or event_type in {"product_update", "partnership"}:
                matched.append(record)
        elif dimension == "policy":
            if subtopics & POLICY_TOPICS or event_type in {"policy", "security"}:
                matched.append(record)
        elif dimension == "capital":
            if (
                subtopics & CAPITAL_TOPICS
                or event_type == "funding"
                or re.search(r"融资|investment|funding|估值|acquisition|收购|ipo|上市", text, flags=re.I)
            ):
                matched.append(record)
    return matched


def build_trend_line(records: list[dict[str, Any]], dimension: str, label: str) -> str:
    if not records:
        return f"- **{label}**：当天相关信号较少，不构成主要趋势主线。"

    companies = top_entities(records, "companies")
    topics = Counter(record.get("main_topic", "general") for record in records)
    top_topic, _ = topics.most_common(1)[0]
    event_types = Counter(record.get("event_type", "market") for record in records)
    top_event_type, _ = event_types.most_common(1)[0]
    sample_titles = "；".join(record["title"] for record in records[:2])

    insight = (
        f"当天 `{label}` 方向共有 {len(records)} 条信号，"
        f"以 `{top_topic}` / `{top_event_type}` 为主，"
        f"说明这一维度正持续升温。"
    )
    if companies:
        insight += f" 主要涉及 {', '.join(companies)}。"
    if dimension == "technology":
        insight += " 这表明模型能力、Agent 工作流或基础设施仍是技术演进主线。"
    elif dimension == "application":
        insight += " 这说明行业关注点正在从技术展示转向具体场景落地和产品能力封装。"
    elif dimension == "policy":
        insight += " 这说明治理、安全与合规仍然是 AI 扩张过程中的关键约束。"
    elif dimension == "capital":
        insight += " 这说明市场仍在围绕高确定性方向寻找投资与商业化机会。"

    return f"- **{label}**：{insight} 代表性事件包括：{sample_titles}"


def select_risk_items(ranked_records: list[RankedRecord], limit: int = 3) -> list[RankedRecord]:
    results = []
    for item in ranked_records:
        record = item.record
        if record.get("risk_signal") or record.get("sentiment") in {"negative", "mixed"} or record.get("event_type") in {"security", "policy"}:
            results.append(item)
        if len(results) >= limit:
            break
    return results


def select_opportunity_items(ranked_records: list[RankedRecord], limit: int = 3) -> list[RankedRecord]:
    results = []
    for item in ranked_records:
        record = item.record
        if record.get("opportunity_signal") and record.get("importance_score", 0) >= 4:
            results.append(item)
        if len(results) >= limit:
            break
    return results


def build_markdown(
    date_label: str,
    records: list[dict[str, Any]],
    top_events: list[RankedRecord],
    ranked_records: list[RankedRecord],
) -> str:
    header = [
        f"# AI 分析日报（{date_label}）",
        "",
        "## 今日概览",
        f"- 样本总量：{len(records)} 条",
        f"- 来源覆盖：{summarize_sources(records)}",
        f"- 结构化处理：已基于规则抽取完成热点排序、趋势归纳、风险与机会识别",
        "",
        "## 今日AI领域主要热点",
        "",
    ]
    hotspot_lines = [build_hotspot_line(item, index + 1) for index, item in enumerate(top_events)]

    deep_dive = ["", "## 重要事件深度总结", ""]
    for item in top_events[:3]:
        deep_dive.append(build_deep_dive(item))

    trend_lines = [
        "",
        "## 趋势判断",
        "",
        build_trend_line(trend_records(records, "technology"), "technology", "技术方向"),
        build_trend_line(trend_records(records, "application"), "application", "应用方向"),
        build_trend_line(trend_records(records, "policy"), "policy", "政策方向"),
        build_trend_line(trend_records(records, "capital"), "capital", "资本方向"),
    ]

    risk_items = select_risk_items(ranked_records)
    opportunity_items = select_opportunity_items(ranked_records)
    risk_lines = ["", "## 风险或机会提示", ""]
    if risk_items:
        risk_lines.append("### 风险提示")
        for item in risk_items:
            record = item.record
            risk_lines.append(
                f"- **{record['title']}**：{record.get('risk_signal') or '事件呈现负面或不确定性信号，需要持续跟踪。'}"
            )
    else:
        risk_lines.append("### 风险提示")
        risk_lines.append("- 当天未出现特别集中的高强度风险事件，但安全与治理议题仍需持续观察。")

    if opportunity_items:
        risk_lines.append("")
        risk_lines.append("### 机会提示")
        for item in opportunity_items:
            record = item.record
            risk_lines.append(
                f"- **{record['title']}**：{record.get('opportunity_signal') or '该事件体现出产品化或商业化机会。'}"
            )
    else:
        risk_lines.append("")
        risk_lines.append("### 机会提示")
        risk_lines.append("- 当天机会更多集中在产品发布、企业落地和基础设施扩张，适合继续观察后续跟进报道。")

    appendix = [
        "",
        "## 分析说明",
        "",
        "- 本日报基于结构化字段进行规则分析，排序逻辑综合考虑 `importance_score`、来源权重、主题频次、时效性和跨来源锚点频次。",
        "- 当前版本未使用 LLM 参与日报生成，保证可离线复现；后续可在你提供 DeepSeek API 后升级为规则+LLM 的混合分析模式。",
    ]
    return "\n".join(header + hotspot_lines + deep_dive + trend_lines + risk_lines + appendix) + "\n"


def analyze_chunks_with_llm(
    date_label: str,
    records: list[dict[str, Any]],
    chunk_size: int,
    api_key: str,
    base_url: str,
    model: str,
    chunk_prompt_file: Path,
) -> list[dict[str, Any]]:
    prompt_template = load_prompt_template(chunk_prompt_file)
    record_chunks = chunk_records(records, chunk_size)
    chunk_results: list[dict[str, Any]] = []
    total_chunks = len(record_chunks)

    for chunk_index, chunk in enumerate(record_chunks, start=1):
        compact_records = [compact_record_for_llm(record) for record in chunk]
        user_prompt = render_template(
            prompt_template["user_prompt_template"],
            {
                "date": date_label,
                "chunk_index": chunk_index,
                "total_chunks": total_chunks,
                "chunk_size": len(chunk),
                "records_json": json.dumps(compact_records, ensure_ascii=False, indent=2),
            },
        )
        response_text = call_chat_completion(
            api_key=api_key,
            base_url=base_url,
            model=model,
            system_prompt=prompt_template["system_prompt"],
            user_prompt=user_prompt,
        )
        parsed = extract_json_object(response_text)
        chunk_results.append(
            normalize_chunk_analysis_result(
                parsed=parsed,
                chunk_index=chunk_index,
                total_chunks=total_chunks,
                chunk=chunk,
            )
        )
    return chunk_results


def build_final_report_with_llm(
    date_label: str,
    records: list[dict[str, Any]],
    chunk_results: list[dict[str, Any]],
    top_n: int,
    api_key: str,
    base_url: str,
    model: str,
    final_prompt_file: Path,
) -> str:
    prompt_template = load_prompt_template(final_prompt_file)
    top_hotspots = aggregate_hotspots(chunk_results, top_n)
    user_prompt = render_template(
        prompt_template["user_prompt_template"],
        {
            "date": date_label,
            "sample_count": len(records),
            "chunk_count": len(chunk_results),
            "top_n": top_n,
            "source_summary": summarize_sources(records),
            "top_hotspots_json": json.dumps(top_hotspots, ensure_ascii=False, indent=2),
            "chunk_analyses_json": json.dumps(chunk_results, ensure_ascii=False, indent=2),
        },
    )
    return call_chat_completion(
        api_key=api_key,
        base_url=base_url,
        model=model,
        system_prompt=prompt_template["system_prompt"],
        user_prompt=user_prompt,
    )


def generate_pdf(markdown_text: str, output_path: Path) -> tuple[bool, str]:
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.lib.units import mm
        from reportlab.pdfbase.cidfonts import UnicodeCIDFont
        from reportlab.pdfbase import pdfmetrics
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer
    except Exception:
        return False, "reportlab 不可用，已跳过 PDF 生成。"

    pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitleCN",
        parent=styles["Title"],
        fontName="STSong-Light",
        fontSize=18,
        leading=24,
        spaceAfter=8,
    )
    heading_style = ParagraphStyle(
        "HeadingCN",
        parent=styles["Heading2"],
        fontName="STSong-Light",
        fontSize=14,
        leading=18,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "BodyCN",
        parent=styles["BodyText"],
        fontName="STSong-Light",
        fontSize=10.5,
        leading=16,
        spaceAfter=4,
    )

    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        rightMargin=16 * mm,
        leftMargin=16 * mm,
        topMargin=14 * mm,
        bottomMargin=14 * mm,
    )
    story = []
    for line in markdown_text.splitlines():
        stripped = line.strip()
        if not stripped:
            story.append(Spacer(1, 4))
            continue
        if stripped.startswith("# "):
            story.append(Paragraph(stripped[2:], title_style))
        elif stripped.startswith("## "):
            story.append(Spacer(1, 6))
            story.append(Paragraph(stripped[3:], heading_style))
        elif stripped.startswith("### "):
            story.append(Paragraph(stripped[4:], heading_style))
        else:
            text = stripped
            text = re.sub(r"\*\*(.*?)\*\*", r"<b>\1</b>", text)
            story.append(Paragraph(text, body_style))
    doc.build(story)
    return True, ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="基于结构化数据生成 AI 日报分析")
    parser.add_argument("--input", type=Path, default=None, help="输入 structured JSONL 文件")
    parser.add_argument("--env-file", type=Path, default=Path(DEFAULT_ENV_FILE), help="日报配置文件路径")
    parser.add_argument("--output-dir", type=Path, default=None, help="输出目录")
    parser.add_argument("--chunk-size", type=int, default=None, help="每次送给模型分析的结构化新闻条数")
    parser.add_argument("--top-n", type=int, default=None, help="热点事件数量，建议 3-5")
    parser.add_argument("--api-key", type=str, default=None, help="DeepSeek API Key，仅用于日报生成")
    parser.add_argument("--base-url", type=str, default=None, help="DeepSeek API Base URL")
    parser.add_argument("--model", type=str, default=None, help="DeepSeek 模型名")
    parser.add_argument("--chunk-prompt-file", type=Path, default=None, help="分片分析 prompt 模版文件")
    parser.add_argument("--final-prompt-file", type=Path, default=None, help="最终日报生成 prompt 模版文件")
    parser.add_argument("--disable-llm", action="store_true", help="禁用 LLM，强制使用规则版日报")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    file_env = load_env_file(args.env_file)
    structured_dir = Path("data/structured")
    default_input_path = today_structured_file(structured_dir)
    input_path = Path(resolve_setting(args.input, "REPORT_INPUT_FILE", file_env, default_input_path))
    if not input_path.exists():
        if args.input is None and "REPORT_INPUT_FILE" not in os.environ and not file_env.get("REPORT_INPUT_FILE"):
            raise FileNotFoundError(f"未找到今日结构化文件: {input_path}")
        raise FileNotFoundError(f"未找到配置的结构化文件: {input_path}")
    date_match = re.search(r"(\d{8})_structured\.jsonl$", input_path.name)
    date_part = date_match.group(1) if date_match else datetime.now().strftime("%Y%m%d")
    records = load_jsonl(input_path)
    if not records:
        raise ValueError(f"输入文件没有可用于日报生成的记录: {input_path}")

    top_n = int(resolve_setting(args.top_n, "REPORT_TOP_N", file_env, 5))
    chunk_size = int(resolve_setting(args.chunk_size, "REPORT_CHUNK_SIZE", file_env, DEFAULT_CHUNK_SIZE))

    output_dir = Path(resolve_setting(args.output_dir, "REPORT_OUTPUT_DIR", file_env, "outputs/report"))
    output_dir.mkdir(parents=True, exist_ok=True)
    markdown_path = output_dir / f"{date_part}_daily_report.md"
    pdf_path = output_dir / f"{date_part}_daily_report.pdf"
    chunk_analysis_path = output_dir / f"{date_part}_chunk_analyses.json"
    api_key = str(resolve_setting(args.api_key, "DEEPSEEK_API_KEY", file_env, ""))
    base_url = str(resolve_setting(args.base_url, "DEEPSEEK_BASE_URL", file_env, "https://api.deepseek.com"))
    model = str(resolve_setting(args.model, "DEEPSEEK_MODEL", file_env, "deepseek-chat"))
    chunk_prompt_file = Path(
        resolve_setting(args.chunk_prompt_file, "REPORT_CHUNK_PROMPT_FILE", file_env, str(DEFAULT_CHUNK_PROMPT_FILE))
    )
    final_prompt_file = Path(
        resolve_setting(args.final_prompt_file, "REPORT_FINAL_PROMPT_FILE", file_env, str(DEFAULT_FINAL_PROMPT_FILE))
    )

    markdown_text = ""
    llm_used = False
    llm_error = ""
    llm_call_count = 0
    if not args.disable_llm and api_key:
        try:
            chunk_results = analyze_chunks_with_llm(
                date_label=date_part,
                records=records,
                chunk_size=chunk_size,
                api_key=api_key,
                base_url=base_url,
                model=model,
                chunk_prompt_file=chunk_prompt_file,
            )
            chunk_analysis_path.write_text(
                json.dumps(chunk_results, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            markdown_text = build_final_report_with_llm(
                date_label=date_part,
                records=records,
                chunk_results=chunk_results,
                top_n=max(3, min(top_n, 5)),
                api_key=api_key,
                base_url=base_url,
                model=model,
                final_prompt_file=final_prompt_file,
            )
            llm_used = True
            llm_call_count = len(chunk_results) + 1
        except Exception as exc:  # pragma: no cover
            llm_error = str(exc)

    if not markdown_text:
        ranked_records = compute_ranked_records(records)
        top_events = select_top_events(ranked_records, max(3, min(top_n, 5)))
        markdown_text = build_markdown(date_part, records, top_events, ranked_records)

    markdown_path.write_text(markdown_text, encoding="utf-8")

    pdf_ok, message = generate_pdf(markdown_text, pdf_path)
    if not pdf_ok and pdf_path.exists():
        pdf_path.unlink()

    print("日报生成完成：")
    print(f"- 输入文件: {input_path}")
    print(f"- Markdown: {markdown_path}")
    if chunk_analysis_path.exists():
        print(f"- 分片分析: {chunk_analysis_path}")
    if pdf_ok:
        print(f"- PDF: {pdf_path}")
    else:
        print(f"- PDF: 未生成 ({message})")
    if llm_used:
        print(f"- 日报生成方式: LLM ({model})")
        print(f"- LLM 调用次数: {llm_call_count}")
        print(f"- 分片大小: {chunk_size}")
    else:
        if llm_error:
            print(f"- 日报生成方式: 规则版回退（LLM 调用失败: {llm_error}）")
        else:
            print("- 日报生成方式: 规则版")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
