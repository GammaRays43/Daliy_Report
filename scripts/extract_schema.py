#!/usr/bin/env python3
"""
对 normalized JSONL 做结构化抽取，输出符合日报 Schema 的 structured JSONL。

当前版本默认采用规则抽取，确保离线可运行。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


EVENT_TYPE_RULES = [
    ("funding", [r"融资", r"raises?\b", r"funding", r"investment", r"invests?\b", r"估值"]),
    ("policy", [r"法案", r"监管", r"政策", r"government", r"white house", r"eu ai act", r"合规"]),
    ("security", [r"漏洞", r"blacklist", r"攻击", r"prompt injection", r"cyber", r"安全", r"risk"]),
    ("partnership", [r"合作", r"partnership", r"collaboration", r"join forces", r"integrat"]),
    ("model_release", [r"模型", r"发布", r"introducing", r"launch", r"推出", r"reasoning model", r"\bGPT[-\w.]*\b", r"\bClaude\b", r"\bGemini\b"]),
    ("product_update", [r"app", r"sdk", r"api", r"platform", r"产品", r"tool", r"工具", r"功能"]),
    ("research", [r"research", r"paper", r"study", r"benchmark", r"report", r"论文", r"研究"]),
]

TOPIC_RULES = [
    ("agent", [r"agent", r"智能体", r"agentic"]),
    ("reasoning_model", [r"reasoning", r"推理"]),
    ("multimodal", [r"multimodal", r"多模态", r"image generation", r"视频", r"视觉"]),
    ("embodied_ai", [r"具身智能", r"robot", r"robotics", r"机器狗"]),
    ("ai_infrastructure", [r"chip", r"算力", r"gpu", r"cpu", r"cloud", r"数据中心", r"compute"]),
    ("ai_application", [r"enterprise", r"workflow", r"office", r"search", r"customer", r"productivity", r"应用"]),
    ("ai_policy", [r"policy", r"regulation", r"governance", r"隐私", r"版权", r"监管"]),
    ("ai_security", [r"security", r"prompt injection", r"cyber", r"blacklist", r"漏洞", r"安全"]),
    ("ai_capital", [r"funding", r"融资", r"investment", r"valuation", r"ipo", r"上市"]),
]

COMPANY_PATTERNS = {
    "OpenAI": [r"\bOpenAI\b", r"ChatGPT", r"Codex"],
    "Anthropic": [r"\bAnthropic\b", r"\bClaude\b", r"Mythos"],
    "Google": [r"\bGoogle\b", r"\bGemini\b", r"Google Blog"],
    "Meta": [r"\bMeta\b", r"Llama"],
    "Microsoft": [r"\bMicrosoft\b", r"Copilot"],
    "NVIDIA": [r"\bNVIDIA\b", r"英伟达", r"黄仁勋"],
    "Intel": [r"\bIntel\b", r"英特尔"],
    "Alibaba": [r"阿里", r"Alibaba", r"Wan2\.7"],
    "Hugging Face": [r"Hugging Face"],
    "TechCrunch": [r"TechCrunch"],
    "InfoQ": [r"InfoQ"],
    "量子位": [r"量子位"],
}

PRODUCT_PATTERNS = [
    r"\bGPT[-\w.]*\b",
    r"\bClaude\b(?:\s*[A-Z][\w-]*)?",
    r"\bGemini\b(?:\s*[A-Z][\w-]*)?",
    r"\bCodex\b(?:\s*[A-Z][\w-]*)?",
    r"\bChatGPT\b(?:\s*[A-Z][\w-]*)?",
    r"\bCopilot\b",
    r"\bAgents SDK\b",
    r"\bAPI\b",
    r"\bSDK\b",
    r"\bMythos\b",
    r"\bWan2\.7-Image\b",
    r"\bSudo R1\b",
]

PERSON_PATTERNS = [
    r"Sam Altman",
    r"Elon Musk",
    r"Jensen Huang",
    r"黄仁勋",
    r"李飞飞",
]

REGION_PATTERNS = {
    "US": [r"\bUS\b", r"United States", r"White House", r"美国"],
    "China": [r"China", r"中国"],
    "EU": [r"\bEU\b", r"Europe", r"欧洲"],
    "Japan": [r"Japan", r"日本"],
}

SOURCE_WEIGHTS = {
    "official": 1.0,
    "media": 0.8,
    "aggregator": 0.6,
    "social": 0.5,
}

DEFAULT_ENV_FILE = ".env.extract"


@dataclass
class StructuredRecord:
    news_id: str
    title: str
    source: str
    source_type: str
    published_at: str
    language: str
    main_topic: str
    subtopics: list[str]
    event_type: str
    companies: list[str]
    products_models: list[str]
    persons: list[str]
    regions: list[str]
    mention_array: list[str]
    summary_structured: str
    key_facts: list[str]
    impact_scope: str
    sentiment: str
    risk_signal: str
    opportunity_signal: str
    importance_score: int
    confidence: float
    evidence: list[str]
    meta: dict[str, Any] = field(default_factory=dict)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            raw = line.strip()
            if raw:
                items.append(json.loads(raw))
    return items


def dump_jsonl(path: Path, records: list[StructuredRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")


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
    env_value = os.environ.get(env_key)
    if env_value not in {None, ""}:
        return env_value
    file_value = file_env.get(env_key)
    if file_value not in {None, ""}:
        return file_value
    return default


def today_normalized_file(data_dir: Path) -> Path:
    today_part = datetime.now().strftime("%Y%m%d")
    return data_dir / f"{today_part}_normalized.jsonl"


def latest_normalized_file(processed_dir: Path) -> Path:
    candidates = sorted(processed_dir.glob("*_normalized.jsonl"))
    if not candidates:
        raise FileNotFoundError(f"未找到标准化文件: {processed_dir}/*_normalized.jsonl")
    return candidates[-1]


def split_sentences(text: str) -> list[str]:
    chunks = re.split(r"(?<=[。！？.!?])\s+|\u2026|\.\.\.", text or "")
    return [chunk.strip(" -") for chunk in chunks if chunk.strip(" -")]


def split_clauses(text: str) -> list[str]:
    chunks = re.split(r"[；;，,：:]\s*", text or "")
    return [chunk.strip(" -") for chunk in chunks if chunk.strip(" -")]


def unique_keep_order(items: list[str]) -> list[str]:
    seen = set()
    results = []
    for item in items:
        key = item.lower()
        if key in seen:
            continue
        seen.add(key)
        results.append(item)
    return results


def first_match(label_rules: list[tuple[str, list[str]]], text: str, default: str) -> str:
    lowered = text.lower()
    for label, patterns in label_rules:
        if any(re.search(pattern, lowered, flags=re.I) for pattern in patterns):
            return label
    return default


def matched_labels(label_rules: list[tuple[str, list[str]]], text: str) -> list[str]:
    lowered = text.lower()
    labels = []
    for label, patterns in label_rules:
        if any(re.search(pattern, lowered, flags=re.I) for pattern in patterns):
            labels.append(label)
    return labels


def extract_companies(text: str) -> list[str]:
    companies = []
    for name, patterns in COMPANY_PATTERNS.items():
        if any(re.search(pattern, text, flags=re.I) for pattern in patterns):
            companies.append(name)
    return unique_keep_order(companies)


def extract_products(text: str) -> list[str]:
    matches = []
    for pattern in PRODUCT_PATTERNS:
        matches.extend(re.findall(pattern, text, flags=re.I))
    cleaned = [re.sub(r"\s+", " ", m).strip() for m in matches if str(m).strip()]
    return unique_keep_order(cleaned)[:8]


def extract_persons(text: str) -> list[str]:
    results = []
    for pattern in PERSON_PATTERNS:
        results.extend(re.findall(pattern, text, flags=re.I))
    return unique_keep_order([r.strip() for r in results])[:5]


def extract_regions(text: str) -> list[str]:
    regions = []
    for region, patterns in REGION_PATTERNS.items():
        if any(re.search(pattern, text, flags=re.I) for pattern in patterns):
            regions.append(region)
    return regions


def extract_numeric_mentions(item: dict[str, Any], limit: int = 32) -> list[str]:
    mentions: list[str] = []
    candidates = [item.get("title", ""), item.get("content_clean", "")]
    for text in candidates:
        for sentence in split_sentences(text):
            if not re.search(r"\d", sentence):
                continue
            clauses = split_clauses(sentence)
            matched_clauses = [clause for clause in clauses if re.search(r"\d", clause)]
            if matched_clauses:
                mentions.extend(matched_clauses)
            else:
                mentions.append(sentence)
            if len(mentions) >= limit:
                return unique_keep_order(mentions)[:limit]
    return unique_keep_order(mentions)[:limit]


def build_summary(item: dict[str, Any], event_type: str, main_topic: str, companies: list[str]) -> str:
    actor = ", ".join(companies[:2]) if companies else item.get("source", "")
    base = item.get("content_clean", "") or item.get("title", "")
    first_sentence = split_sentences(base)[0] if split_sentences(base) else item.get("title", "")
    return f"{actor} 的这条新闻主要属于 {event_type}，核心主题是 {main_topic}。{first_sentence}"


def build_key_facts(item: dict[str, Any], event_type: str, companies: list[str], products: list[str]) -> list[str]:
    facts = []
    facts.append(f"事件类型判断为 {event_type}")
    if companies:
        facts.append(f"涉及公司: {', '.join(companies[:3])}")
    if products:
        facts.append(f"涉及产品或模型: {', '.join(products[:3])}")
    content = item.get("content_clean", "")
    for sentence in split_sentences(content)[:2]:
        if sentence and sentence not in facts:
            facts.append(sentence)
    return unique_keep_order(facts)[:4]


def infer_impact_scope(event_type: str, subtopics: list[str]) -> str:
    if event_type in {"policy", "security"}:
        return "policy" if event_type == "policy" else "technology"
    if event_type == "funding":
        return "business"
    if "ai_application" in subtopics:
        return "business"
    if "ai_capital" in subtopics:
        return "business"
    return "technology"


def infer_sentiment(text: str) -> str:
    lowered = text.lower()
    negative_patterns = [r"blacklist", r"漏洞", r"风险", r"controvers", r"critic", r"安全", r"攻击"]
    positive_patterns = [r"launch", r"introducing", r"发布", r"推出", r"融资", r"合作", r"增长", r"加持"]
    neg = any(re.search(p, lowered, flags=re.I) for p in negative_patterns)
    pos = any(re.search(p, lowered, flags=re.I) for p in positive_patterns)
    if neg and pos:
        return "mixed"
    if neg:
        return "negative"
    if pos:
        return "positive"
    return "neutral"


def infer_risk_signal(text: str, event_type: str) -> str:
    if event_type == "security":
        return "事件涉及安全、攻击面或系统滥用风险，需持续跟踪。"
    if event_type == "policy":
        return "事件涉及政策和治理变化，可能影响产品合规与市场推进。"
    if re.search(r"blacklist|漏洞|争议|监管|prompt injection|安全", text, flags=re.I):
        return "文本出现风险相关信号，建议在日报中列为重点观察对象。"
    return ""


def infer_opportunity_signal(text: str, event_type: str) -> str:
    if event_type in {"model_release", "product_update", "partnership", "funding"}:
        return "该事件可能带来新的产品落地、生态合作或商业化机会。"
    if re.search(r"企业|workflow|platform|生态|合作|融资|launch|发布", text, flags=re.I):
        return "该事件具备潜在市场机会，适合纳入机会观察列表。"
    return ""


def build_evidence(item: dict[str, Any], companies: list[str], products: list[str], event_type: str) -> list[str]:
    candidates = [item.get("title", ""), item.get("content_clean", "")]
    evidence = []
    keywords = companies[:2] + products[:2] + [event_type]
    for text in candidates:
        for sentence in split_sentences(text):
            if any(keyword and keyword.lower() in sentence.lower() for keyword in keywords):
                evidence.append(sentence)
            if len(evidence) >= 3:
                return unique_keep_order(evidence)
    return unique_keep_order(evidence or [item.get("title", "")])[:3]


def compute_importance(item: dict[str, Any], event_type: str, companies: list[str]) -> int:
    score = 1.0
    score += min(float(item.get("ai_relevance_score", 0)) / 2.5, 2.0)
    score += SOURCE_WEIGHTS.get(item.get("source_type", ""), 0.5)
    if event_type in {"model_release", "funding", "policy", "security"}:
        score += 0.8
    if any(company in {"OpenAI", "Anthropic", "Google", "Microsoft", "NVIDIA"} for company in companies):
        score += 0.7
    return max(1, min(5, math.ceil(score)))


def compute_confidence(item: dict[str, Any], companies: list[str], event_type: str, subtopics: list[str]) -> float:
    score = 0.45
    if len(item.get("content_clean", "")) > 50:
        score += 0.15
    if companies:
        score += 0.15
    if event_type != "market":
        score += 0.1
    if subtopics:
        score += 0.05
    if item.get("source_type") == "official":
        score += 0.1
    return round(min(score, 0.95), 2)


def transform(item: dict[str, Any]) -> StructuredRecord:
    text = " ".join(
        [
            item.get("title", ""),
            item.get("content_clean", ""),
            " ".join(item.get("tags", [])),
            item.get("author", ""),
        ]
    )
    event_type = first_match(EVENT_TYPE_RULES, text, "market")
    subtopics = matched_labels(TOPIC_RULES, text)
    main_topic = subtopics[0] if subtopics else event_type
    companies = extract_companies(text)
    products = extract_products(text)
    persons = extract_persons(text)
    regions = extract_regions(text)
    mention_array = extract_numeric_mentions(item)
    summary_structured = build_summary(item, event_type, main_topic, companies)
    key_facts = build_key_facts(item, event_type, companies, products)
    impact_scope = infer_impact_scope(event_type, subtopics)
    sentiment = infer_sentiment(text)
    risk_signal = infer_risk_signal(text, event_type)
    opportunity_signal = infer_opportunity_signal(text, event_type)
    importance_score = compute_importance(item, event_type, companies)
    confidence = compute_confidence(item, companies, event_type, subtopics)
    evidence = build_evidence(item, companies, products, event_type)

    return StructuredRecord(
        news_id=item.get("news_id", ""),
        title=item.get("title", ""),
        source=item.get("source", ""),
        source_type=item.get("source_type", ""),
        published_at=item.get("published_at", ""),
        language=item.get("language", ""),
        main_topic=main_topic,
        subtopics=subtopics,
        event_type=event_type,
        companies=companies,
        products_models=products,
        persons=persons,
        regions=regions,
        mention_array=mention_array,
        summary_structured=summary_structured,
        key_facts=key_facts,
        impact_scope=impact_scope,
        sentiment=sentiment,
        risk_signal=risk_signal,
        opportunity_signal=opportunity_signal,
        importance_score=importance_score,
        confidence=confidence,
        evidence=evidence,
        meta={
            "source_key": item.get("source_key", ""),
            "author": item.get("author", ""),
            "tags": item.get("tags", []),
            "ai_relevance_score": item.get("ai_relevance_score", 0),
            "extracted_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
            "mode": "heuristic",
        },
    )


def summarize(records: list[StructuredRecord], output_path: Path) -> None:
    event_stats: dict[str, int] = {}
    for record in records:
        event_stats[record.event_type] = event_stats.get(record.event_type, 0) + 1
    print("结构化抽取完成：")
    print(f"- 输出条数: {len(records)}")
    print(f"- 输出文件: {output_path}")
    print(f"- 事件类型分布: {event_stats}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="将标准化新闻抽取为结构化 Schema")
    parser.add_argument("--input", type=Path, default=None, help="输入 normalized JSONL 文件")
    parser.add_argument("--output", type=Path, default=None, help="输出 structured JSONL 文件")
    parser.add_argument("--env-file", type=Path, default=Path(DEFAULT_ENV_FILE), help="结构化抽取配置文件路径")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    file_env = load_env_file(args.env_file)
    normalized_dir = Path("data/normalized")
    default_input_path = today_normalized_file(normalized_dir)
    input_path = Path(resolve_setting(args.input, "EXTRACT_INPUT_FILE", file_env, default_input_path))
    if not input_path.exists():
        if args.input is None and "EXTRACT_INPUT_FILE" not in os.environ and not file_env.get("EXTRACT_INPUT_FILE"):
            raise FileNotFoundError(f"未找到今日标准化文件: {input_path}")
        raise FileNotFoundError(f"未找到配置的标准化文件: {input_path}")
    date_match = re.search(r"(\d{8})_normalized\.jsonl$", input_path.name)
    date_part = date_match.group(1) if date_match else datetime.now().strftime("%Y%m%d")
    default_output_path = Path(f"data/structured/{date_part}_structured.jsonl")
    output_path = Path(resolve_setting(args.output, "EXTRACT_OUTPUT_FILE", file_env, default_output_path))

    items = load_jsonl(input_path)
    records = [transform(item) for item in items]
    dump_jsonl(output_path, records)
    summarize(records, output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
