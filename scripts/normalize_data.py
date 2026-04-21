#!/usr/bin/env python3
"""
清洗并标准化原始新闻 JSONL，输出为后续结构化抽取使用的 normalized JSONL。
"""

from __future__ import annotations

import argparse
import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit


GENERIC_CONTENT_PATTERNS = [
    r"^点击查看原文[>》]?$",
    r"^查看原文[>》]?$",
    r"^Read more\.?$",
    r"^Read the full article\.?$",
]

DEFAULT_ENV_FILE = ".env.normalize"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            raw = line.strip()
            if not raw:
                continue
            items.append(json.loads(raw))
    return items


def dump_jsonl(path: Path, items: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")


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


def today_raw_file(data_dir: Path) -> Path:
    today_part = datetime.now().strftime("%Y%m%d")
    return data_dir / f"{today_part}_data.jsonl"


def latest_raw_file(data_dir: Path) -> Path:
    candidates = sorted(data_dir.glob("*_data.jsonl"))
    if not candidates:
        raise FileNotFoundError(f"未找到原始数据文件: {data_dir}/*_data.jsonl")
    return candidates[-1]


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip()


def canonicalize_url(url: str) -> str:
    parts = urlsplit((url or "").strip())
    return urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))


def is_generic_content(text: str) -> bool:
    cleaned = normalize_whitespace(text)
    if not cleaned:
        return True
    for pattern in GENERIC_CONTENT_PATTERNS:
        if re.match(pattern, cleaned, flags=re.I):
            return True
    return False


def normalize_tags(tags: list[Any]) -> list[str]:
    normalized = []
    seen = set()
    for tag in tags or []:
        value = normalize_whitespace(str(tag))
        if not value:
            continue
        key = value.lower()
        if key in seen:
            continue
        seen.add(key)
        normalized.append(value)
    return normalized


def title_key(title: str) -> str:
    lowered = normalize_whitespace(title).lower()
    lowered = re.sub(r"[^\w\u4e00-\u9fff]+", "", lowered)
    return lowered


def source_weight(source_type: str) -> int:
    weights = {
        "official": 4,
        "media": 3,
        "aggregator": 2,
        "social": 1,
    }
    return weights.get(source_type, 0)


def choose_better_item(existing: dict[str, Any], current: dict[str, Any]) -> dict[str, Any]:
    existing_len = len(existing.get("content_clean", ""))
    current_len = len(current.get("content_clean", ""))
    if current_len != existing_len:
        return current if current_len > existing_len else existing

    existing_weight = source_weight(existing.get("source_type", ""))
    current_weight = source_weight(current.get("source_type", ""))
    if current_weight != existing_weight:
        return current if current_weight > existing_weight else existing

    return current if current.get("published_at", "") > existing.get("published_at", "") else existing


def normalize_record(item: dict[str, Any]) -> dict[str, Any]:
    title = normalize_whitespace(item.get("title", ""))
    content = normalize_whitespace(item.get("content", ""))
    content_clean = title if is_generic_content(content) else content
    normalized = {
        "news_id": item.get("id", ""),
        "title": title,
        "content_clean": content_clean,
        "source": item.get("source", ""),
        "source_key": item.get("source_key", ""),
        "source_type": item.get("source_type", ""),
        "url": canonicalize_url(item.get("url", "")),
        "published_at": item.get("published_at", ""),
        "language": item.get("language", ""),
        "collected_at": item.get("collected_at", ""),
        "author": normalize_whitespace(item.get("author", "")),
        "tags": normalize_tags(item.get("tags", [])),
        "ai_relevance_score": int(item.get("ai_relevance_score", 0) or 0),
        "ai_relevance_keywords": normalize_tags(item.get("ai_relevance_keywords", [])),
        "is_ai_related": bool(item.get("is_ai_related", False)),
        "dedupe_key": canonicalize_url(item.get("url", "")) or title_key(title),
        "title_key": title_key(title),
    }
    normalized["content_length"] = len(content_clean)
    return normalized


def dedupe_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_url: dict[str, dict[str, Any]] = {}
    title_fallback: dict[str, dict[str, Any]] = {}

    for item in items:
        dedupe_key = item["dedupe_key"]
        title_norm = item["title_key"]

        if dedupe_key and dedupe_key in by_url:
            by_url[dedupe_key] = choose_better_item(by_url[dedupe_key], item)
            continue
        if dedupe_key:
            by_url[dedupe_key] = item
            continue

        if title_norm in title_fallback:
            title_fallback[title_norm] = choose_better_item(title_fallback[title_norm], item)
        else:
            title_fallback[title_norm] = item

    merged = list(by_url.values()) + list(title_fallback.values())
    merged.sort(key=lambda x: (x.get("published_at", ""), x.get("news_id", "")), reverse=True)
    return merged


def summarize(items_before: int, items_after: int, output: Path) -> None:
    print("标准化完成：")
    print(f"- 原始条数: {items_before}")
    print(f"- 去重后条数: {items_after}")
    print(f"- 输出文件: {output}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="清洗并标准化原始新闻数据")
    parser.add_argument("--input", type=Path, default=None, help="输入 JSONL 文件")
    parser.add_argument("--output", type=Path, default=None, help="输出 normalized JSONL 文件")
    parser.add_argument("--env-file", type=Path, default=Path(DEFAULT_ENV_FILE), help="标准化配置文件路径")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    file_env = load_env_file(args.env_file)
    data_dir = Path("data/raw")
    default_input_path = today_raw_file(data_dir)
    input_path = Path(resolve_setting(args.input, "NORMALIZE_INPUT_FILE", file_env, default_input_path))
    if not input_path.exists():
        if args.input is None and "NORMALIZE_INPUT_FILE" not in os.environ and not file_env.get("NORMALIZE_INPUT_FILE"):
            raise FileNotFoundError(f"未找到今日原始数据文件: {input_path}")
        raise FileNotFoundError(f"未找到配置的原始数据文件: {input_path}")
    date_match = re.search(r"(\d{8})_data\.jsonl$", input_path.name)
    date_part = date_match.group(1) if date_match else datetime.now().strftime("%Y%m%d")
    default_output_path = Path(f"data/normalized/{date_part}_normalized.jsonl")
    output_path = Path(resolve_setting(args.output, "NORMALIZE_OUTPUT_FILE", file_env, default_output_path))

    raw_items = load_jsonl(input_path)
    normalized_items = [normalize_record(item) for item in raw_items if item.get("title")]
    deduped_items = dedupe_items(normalized_items)
    dump_jsonl(output_path, deduped_items)
    summarize(len(raw_items), len(deduped_items), output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
