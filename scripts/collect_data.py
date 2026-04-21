#!/usr/bin/env python3
"""
抓取多来源 AI 相关新闻，并输出为按日期命名的 JSONL 文件。

配置优先级：
1. 命令行参数
2. 当前 shell 环境变量
3. .env.local
4. 脚本默认值
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from html import unescape
from pathlib import Path
from typing import Callable
from urllib.parse import quote_plus, urlsplit, urlunsplit

import requests


REQUEST_TIMEOUT = 20
USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/135.0 Safari/537.36"
)
DEFAULT_TOTAL_COUNT = 40
DEFAULT_FETCH_OVERSAMPLE = 3
DEFAULT_AI_THRESHOLD = 2
DEFAULT_ENV_FILE = ".env.collect"


@dataclass
class NewsItem:
    id: str
    title: str
    content: str
    source: str
    source_key: str
    source_type: str
    url: str
    published_at: str
    language: str
    collected_at: str
    author: str = ""
    tags: list[str] = field(default_factory=list)
    ai_relevance_score: int = 0
    ai_relevance_keywords: list[str] = field(default_factory=list)
    is_ai_related: bool = False


@dataclass(frozen=True)
class SourceSpec:
    key: str
    name: str
    source_type: str
    language: str
    rate_env: str
    default_rate: float
    ai_hint_score: int
    fetcher: Callable[["SourceSpec", int], list[NewsItem]]


AI_RULES: list[tuple[str, str, int]] = [
    ("人工智能", r"人工智能", 3),
    ("生成式AI", r"生成式\s*AI|AIGC|GenAI", 3),
    ("大模型", r"大模型|foundation model|frontier model", 3),
    ("LLM", r"\bLLM\b|large language model", 3),
    ("GPT", r"\bGPT[-\w.]*\b", 3),
    ("ChatGPT", r"\bChatGPT\b", 3),
    ("OpenAI", r"\bOpenAI\b", 3),
    ("Anthropic", r"\bAnthropic\b", 3),
    ("Claude", r"\bClaude\b", 3),
    ("Gemini", r"\bGemini\b", 3),
    ("Copilot", r"\bCopilot\b", 2),
    ("智能体", r"智能体|agentic|\bagent\b|Agents SDK", 3),
    ("机器学习", r"机器学习|machine learning", 2),
    ("深度学习", r"深度学习|deep learning", 2),
    ("多模态", r"多模态|multimodal", 2),
    ("推理模型", r"推理模型|reasoning model", 2),
    ("具身智能", r"具身智能|embodied AI|robotics", 2),
    ("AI", r"(?<![A-Za-z])AI(?![A-Za-z])|artificial intelligence", 1),
]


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


def now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def today_stamp() -> str:
    return datetime.now().strftime("%Y%m%d")


def strip_html(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"<script[\s\S]*?</script>", " ", text, flags=re.I)
    text = re.sub(r"<style[\s\S]*?</style>", " ", text, flags=re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    text = unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def normalize_datetime(value: str) -> str:
    if not value:
        return ""
    try:
        dt = parsedate_to_datetime(value)
    except (TypeError, ValueError, IndexError):
        try:
            dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return value
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).replace(microsecond=0).isoformat()


def canonicalize_url(url: str) -> str:
    if not url:
        return ""
    parts = urlsplit(url.strip())
    return urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))


def make_item(
    *,
    source: SourceSpec,
    title: str,
    content: str,
    url: str,
    published_at: str,
    author: str = "",
    tags: list[str] | None = None,
) -> NewsItem:
    return NewsItem(
        id="",
        title=title.strip(),
        content=content.strip(),
        source=source.name,
        source_key=source.key,
        source_type=source.source_type,
        url=canonicalize_url(url),
        published_at=normalize_datetime(published_at),
        language=source.language,
        collected_at=now_iso(),
        author=author.strip(),
        tags=tags or [],
    )


def http_get(url: str, *, params: dict | None = None) -> requests.Response:
    response = requests.get(
        url,
        params=params,
        timeout=REQUEST_TIMEOUT,
        headers={"User-Agent": USER_AGENT},
    )
    response.raise_for_status()
    return response


def parse_rss_items(xml_text: str) -> list[ET.Element]:
    root = ET.fromstring(xml_text)
    return list(root.findall(".//item"))


def get_child_text(item: ET.Element, local_name: str) -> str:
    for child in item:
        if child.tag == local_name or child.tag.endswith(local_name):
            return child.text or ""
    return ""


def get_child_texts(item: ET.Element, local_name: str) -> list[str]:
    values = []
    for child in item:
        if child.tag == local_name or child.tag.endswith(local_name):
            if (child.text or "").strip():
                values.append(child.text.strip())
    return values


def clean_google_news_title(title: str, source_name: str) -> str:
    suffix = f" - {source_name}"
    if source_name and title.endswith(suffix):
        return title[: -len(suffix)].strip()
    return title


def evaluate_ai_relevance(item: NewsItem) -> tuple[int, list[str]]:
    haystack = " ".join(
        [
            item.title,
            item.content,
            " ".join(item.tags),
            item.author,
            item.url,
        ]
    )
    matches: list[str] = []
    score = 0
    for label, pattern, weight in AI_RULES:
        if re.search(pattern, haystack, flags=re.I):
            matches.append(label)
            score += weight
    return score, matches


def assign_ids(source_key: str, items: list[NewsItem]) -> None:
    for index, item in enumerate(items, start=1):
        item.id = f"{source_key}_{index:03d}"


def dedupe(items: list[NewsItem]) -> list[NewsItem]:
    seen: set[tuple[str, str]] = set()
    results: list[NewsItem] = []
    for item in items:
        key = (item.source_key, item.url)
        if key in seen:
            continue
        seen.add(key)
        results.append(item)
    return results


def filter_ai_items(items: list[NewsItem], threshold: int, source: SourceSpec) -> list[NewsItem]:
    selected: list[NewsItem] = []
    for item in items:
        score, keywords = evaluate_ai_relevance(item)
        if source.ai_hint_score > 0:
            score += source.ai_hint_score
            keywords = ["source_hint"] + keywords
        item.ai_relevance_score = score
        item.ai_relevance_keywords = keywords
        item.is_ai_related = score >= threshold
        if item.is_ai_related:
            selected.append(item)
    return selected


def fetch_rss_source(source: SourceSpec, limit: int, rss_url: str) -> list[NewsItem]:
    response = http_get(rss_url)
    results: list[NewsItem] = []
    for item in parse_rss_items(response.text):
        title = strip_html(get_child_text(item, "title"))
        description = strip_html(get_child_text(item, "description"))
        content_encoded = strip_html(get_child_text(item, "encoded"))
        content = content_encoded if len(content_encoded) > len(description) else description
        link = get_child_text(item, "link")
        pub_date = get_child_text(item, "pubDate") or get_child_text(item, "updated") or get_child_text(item, "date")
        author = get_child_text(item, "creator") or get_child_text(item, "author")
        tags = get_child_texts(item, "category")[:6]
        if not title or not link:
            continue
        results.append(
            make_item(
                source=source,
                title=title,
                content=content or title,
                url=link,
                published_at=pub_date,
                author=author,
                tags=tags,
            )
        )
        if len(results) >= limit:
            break
    return results


def fetch_mit_technology_review(source: SourceSpec, limit: int) -> list[NewsItem]:
    response = http_get(
        "https://www.technologyreview.com/wp-json/wp/v2/posts",
        params={
            "search": "artificial intelligence",
            "per_page": min(max(limit, 10), 50),
            "_fields": "date,link,title,excerpt",
        },
    )
    results: list[NewsItem] = []
    for post in response.json():
        title = strip_html(post.get("title", {}).get("rendered", ""))
        content = strip_html(post.get("excerpt", {}).get("rendered", "")) or title
        link = post.get("link", "")
        pub_date = post.get("date", "")
        if not title or not link:
            continue
        results.append(
            make_item(
                source=source,
                title=title,
                content=content,
                url=link,
                published_at=pub_date,
            )
        )
        if len(results) >= limit:
            break
    return results


def fetch_google_news(source: SourceSpec, limit: int) -> list[NewsItem]:
    query = quote_plus('"artificial intelligence" OR "generative AI" OR "large language model" OR OpenAI OR Anthropic')
    url = f"https://news.google.com/rss/search?q={query}%20when:7d&hl=en-US&gl=US&ceid=US:en"
    response = http_get(url)
    results: list[NewsItem] = []
    for item in parse_rss_items(response.text):
        source_name = get_child_text(item, "source") or "Google News"
        raw_title = strip_html(get_child_text(item, "title"))
        title = clean_google_news_title(raw_title, source_name)
        description = strip_html(get_child_text(item, "description"))
        link = get_child_text(item, "link")
        pub_date = get_child_text(item, "pubDate")
        if not title or not link:
            continue
        results.append(
            make_item(
                source=source,
                title=title,
                content=description or title,
                url=link,
                published_at=pub_date,
                author=source_name,
            )
        )
        if len(results) >= limit:
            break
    return results


def fetch_openai(source: SourceSpec, limit: int) -> list[NewsItem]:
    return fetch_rss_source(source, limit, "https://openai.com/news/rss.xml")


def fetch_qbitai(source: SourceSpec, limit: int) -> list[NewsItem]:
    return fetch_rss_source(source, limit, "https://www.qbitai.com/feed")


def fetch_techcrunch(source: SourceSpec, limit: int) -> list[NewsItem]:
    return fetch_rss_source(source, limit, "https://techcrunch.com/category/artificial-intelligence/feed/")


def fetch_google_blog_ai(source: SourceSpec, limit: int) -> list[NewsItem]:
    return fetch_rss_source(source, limit, "https://blog.google/technology/ai/rss/")


def fetch_hugging_face(source: SourceSpec, limit: int) -> list[NewsItem]:
    return fetch_rss_source(source, limit, "https://huggingface.co/blog/feed.xml")


def fetch_infoq_ai(source: SourceSpec, limit: int) -> list[NewsItem]:
    return fetch_rss_source(source, limit, "https://www.infoq.cn/feed/AI")


def build_sources() -> list[SourceSpec]:
    return [
        SourceSpec("mit_technology_review", "MIT Technology Review", "media", "en", "SOURCE_RATE_MIT_TECHNOLOGY_REVIEW", 0.125, 1, fetch_mit_technology_review),
        SourceSpec("qbitai", "量子位", "media", "zh", "SOURCE_RATE_QBITAI", 0.125, 1, fetch_qbitai),
        SourceSpec("google_news", "Google News", "aggregator", "en", "SOURCE_RATE_GOOGLE_NEWS", 0.125, 1, fetch_google_news),
        SourceSpec("openai_blog", "OpenAI Blog", "official", "en", "SOURCE_RATE_OPENAI_BLOG", 0.125, 1, fetch_openai),
        SourceSpec("techcrunch_ai", "TechCrunch AI", "media", "en", "SOURCE_RATE_TECHCRUNCH_AI", 0.125, 1, fetch_techcrunch),
        SourceSpec("google_blog_ai", "Google Blog AI", "official", "en", "SOURCE_RATE_GOOGLE_BLOG_AI", 0.125, 1, fetch_google_blog_ai),
        SourceSpec("hugging_face_blog", "Hugging Face Blog", "official", "en", "SOURCE_RATE_HUGGING_FACE_BLOG", 0.125, 1, fetch_hugging_face),
        SourceSpec("infoq_ai", "InfoQ AI", "media", "zh", "SOURCE_RATE_INFOQ_AI", 0.125, 1, fetch_infoq_ai),
    ]


def get_float_setting(cli_value, env_key: str, file_env: dict[str, str], default: float) -> float:
    return float(resolve_setting(cli_value, env_key, file_env, default))


def get_int_setting(cli_value, env_key: str, file_env: dict[str, str], default: int) -> int:
    return int(resolve_setting(cli_value, env_key, file_env, default))


def calculate_target_counts(total_count: int, sources: list[SourceSpec], file_env: dict[str, str]) -> dict[str, int]:
    targets: dict[str, int] = {}
    for source in sources:
        rate = get_float_setting(None, source.rate_env, file_env, source.default_rate)
        targets[source.key] = max(0, math.ceil(total_count * rate))
    return targets


def ensure_output_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_jsonl(output_file: Path, items: list[NewsItem]) -> None:
    ensure_output_dir(output_file.parent)
    with output_file.open("w", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(asdict(item), ensure_ascii=False) + "\n")


def print_summary(summary: list[tuple[str, int, int, int]]) -> None:
    print("抓取完成：")
    for source_name, target_count, raw_count, final_count in summary:
        print(f"- {source_name}: 目标 {target_count} 条，抓取候选 {raw_count} 条，保留 {final_count} 条")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="抓取 AI 相关新闻原始数据")
    parser.add_argument("--env-file", type=Path, default=Path(DEFAULT_ENV_FILE), help="本地环境配置文件路径")
    parser.add_argument("--total-count", type=int, default=None, help="总抓取目标数")
    parser.add_argument("--output-dir", type=Path, default=None, help="输出目录，默认写入 data/")
    parser.add_argument("--date", type=str, default=None, help="输出文件日期，格式 YYYYMMDD")
    parser.add_argument("--fetch-oversample", type=int, default=None, help="抓取放大倍数，用于过滤前多抓一些")
    parser.add_argument("--ai-threshold", type=int, default=None, help="AI 相关性阈值")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    file_env = load_env_file(args.env_file)
    total_count = get_int_setting(args.total_count, "TOTAL_COUNT", file_env, DEFAULT_TOTAL_COUNT)
    output_dir = Path(resolve_setting(args.output_dir, "OUTPUT_DIR", file_env, "data/raw"))
    date_stamp = str(resolve_setting(args.date, "OUTPUT_DATE", file_env, today_stamp()))
    fetch_oversample = get_int_setting(args.fetch_oversample, "FETCH_OVERSAMPLE", file_env, DEFAULT_FETCH_OVERSAMPLE)
    ai_threshold = get_int_setting(args.ai_threshold, "AI_THRESHOLD", file_env, DEFAULT_AI_THRESHOLD)

    if total_count <= 0:
        print("TOTAL_COUNT 必须大于 0", file=sys.stderr)
        return 2
    if fetch_oversample <= 0:
        print("FETCH_OVERSAMPLE 必须大于 0", file=sys.stderr)
        return 2

    start = time.time()
    sources = build_sources()
    target_counts = calculate_target_counts(total_count, sources, file_env)
    selected_all: list[NewsItem] = []
    summary: list[tuple[str, int, int, int]] = []

    for source in sources:
        target_count = target_counts[source.key]
        if target_count <= 0:
            continue
        fetch_limit = max(target_count * fetch_oversample, target_count + 3)
        try:
            raw_items = source.fetcher(source, fetch_limit)
            filtered_items = filter_ai_items(raw_items, ai_threshold, source)
            final_items = dedupe(filtered_items)[:target_count]
            assign_ids(source.key, final_items)
            selected_all.extend(final_items)
            summary.append((source.name, target_count, len(raw_items), len(final_items)))
            if len(final_items) < target_count:
                print(
                    f"[WARN] {source.name} 目标 {target_count} 条，但过滤后仅保留 {len(final_items)} 条",
                    file=sys.stderr,
                )
        except Exception as exc:  # pragma: no cover
            print(f"[WARN] {source.name} 抓取失败: {exc}", file=sys.stderr)
            summary.append((source.name, target_count, 0, 0))

    selected_all.sort(key=lambda item: (item.published_at, item.collected_at), reverse=True)
    output_file = output_dir / f"{date_stamp}_data.jsonl"
    write_jsonl(output_file, selected_all)
    print_summary(summary)
    print(f"TOTAL_COUNT: {total_count}")
    print(f"实际输出: {len(selected_all)}")
    print(f"输出文件: {output_file}")
    print(f"耗时: {time.time() - start:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
