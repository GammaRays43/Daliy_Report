# AI Daily Report

这是一个面向 AI 行业资讯的日报生成项目。项目会按顺序完成 `数据采集 -> 数据标准化 -> 结构化抽取 -> 日报生成`，最终产出可阅读的 Markdown/PDF 日报。

## 配置文件说明

项目按阶段使用 4 个本地配置文件：

- `.env.collect`：数据采集阶段配置
- `.env.normalize`：标准化阶段配置
- `.env.extract`：结构化抽取阶段配置
- `.env.report`：日报生成阶段配置

下面给出可选配置示例：

```env
# .env.collect
TOTAL_COUNT=40
OUTPUT_DIR=data/raw
FETCH_OVERSAMPLE=3
AI_THRESHOLD=2
SOURCE_RATE_MIT_TECHNOLOGY_REVIEW=0.125
SOURCE_RATE_QBITAI=0.125
SOURCE_RATE_GOOGLE_NEWS=0.125
SOURCE_RATE_OPENAI_BLOG=0.125
SOURCE_RATE_TECHCRUNCH_AI=0.125
SOURCE_RATE_GOOGLE_BLOG_AI=0.125
SOURCE_RATE_HUGGING_FACE_BLOG=0.125
SOURCE_RATE_INFOQ_AI=0.125
```

```env
# .env.normalize
# 不填时默认读取 data/raw/今天日期_data.jsonl
NORMALIZE_INPUT_FILE=

# 不填时默认输出到 data/normalized/对应日期_normalized.jsonl
NORMALIZE_OUTPUT_FILE=
```

```env
# .env.extract
# 不填时默认读取 data/normalized/今天日期_normalized.jsonl
EXTRACT_INPUT_FILE=

# 不填时默认输出到 data/structured/对应日期_structured.jsonl
EXTRACT_OUTPUT_FILE=
```

```env
# .env.report
DEEPSEEK_API_KEY=your_api_key_here
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-chat
REPORT_OUTPUT_DIR=outputs/report

# 不填时默认读取 data/structured/今天日期_structured.jsonl
REPORT_INPUT_FILE=

REPORT_CHUNK_SIZE=20
REPORT_CHUNK_PROMPT_FILE=prompts/report_chunk_analysis_prompt.json
REPORT_FINAL_PROMPT_FILE=prompts/report_final_generation_prompt.json
REPORT_TOP_N=5
```

## 运行方式

直接运行统一入口：

```bash
python3 run.py
```

等价于依次执行：

```bash
python3 scripts/collect_data.py
python3 scripts/normalize_data.py
python3 scripts/extract_schema.py
python3 scripts/analyze_news.py
```

## 数据源说明

项目当前主要接入 MIT Technology Review、量子位、Google News、OpenAI Blog、TechCrunch AI、Google Blog AI、Hugging Face Blog、InfoQ AI 等来源，覆盖官方博客、科技媒体和聚合平台三类渠道。选择这些数据源的原因是它们兼顾了可信度、覆盖面和接入稳定性：官方博客适合获得模型发布和产品更新等一手信息，科技媒体适合补充行业背景、投融资和工程实践，聚合平台适合补充跨站热点覆盖。数据特点上，官方源更稳定但偏单点视角，媒体源更丰富但叙事差异大，聚合源覆盖广但需要后续过滤与标准化，因此项目采用多源组合来降低单一来源偏差。

## 系统设计思路

系统整体采用分层流水线设计，核心结构是 `collect_data.py -> normalize_data.py -> extract_schema.py -> analyze_news.py`。关键决策有两个：第一，结构化抽取阶段坚持使用规则而不是直接依赖 LLM，因为这一层更强调稳定性、可复现性和可解释性；第二，日报生成阶段采用“两阶段 LLM”方案，先按分片对结构化新闻做中间分析，再汇总生成最终日报，从而兼顾上下文容量、热点排序能力和结果可控性。整个设计强调的是完整链路而不是单次模型调用，保证即使模型阶段异常，上游数据处理仍然可独立运行。

## AI 使用方式

项目只在日报阶段使用 LLM，且模型职责被限制在“分片分析 + 最终写作”两层，而不参与原始数据清洗和结构化抽取。Prompt 设计上，第一阶段 Prompt 要求模型返回严格 JSON，并给每个候选热点输出 `hot_score`、`reason` 和 `score_breakdown`，这样后续可以基于模型评分做热点排序；第二阶段 Prompt 则消费分片分析结果和热点候选列表，生成最终 Markdown 日报。错误处理上，如果没有配置 API Key、模型请求失败或返回结果无法解析，脚本会回退到规则版日报生成逻辑，避免整个流程被单点依赖卡住。

## 核心流程说明

完整流程从原始新闻开始：首先采集脚本从多个来源抓取 AI 相关新闻，输出到 `data/raw/`；然后标准化脚本清洗文本、标准化 URL、去重并产出 `data/normalized/`；接着结构化抽取脚本基于规则识别事件类型、主题、实体、数字短句和风险/机会信号，输出到 `data/structured/`；最后日报脚本按分片把结构化新闻送入模型进行中间分析，再基于热点排序与分片结果汇总生成 `outputs/report/` 下的 Markdown 和 PDF 日报。整个项目因此形成了一条从原始数据到最终报告的闭环处理链路。
