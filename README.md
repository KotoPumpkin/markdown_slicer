# Markdown Slicer

OCR 提取的原始 Markdown 解析、清洗、语义聚合，并最终切分为带 YAML 元数据的 RAG 入库 Chunk。

## 功能概述

将 PDF 转 Markdown 后的原始文本，经过以下管道处理：

1. **解析 (Parsing)** — 识别块元数据、标题行、页面分隔符、表格边界、图片行等
2. **清洗 (Cleaning)** — 丢弃页眉/页脚/脚注，过滤无效图片，移除 TableStart/TableEnd 标记
3. **合并跨页 (Merge)** — 跨页的连续表格/文本 block 自动合并
4. **语义聚合 (Aggregation)** — 以标题为锚点将 Block 聚合到 Section 中
5. **切分 (Chunking)** — 按最大字数滚动切分，遵循**禁止截断**原则（只在完整 Block 之间切分）
6. **输出** — 每个输出 `.md` 文件包含多个 Chunk，每个 Chunk 带有 **YAML Front Matter** 元数据

## 目录结构

```
markdown_input/      # 输入：PDF 子文件夹，每个含 result.md
markdown_output/     # 输出：每个 PDF 对应一个 .md 文件
markdown_pipeline.py # 主程序
debug_parse.py       # 调试解析脚本
```

## 使用方式

### 批量处理整个目录

```bash
python markdown_pipeline.py
```

### 处理单个文件

```bash
python markdown_pipeline.py --file "报告示例__xxx/result.md"
```

### 自定义参数

```bash
python markdown_pipeline.py -i ./markdown_input -o ./markdown_output -m 800
```

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `-i` / `--input-dir` | 输入目录 | `./markdown_input` |
| `-o` / `--output-dir` | 输出目录 | `./markdown_output` |
| `-m` / `--max-chunk-size` | 最大 Chunk 字数 | `800` |
| `-f` / `--file` | 处理单个文件路径 | — |

## 输出格式

每个 Chunk 包含 YAML Front Matter 元数据和 Markdown 内容，由 `---` 分隔：

```yaml
---
chunk_id: chunk_1
parent_sections:
  - "1.1 智慧社区内涵"
  - "1.1.1 概念界定"
has_table: false
has_image: false
images: []
source_blocks:
  - page: 5
    block_id: 12
    label: text
    bbox: [100, 200, 500, 300]
---
## 1.1.1 概念界定

智慧社区是指...
```

## 数据模型

| 模型 | 说明 |
|------|------|
| `Block` | 物理块，对应 OCR 输出的一个区域 |
| `Section` | 语义段落，以一个标题为锚点 |
| `Chunk` | 最终输出的切分单元，含 YAML 元数据 |

## 依赖

- Python 3.10+
- 标准库：`os`, `re`, `json`, `math`, `dataclasses`, `typing`
