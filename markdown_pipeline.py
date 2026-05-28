#!/usr/bin/env python3
"""
MarkdownDataPipeline — 从 OCR 提取的原始 Markdown 解析、清洗、语义聚合，
并最终切分为带 YAML 元数据的 RAG 入库 Chunk。

输入:  E:\\markdown_refinery\\markdown_input\\{pdf_subfolder}\\result.md
输出:  E:\\markdown_refinery\\markdown_output\\{pdf_subfolder_name}.md
       (每个 PDF 一个 .md 文件，内部多个 Chunk 由 --- 分隔)
"""

import os
import re
import json
import math
from dataclasses import dataclass, field, asdict
from typing import Optional


# ============================================================
# 1. 数据模型 (Data Models)
# ============================================================

@dataclass
class Block:
    """一个物理块，对应 OCR 输出的一个区域"""
    page: int
    block_id: int
    label: str                # text, table, image, paragraph_title, header, footer, vision_footnote, ...
    bbox: list[int]           # [x1, y1, x2, y2]
    raw_lines: list[str]      # 原始文本行列表
    content: str              # 清洗后的纯内容文本
    image_path: Optional[str] = None  # 仅对图片 block 有效


@dataclass
class Section:
    """一个语义段落，以一个标题为锚点"""
    heading: str                    # 规范化标题，如 "### 1.1.1 概念界定"
    heading_page: int = 0
    heading_bbox: list[int] = field(default_factory=list)
    blocks: list[Block] = field(default_factory=list)
    has_table: bool = False
    has_image: bool = False
    images: list[str] = field(default_factory=list)


@dataclass
class Chunk:
    """切分后的一个 Chunk，包含 YAML 元数据和 Markdown 内容"""
    chunk_id: str
    parent_sections: list[str]
    has_table: bool
    has_image: bool
    images: list[str]
    source_blocks: list[dict]
    markdown_content: str


# ============================================================
# 2. 正则表达式常量
# ============================================================

# 块元数据行:
# ### 文本区域：Page X / Block Y / `label` / bbox `[x1,y1,x2,y2]`
# bbox 前后可能有反引号，也可能没有
BLOCK_META_RE = re.compile(
    r'^###\s+(文本|表格|图片)区域[：:]?\s*'
    r'Page\s*(\d+)\s*/\s*Block\s*(\d+)\s*/\s*'
    r'[`´\u2018\u2019]?\s*([^`´\u2018\u2019/]+?)\s*[`´\u2018\u2019]?\s*/\s*bbox\s*[`´\u2018\u2019]?'
    r'\[(\d+,\s*\d+,\s*\d+,\s*\d+)\][`´\u2018\u2019]?'
)

# 标题行:  ##### 后面跟任意个 # 再跟标题内容
# 例如: ##### ## 标题、##### ### 标题、##### #### 标题
HEADING_LINE_RE = re.compile(r'^#####\s+#+\s+(.+)$')

# 标题引用块: > Page X / Block Y / `paragraph_title` / bbox [...]
TITLE_REF_RE = re.compile(
    r'^>\s*Page\s*(\d+)\s*/\s*Block\s*(\d+)\s*/\s*'
    r'[`´\u2018\u2019]?\s*(?:paragraph_title)\s*[`´\u2018\u2019]?\s*/\s*bbox\s*[`´\u2018\u2019]?'
    r'\[([^\]]+)\][`´\u2018\u2019]?'
)

# 页面分隔
PAGE_SEP_RE = re.compile(r'^##\s+Page\s+(\d+)\s*$')

# 表格边界
TABLE_START_RE = re.compile(r'^\*\*TableStart\*\*\s*$')
TABLE_END_RE = re.compile(r'^\*\*TableEnd\*\*\s*$')

# 图片行: ![描述](路径)
IMAGE_LINE_RE = re.compile(r'^!\[([^\]]*)\]\(([^)]+)\)$')

# 图片文件行: - 图片文件: `path`
IMAGE_FILE_RE = re.compile(r'^-\s*图片文件[：:]\s*`(.+)`\s*$')

# 无效图片关键词列表
INVALID_IMAGE_KEYWORDS = [
    "无实际图表", "未呈现", "未显示任何图表", "空白或缺失",
    "不包含", "无法判断", "图片内容为空白", "图中未显示",
    "仅呈现标题文字", "未提供实际信息", "未展示具体",
]


# ============================================================
# 3. MarkdownDataPipeline 类
# ============================================================

class MarkdownDataPipeline:
    """
    OCR 原始 Markdown 数据管道。

    用法:
        pipeline = MarkdownDataPipeline(max_chunk_size=800)
        chunks = pipeline.process(raw_markdown_text)
        # 或直接处理文件:
        pipeline.process_file("input/result.md", "output/doc_name.md")
        # 或批量处理目录:
        pipeline.process_directory("markdown_input", "markdown_output")
    """

    def __init__(self, max_chunk_size: int = 800):
        self.max_chunk_size = max_chunk_size

    # -------------------------------------------------------
    # 3.1 解析 (Parsing)
    # -------------------------------------------------------

    def _parse_blocks(self, text: str) -> list[Block]:
        """
        将原始 Markdown 文本解析为 Block 列表。
        支持三种标题格式：
          ##### ## X.Y.Z 标题 -> 二级标题 (##)
          ##### ### X.Y.Z 标题 -> 三级标题 (###)    [实际数据中显示为 "##### ### 1.1 xxx"]
          ##### #### X.Y.Z 标题 -> 四级标题 (####)
        """
        lines = text.split('\n')
        blocks: list[Block] = []

        current_page = 0
        i = 0
        n = len(lines)

        while i < n:
            line = lines[i]
            stripped = line.strip()

            if not stripped:
                i += 1
                continue

            # ---- 页面分隔符 ----
            m = PAGE_SEP_RE.match(stripped)
            if m:
                current_page = int(m.group(1))
                i += 1
                continue

            # ---- 标题行: ##### ## / ##### ### / ##### #### X.Y.Z 标题 ----
            m = HEADING_LINE_RE.match(stripped)
            if m:
                heading_text = m.group(1).strip()
                # 查找下一行的引用块 (> Page X ... paragraph_title ...)
                ref_page = current_page
                ref_block = -1
                ref_bbox = []
                if i + 1 < n:
                    next_line = lines[i + 1].strip()
                    ref_m = TITLE_REF_RE.match(next_line)
                    if ref_m:
                        ref_page = int(ref_m.group(1))
                        ref_block = int(ref_m.group(2))
                        ref_bbox_str = ref_m.group(3)
                        ref_bbox = [int(x.strip()) for x in ref_bbox_str.split(',')]
                        i += 1  # skip reference line

                # 规范化标题
                normalized = self._normalize_heading(heading_text)
                block = Block(
                    page=ref_page,
                    block_id=ref_block,
                    label='paragraph_title',
                    bbox=ref_bbox,
                    raw_lines=[line],
                    content=normalized,
                )
                blocks.append(block)
                i += 1
                continue

            # ---- 引用行但前面没有 heading (独立引用行，跳过) ----
            m = TITLE_REF_RE.match(stripped)
            if m:
                i += 1
                continue

            # ---- 块元数据行 ----
            m = BLOCK_META_RE.match(stripped)
            if m:
                area_type = m.group(1)  # 文本/表格/图片
                page_num = int(m.group(2))
                block_id = int(m.group(3))
                label = m.group(4)
                bbox_str = m.group(5)
                bbox = [int(x.strip()) for x in bbox_str.split(',')]

                # 收集该块的所有内容行（直到下一个元数据行、标题行或页面分隔符）
                content_lines = []
                j = i + 1
                while j < n:
                    next_line = lines[j].strip()
                    if not next_line:
                        j += 1
                        continue
                    # 检测结束条件
                    if (BLOCK_META_RE.match(next_line) or
                        PAGE_SEP_RE.match(next_line) or
                        HEADING_LINE_RE.match(next_line) or
                        TITLE_REF_RE.match(next_line)):
                        break
                    content_lines.append(lines[j])
                    j += 1

                raw_content = '\n'.join(content_lines) if content_lines else ''

                # 提取图片路径
                image_path = None
                for cl in content_lines:
                    fm = IMAGE_FILE_RE.match(cl.strip())
                    if fm:
                        image_path = fm.group(1)
                        break

                block = Block(
                    page=page_num,
                    block_id=block_id,
                    label=label,
                    bbox=bbox,
                    raw_lines=[line] + content_lines,
                    content=raw_content,
                    image_path=image_path,
                )
                blocks.append(block)
                i = j
                continue

            i += 1

        return blocks

    # -------------------------------------------------------
    # 3.2 清洗 (Cleaning)
    # -------------------------------------------------------

    def _clean_blocks(self, blocks: list[Block]) -> list[Block]:
        """清洗过滤 Block 列表"""
        cleaned = []
        for block in blocks:
            # 丢弃页眉/页脚/脚注
            if block.label in ('header', 'footer', 'vision_footnote', 'header_image'):
                continue

            # header_image 类型的 label 也丢弃（实际数据中 label 可能是 'header_image'）
            if 'header' in block.label:
                continue

            # 处理图片：检查有效性
            if block.label in ('image', 'figure_title', 'chart', 'figure', 'diagram'):
                # 检查描述中是否包含无效关键词
                alt_text = self._extract_alt_text(block.content)
                if alt_text and any(kw in alt_text for kw in INVALID_IMAGE_KEYWORDS):
                    continue  # 丢弃无效图片
                # 有效图片：保留原样
                cleaned.append(block)
                continue

            # 表格：去掉 TableStart/TableEnd
            if block.label == 'table':
                block.content = self._clean_table_content(block.content)
                cleaned.append(block)
                continue

            # 文本：保留原样
            cleaned.append(block)

        return cleaned

    def _extract_alt_text(self, content: str) -> Optional[str]:
        """从图片行提取 alt 文本"""
        if not content:
            return None
        m = IMAGE_LINE_RE.match(content.strip())
        if m:
            return m.group(1)
        # 也可能在内容中间有图片行
        for line in content.split('\n'):
            m = IMAGE_LINE_RE.match(line.strip())
            if m:
                return m.group(1)
        return None

    def _clean_table_content(self, content: str) -> str:
        """去掉 TableStart 和 TableEnd 标记"""
        if not content:
            return ''
        lines = content.split('\n')
        filtered = []
        for line in lines:
            stripped = line.strip()
            if TABLE_START_RE.match(stripped) or TABLE_END_RE.match(stripped):
                continue
            filtered.append(line)
        return '\n'.join(filtered).strip()

    def _normalize_heading(self, heading: str) -> str:
        """
        规范化标题。
        根据源格式决定目标层级：
          ##### ##  标题  ->  ## 标题  (二级)
          ##### ### 标题  ->  ### 标题 (三级)
          ##### #### 标题 ->  #### 标题 (四级)
        """
        # heading 是 ##### 后面的内容，例如 "## 1.1" 或 "### 1.1.1 xxx" 或 "#### 1.1.1.1 xxx"
        # 也可能是无 # 的纯文本如 "1.1.1 概念界定"
        # 如果以 # 开头，说明是带级别标记的
        if heading.startswith('#'):
            # 计算 # 的数量来确定层级
            hash_count = len(heading) - len(heading.lstrip('#'))
            level = min(hash_count, 6)  # 最多6级
            title_text = heading.lstrip('#').strip()
            return f"{'#' * level} {title_text}"

        # 无 # 前缀的纯文本标题（如从 HEADING_LINE_RE 捕获的）
        # HEADING_LINE_RE 捕获的是 "## 1.1 xxx" 或 "### 1.1.1 xxx" 或 "#### 1.1.1.1 xxx" 中的内容
        # 但实际捕获时，HEADING_LINE_RE = r'^#####\s+#+\s+(.+)$' 的 group(1) 是 # 后面的所有内容
        # 例如 "##### ### 1.1 智慧社区内涵" -> group(1) = "### 1.1 智慧社区内涵"
        # 所以 heading 可能是 "### 1.1 智慧社区内涵" 这种格式

        # 尝试提取 # 层级
        hash_match = re.match(r'^(#+)\s+(.+)$', heading)
        if hash_match:
            level = min(len(hash_match.group(1)), 6)
            title_text = hash_match.group(2)
            return f"{'#' * level} {title_text}"

        # 无 #，纯文本，根据编号判断层级或默认为 ###
        return f"### {heading}"

    def _normalize_all_headings(self, blocks: list[Block]) -> list[Block]:
        """对所有 paragraph_title 类型的 block 进行标题规范化"""
        for block in blocks:
            if block.label == 'paragraph_title':
                # 如果 content 已经是规范化后的格式，跳过
                if re.match(r'^#{1,6}\s+', block.content):
                    continue
                block.content = self._normalize_heading(block.content)
        return blocks

    # -------------------------------------------------------
    # 3.3 聚合 (Aggregation)
    # -------------------------------------------------------

    def _aggregate_sections(self, blocks: list[Block]) -> list[Section]:
        """
        以规范化后的 Heading 为锚点，将 Block 聚合到 Section 中。
        """
        sections: list[Section] = []

        current_section = None

        # 先收集所有 heading 块
        heading_blocks = [b for b in blocks if b.label == 'paragraph_title']
        # 非 heading 块
        content_blocks = [b for b in blocks if b.label != 'paragraph_title']

        # 构建 heading 索引（在原始 blocks 列表中的位置）
        heading_indices = []
        for hb in heading_blocks:
            try:
                idx = blocks.index(hb)
                heading_indices.append((idx, hb))
            except ValueError:
                pass

        # 如果没有 heading，创建一个顶级 section
        if not heading_indices:
            section = Section(
                heading="# 文档内容",
                blocks=content_blocks,
            )
            self._update_section_flags(section)
            return [section]

        # 按 heading 在 blocks 中的顺序聚合
        for i, (idx, hb) in enumerate(heading_indices):
            section = Section(
                heading=hb.content,
                heading_page=hb.page,
                heading_bbox=hb.bbox,
            )

            # 确定该 heading 覆盖的内容范围
            start_pos = idx + 1
            end_pos = len(blocks)
            if i + 1 < len(heading_indices):
                end_pos = heading_indices[i + 1][0]

            # 收集该范围内的非 heading block
            for j in range(start_pos, end_pos):
                if j < len(blocks):
                    b = blocks[j]
                    if b.label != 'paragraph_title':
                        section.blocks.append(b)

            self._update_section_flags(section)
            sections.append(section)

        # 处理第一个 heading 之前的 block（如果有）
        if heading_indices and heading_indices[0][0] > 0:
            pre_blocks = blocks[:heading_indices[0][0]]
            pre_blocks = [b for b in pre_blocks if b.label != 'paragraph_title']
            if pre_blocks:
                intro_section = Section(
                    heading="# 前言/概述",
                    blocks=pre_blocks,
                )
                self._update_section_flags(intro_section)
                sections.insert(0, intro_section)

        return sections

    def _update_section_flags(self, section: Section):
        """更新 Section 的 has_table/has_image/images 标志"""
        has_table = False
        has_image = False
        images = []

        for block in section.blocks:
            if block.label == 'table':
                has_table = True
            if block.label in ('image', 'figure_title', 'chart', 'figure', 'diagram'):
                has_image = True
                if block.image_path:
                    images.append(block.image_path)
                else:
                    # 尝试从 content 中提取路径
                    m = IMAGE_LINE_RE.match(block.content.strip())
                    if m:
                        images.append(m.group(2))

        section.has_table = has_table
        section.has_image = has_image
        section.images = images

    # -------------------------------------------------------
    # 3.4 切分 (Chunking)
    # -------------------------------------------------------

    def _chunk_sections(self, sections: list[Section]) -> list[Chunk]:
        """
        将 Section 列表滚动切分为 Chunk 列表。
        遵循禁止截断原则：切分只在完整 Block 之间进行。
        """
        chunks: list[Chunk] = []
        chunk_counter = 0

        current_chunk_blocks: list[tuple[str, Block]] = []  # (heading, block)
        current_chunk_size = 0
        current_parent_sections: list[str] = []
        current_has_table = False
        current_has_image = False
        current_images: list[str] = []
        current_source_blocks: list[dict] = []

        def flush_chunk():
            """将当前累积的 blocks 输出为一个 Chunk"""
            nonlocal chunk_counter, current_chunk_blocks, current_chunk_size
            nonlocal current_parent_sections, current_has_table, current_has_image
            nonlocal current_images, current_source_blocks

            if not current_chunk_blocks:
                return

            chunk_counter += 1
            # 构建 Markdown 内容
            md_parts = []
            last_heading = None
            for h, block in current_chunk_blocks:
                if h != last_heading:
                    if last_heading is not None:
                        md_parts.append('')
                    md_parts.append(h)
                    md_parts.append('')
                    last_heading = h
                if block.content:
                    md_parts.append(block.content)
                    md_parts.append('')

            md_content = '\n'.join(md_parts).strip()

            chunk = Chunk(
                chunk_id=f"chunk_{chunk_counter}",
                parent_sections=list(set(current_parent_sections)),
                has_table=current_has_table,
                has_image=current_has_image,
                images=list(set(current_images)),
                source_blocks=list(current_source_blocks),
                markdown_content=md_content,
            )
            chunks.append(chunk)

            # 重置
            current_chunk_blocks.clear()
            current_chunk_size = 0
            current_parent_sections.clear()
            current_has_table = False
            current_has_image = False
            current_images.clear()
            current_source_blocks.clear()

        for section in sections:
            # 获取 section 的父层级链
            parent_chain = self._get_parent_chain(section.heading, sections)

            section_blocks_size = sum(len(b.content) for b in section.blocks)
            section_total_size = section_blocks_size + len(section.heading)

            # 如果当前 chunk 为空且 section 本身超过 max_chunk_size
            if not current_chunk_blocks and section_total_size > self.max_chunk_size:
                self._chunk_large_section(
                    section, chunks, parent_chain, chunk_counter
                )
                chunk_counter = len(chunks)
                continue

            # 如果加入这个 section 会超过 max_chunk_size，先 flush
            if (current_chunk_blocks and
                current_chunk_size + section_total_size > self.max_chunk_size):
                flush_chunk()

            # 更新当前 chunk 的元数据
            for p in parent_chain:
                if p not in current_parent_sections:
                    current_parent_sections.append(p)
            current_has_table = current_has_table or section.has_table
            current_has_image = current_has_image or section.has_image
            for img in section.images:
                if img not in current_images:
                    current_images.append(img)

            # 添加 section 的所有 block
            for block in section.blocks:
                current_chunk_blocks.append((section.heading, block))
                current_chunk_size += len(block.content)

                sb = {
                    'page': block.page,
                    'block_id': block.block_id,
                    'label': block.label,
                    'bbox': block.bbox,
                }
                if sb not in current_source_blocks:
                    current_source_blocks.append(sb)

        # 处理最后一个 chunk
        flush_chunk()

        return chunks

    def _chunk_large_section(
        self,
        section: Section,
        chunks: list[Chunk],
        parent_chain: list[str],
        chunk_counter: int,
    ):
        """处理超大 section：在 block 边界处切分"""
        current_blocks: list[tuple[str, Block]] = []
        current_size = 0
        current_source_blocks: list[dict] = []
        current_images: list[str] = []
        counter = [chunk_counter]

        def flush_large():
            nonlocal current_blocks, current_size, current_source_blocks, current_images
            if not current_blocks:
                return
            counter[0] += 1
            md_parts = []
            md_parts.append(section.heading)
            md_parts.append('')
            for h, block in current_blocks:
                if block.content:
                    md_parts.append(block.content)
                    md_parts.append('')
            md_content = '\n'.join(md_parts).strip()

            chunk = Chunk(
                chunk_id=f"chunk_{counter[0]}",
                parent_sections=list(set(parent_chain)),
                has_table=False,
                has_image=bool(current_images),
                images=list(set(current_images)),
                source_blocks=list(current_source_blocks),
                markdown_content=md_content,
            )
            chunks.append(chunk)
            current_blocks = []
            current_size = 0
            current_source_blocks = []
            current_images = []

        for block in section.blocks:
            block_size = len(block.content)

            if current_size + block_size > self.max_chunk_size and current_blocks:
                flush_large()

            current_blocks.append((section.heading, block))
            current_size += block_size

            sb = {
                'page': block.page,
                'block_id': block.block_id,
                'label': block.label,
                'bbox': block.bbox,
            }
            if sb not in current_source_blocks:
                current_source_blocks.append(sb)

            if block.label in ('image', 'figure_title', 'chart'):
                if block.image_path and block.image_path not in current_images:
                    current_images.append(block.image_path)
                else:
                    m = IMAGE_LINE_RE.match(block.content.strip())
                    if m and m.group(2) not in current_images:
                        current_images.append(m.group(2))

        flush_large()

    def _get_parent_chain(self, heading: str, all_sections: list[Section]) -> list[str]:
        """获取标题的父级链（用于 parent_sections）"""
        h_text = heading.lstrip('#').strip()
        parts = h_text.split()
        if not parts:
            return [h_text]
        number_part = parts[0]
        title_part = ' '.join(parts[1:]) if len(parts) > 1 else ''

        number_match = re.match(r'^(\d+(?:\.\d+)*)$', number_part)
        if not number_match:
            return [h_text]

        numbers = number_part.split('.')
        chain = []

        for i in range(1, len(numbers)):
            target = '.'.join(numbers[:i])
            for s in all_sections:
                s_text = s.heading.lstrip('#').strip()
                s_parts = s_text.split()
                if s_parts and s_parts[0] == target:
                    label = s_parts[0]
                    if len(s_parts) > 1:
                        label += ' ' + ' '.join(s_parts[1:])
                    chain.append(label)
                    break
            else:
                chain.append(target)

        chain.append(h_text)
        return chain

    # -------------------------------------------------------
    # 3.5 合并跨页 Block
    # -------------------------------------------------------

    def _merge_cross_page_blocks(self, blocks: list[Block]) -> list[Block]:
        """
        合并跨页的连续 block。
        1) 跨页表格合并：连续 table block，页码相差1
        2) 跨页文本合并：连续 text block，页码相差1，且前一段未以句号结尾
        3) 标题表合并：标题后的第一个文本 block 跨页
        """
        if not blocks:
            return []

        merged: list[Block] = []
        for block in blocks:
            if not merged:
                merged.append(block)
                continue

            last = merged[-1]

            # 跨页表格合并：上一block是table且跨页，或者也是合并来的
            if (block.label == 'table' and last.label == 'table' and
                block.page == last.page + 1):
                last.content += '\n' + block.content
                last.raw_lines.extend(block.raw_lines)
                continue

            # 跨页文本合并
            if (block.label == 'text' and last.label == 'text' and
                block.page == last.page + 1):
                if last.content and not last.content.rstrip().endswith(('.', '。', '！', '？', '）', '"', '”', "'", '）')):
                    last.content += '\n' + block.content
                    last.raw_lines.extend(block.raw_lines)
                    continue

            # 段落跨页合并：label 不同但内容连贯（如 table 后面的 text 跨页）
            # 简单处理：不合并不同 label

            merged.append(block)

        return merged

    # ============================================================
    # 4. 主流程
    # ============================================================

    def process(self, raw_markdown: str) -> list[Chunk]:
        """
        主流程：解析 → 清洗 → 合并跨页 → 聚合 → 切分 → 返回 Chunk 列表
        """
        # Step 1: 解析
        blocks = self._parse_blocks(raw_markdown)

        # Step 2: 清洗
        blocks = self._clean_blocks(blocks)
        blocks = self._normalize_all_headings(blocks)

        # Step 3: 合并跨页 block
        blocks = self._merge_cross_page_blocks(blocks)

        # Step 4: 聚合
        sections = self._aggregate_sections(blocks)

        # Step 5: 切分
        chunks = self._chunk_sections(sections)

        return chunks

    def _format_chunk_markdown(self, chunk: Chunk) -> str:
        """将 Chunk 格式化为包含 YAML Front Matter 的 Markdown 字符串"""
        parts = []
        parts.append('---')
        parts.append(f'chunk_id: {chunk.chunk_id}')
        parts.append('parent_sections:')
        if chunk.parent_sections:
            for ps in chunk.parent_sections:
                parts.append(f'  - "{ps}"')
        else:
            parts.append('  []')
        parts.append(f'has_table: {str(chunk.has_table).lower()}')
        parts.append(f'has_image: {str(chunk.has_image).lower()}')
        parts.append('images:')
        if chunk.images:
            for img in chunk.images:
                parts.append(f'  - "{img}"')
        else:
            parts.append('  []')
        parts.append('source_blocks:')
        for sb in chunk.source_blocks:
            parts.append(f'  - page: {sb["page"]}')
            parts.append(f'    block_id: {sb["block_id"]}')
            parts.append(f'    label: {sb["label"]}')
            parts.append(f'    bbox: {sb["bbox"]}')
        parts.append('---')
        parts.append('')
        parts.append(chunk.markdown_content)
        return '\n'.join(parts)

    # ============================================================
    # 5. 文件处理入口
    # ============================================================

    def process_file(self, input_path: str, output_path: str):
        """
        处理单个 result.md 文件，输出到指定路径。
        """
        with open(input_path, 'r', encoding='utf-8') as f:
            raw_text = f.read()

        chunks = self.process(raw_text)

        # 写入输出
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        with open(output_path, 'w', encoding='utf-8') as f:
            for i, chunk in enumerate(chunks):
                if i > 0:
                    f.write('\n---\n\n')
                formatted = self._format_chunk_markdown(chunk)
                f.write(formatted)
                f.write('\n')

        print(f"  -> 已处理: {os.path.basename(input_path)}")
        print(f"     -> 输出: {output_path}")
        print(f"     -> 生成 {len(chunks)} 个 Chunk")

        return chunks

    def process_directory(
        self,
        input_dir: str = None,
        output_dir: str = None,
    ):
        """
        批量处理 markdown_input 目录下的所有 PDF 子文件夹。
        """
        if input_dir is None:
            input_dir = os.path.join(os.getcwd(), 'markdown_input')
        if output_dir is None:
            output_dir = os.path.join(os.getcwd(), 'markdown_output')

        input_dir = os.path.abspath(input_dir)
        output_dir = os.path.abspath(output_dir)

        print(f"输入目录: {input_dir}")
        print(f"输出目录: {output_dir}")
        print()

        os.makedirs(output_dir, exist_ok=True)

        total_files = 0
        total_chunks = 0
        for entry in os.listdir(input_dir):
            entry_path = os.path.join(input_dir, entry)
            if os.path.isdir(entry_path):
                result_md = os.path.join(entry_path, 'result.md')
                if os.path.isfile(result_md):
                    output_name = entry + '.md'
                    output_path = os.path.join(output_dir, output_name)
                    chunks = self.process_file(result_md, output_path)
                    total_files += 1
                    total_chunks += len(chunks)

        print(f"\n处理完成！共处理 {total_files} 个文件，生成 {total_chunks} 个 Chunk。")


# ============================================================
# 6. 命令行入口
# ============================================================

def main():
    import sys
    import argparse

    parser = argparse.ArgumentParser(
        description='MarkdownDataPipeline — OCR Markdown 转 RAG Chunk 管道'
    )
    parser.add_argument(
        '--input-dir', '-i',
        default=os.path.join(os.getcwd(), 'markdown_input'),
        help='输入目录 (默认: ./markdown_input)'
    )
    parser.add_argument(
        '--output-dir', '-o',
        default=os.path.join(os.getcwd(), 'markdown_output'),
        help='输出目录 (默认: ./markdown_output)'
    )
    parser.add_argument(
        '--max-chunk-size', '-m',
        type=int,
        default=800,
        help='最大 Chunk 字数 (默认: 800)'
    )
    parser.add_argument(
        '--file', '-f',
        help='处理单个文件 (相对于 input_dir 的路径，如 "报告示例__xxx/result.md")'
    )

    args = parser.parse_args()

    pipeline = MarkdownDataPipeline(max_chunk_size=args.max_chunk_size)

    if args.file:
        input_path = os.path.join(args.input_dir, args.file)
        output_name = os.path.basename(os.path.dirname(input_path)) + '.md'
        output_path = os.path.join(args.output_dir, output_name)
        pipeline.process_file(input_path, output_path)
    else:
        pipeline.process_directory(args.input_dir, args.output_dir)


if __name__ == '__main__':
    main()
