#!/usr/bin/env python3
"""调试脚本：检查解析结果"""
import sys
sys.path.insert(0, '.')
from markdown_pipeline import MarkdownDataPipeline

pipeline = MarkdownDataPipeline()
with open('markdown_input/报告示例__中国智慧社区建设发展前景与投资预测分析报告_20260526_174653/result.md', 'r', encoding='utf-8') as f:
    text = f.read()

print(f'Total input chars: {len(text)}')

blocks = pipeline._parse_blocks(text)
print(f'Total blocks parsed: {len(blocks)}')
for b in blocks[:15]:
    content_preview = b.content[:80] if b.content else '(empty)'
    print(f'  Page={b.page}, Block={b.block_id}, Label={b.label}, Content={content_preview}')

# Also print the first few lines of raw text to verify regex
print('\n--- First 30 lines of input ---')
lines = text.split('\n')
for i, line in enumerate(lines[:30]):
    print(f'{i:3d}: {line}')
