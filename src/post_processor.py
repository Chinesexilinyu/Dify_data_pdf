import json
import hashlib
import re
from typing import List, Dict, Any
import logging
from dataclasses import asdict
from .text_chunker import TextChunk

logger = logging.getLogger(__name__)


class PostProcessor:
    """文本块后处理器"""

    def __init__(self, config: Dict):
        """
        初始化后处理器

        Args:
            config: 配置字典
        """
        self.config = config
        self.output_format = config.get("output", {}).get("format", "jsonl")

    def process_chunks(self, chunks: List[TextChunk], document_metadata: Dict) -> List[Dict]:
        """
        处理文本块

        Args:
            chunks: 文本块列表
            document_metadata: 文档元数据

        Returns:
            List[Dict]: 处理后的块字典列表
        """
        processed_chunks = []

        for i, chunk in enumerate(chunks):
            # 生成唯一ID
            chunk_id = self._generate_chunk_id(chunk, i)

            # 构建块字典
            chunk_dict = {
                "chunk_id": chunk_id,
                "content": chunk.content,
                "metadata": self._build_chunk_metadata(chunk, document_metadata),
                "embeddings": {},  # 留待后续向量化填充
                "relationships": self._build_relationships(chunk, chunks, i),
                "processing_info": {
                    "strategy": chunk.chunk_type,
                    "timestamp": self._get_timestamp()
                }
            }

            processed_chunks.append(chunk_dict)

        return processed_chunks

    def _generate_chunk_id(self, chunk: TextChunk, index: int) -> str:
        """生成唯一块ID"""
        # 使用内容和元数据生成哈希
        content_hash = hashlib.md5(
            f"{chunk.content}_{chunk.start_char}_{chunk.end_char}".encode()
        ).hexdigest()[:8]

        doc_id = chunk.metadata.get("source_file", "unknown")
        doc_hash = hashlib.md5(doc_id.encode()).hexdigest()[:6]

        return f"chunk_{doc_hash}_{content_hash}_{index}"

    def _build_chunk_metadata(self, chunk: TextChunk, doc_metadata: Dict) -> Dict:
        """构建块元数据"""
        metadata = {
            "document": doc_metadata.copy(),
            "chunk_specific": {
                "section": chunk.section,
                "chunk_type": chunk.chunk_type,
                "start_position": chunk.start_char,
                "end_position": chunk.end_char,
                "length": len(chunk.content),
                "word_count": len(chunk.content.split()),
                "estimated_reading_time": len(chunk.content) / 1000  # 分钟
            },
            "security_context": self._extract_security_context(chunk.content)
        }

        # 添加块的关键信息
        key_info = self._extract_key_information(chunk.content)
        if key_info:
            metadata["key_information"] = key_info

        return metadata

    def _extract_security_context(self, text: str) -> Dict:
        """提取安全上下文"""
        context = {}

        # 检测安全相关实体
        security_terms = {
            "vulnerability": ["CVE", "vulnerability", "exploit", "bug", "weakness"],
            "attack": ["attack", "malware", "ransomware", "phishing", "DDoS"],
            "defense": ["firewall", "IDS", "IPS", "encryption", "authentication"],
            "standard": ["NIST", "ISO", "GDPR", "HIPAA", "PCI-DSS"]
        }

        detected = {}
        text_lower = text.lower()

        for category, terms in security_terms.items():
            category_terms = []
            for term in terms:
                if term in text_lower:
                    category_terms.append(term)

            if category_terms:
                detected[category] = category_terms

        if detected:
            context["security_terms"] = detected

        # 提取URL和路径（可能指向安全工具或漏洞）
        urls = re.findall(r'https?://\S+', text)
        if urls:
            context["urls"] = urls

        # 提取文件路径
        paths = re.findall(r'[\/\\](?:[a-zA-Z0-9_\-\.]+[\/\\])+[a-zA-Z0-9_\-\.]+', text)
        if paths:
            context["file_paths"] = paths

        return context

    def _extract_key_information(self, text: str) -> Dict:
        """提取关键信息"""
        key_info = {}

        # 提取数字（可能表示CVE编号、版本号等）
        numbers = re.findall(r'\b\d{4,}\b', text)
        if numbers:
            key_info["significant_numbers"] = numbers

        # 提取大写字母缩写（可能表示组织、标准等）
        acronyms = re.findall(r'\b[A-Z]{2,}\b', text)
        if acronyms:
            key_info["acronyms"] = list(set(acronyms))

        # 提取代码片段
        code_patterns = [
            r'```(?:[a-z]+)?\n(.*?)\n```',  # Markdown代码块
            r'def\s+\w+\(.*?\):',  # Python函数定义
            r'function\s+\w+\(.*?\)\s*{',  # JavaScript函数
            r'#include\s+<.*?>',  # C/C++头文件
        ]

        code_snippets = []
        for pattern in code_patterns:
            matches = re.findall(pattern, text, re.DOTALL)
            code_snippets.extend(matches)

        if code_snippets:
            key_info["code_snippets"] = code_snippets

        return key_info

    def _build_relationships(self, chunk: TextChunk, all_chunks: List[TextChunk], index: int) -> Dict:
        """构建块间关系"""
        relationships = {
            "intra_document": {
                "previous_chunk": all_chunks[index - 1].chunk_id if index > 0 else None,
                "next_chunk": all_chunks[index + 1].chunk_id if index < len(all_chunks) - 1 else None,
                "document_order": index
            },
            "cross_references": self._extract_cross_references(chunk.content)
        }

        # 如果块属于某个章节，记录章节关系
        if chunk.section:
            relationships["section_hierarchy"] = {
                "section": chunk.section,
                "subsection": chunk.metadata.get("subsection", None)
            }

        return relationships

    def _extract_cross_references(self, text: str) -> List[Dict]:
        """提取交叉引用"""
        references = []

        # 提取引用格式 [数字] 或 (Author, Year)
        citation_patterns = [
            r'\[(\d+(?:,\s*\d+)*)\]',  # [1], [1,2,3]
            r'\(([A-Z][a-z]+(?: et al\.)?,?\s*\d{4})\)'  # (Author, 2023)
        ]

        for pattern in citation_patterns:
            matches = re.findall(pattern, text)
            for match in matches:
                references.append({
                    "type": "citation",
                    "reference": match,
                    "pattern": pattern
                })

        # 提取图片/表格引用
        figure_refs = re.findall(r'Fig(?:ure)?\.?\s*(\d+(?:[a-z])?)', text, re.IGNORECASE)
        for ref in figure_refs:
            references.append({
                "type": "figure_reference",
                "reference": ref,
                "label": f"Figure {ref}"
            })

        table_refs = re.findall(r'Table\s*(\d+(?:[a-z])?)', text, re.IGNORECASE)
        for ref in table_refs:
            references.append({
                "type": "table_reference",
                "reference": ref,
                "label": f"Table {ref}"
            })

        return references

    def save_chunks(self, chunks: List[Dict], output_path: str):
        """
        保存处理后的块

        Args:
            chunks: 块字典列表
            output_path: 输出路径
        """
        if self.output_format == "jsonl":
            self._save_as_jsonl(chunks, output_path)
        elif self.output_format == "json":
            self._save_as_json(chunks, output_path)
        else:
            raise ValueError(f"不支持的输出格式: {self.output_format}")

        logger.info(f"已保存 {len(chunks)} 个块到 {output_path}")

    def _save_as_jsonl(self, chunks: List[Dict], output_path: str):
        """保存为JSONL格式"""
        with open(output_path, 'w', encoding='utf-8') as f:
            for chunk in chunks:
                json_line = json.dumps(chunk, ensure_ascii=False)
                f.write(json_line + '\n')

    def _save_as_json(self, chunks: List[Dict], output_path: str):
        """保存为JSON格式"""
        output_data = {
            "metadata": {
                "total_chunks": len(chunks),
                "processing_date": self._get_timestamp(),
                "format_version": "1.0"
            },
            "chunks": chunks
        }

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)

    def _get_timestamp(self) -> str:
        """获取时间戳"""
        from datetime import datetime
        return datetime.now().isoformat()