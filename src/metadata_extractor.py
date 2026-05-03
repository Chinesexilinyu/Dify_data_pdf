import os
import re
import yaml
from typing import Dict, List, Optional, Tuple
import json
import logging
from datetime import datetime

logger = logging.getLogger(__name__)


class MetadataExtractor:
    """论文元数据提取器"""

    def __init__(self, config_path: str = None):
        """
        初始化元数据提取器

        Args:
            config_path: 配置文件路径
        """
        if config_path:
            with open(config_path, 'r', encoding='utf-8') as f:
                self.config = yaml.safe_load(f)
        else:
            self.config = {}

        # 网络安全关键词
        self.security_keywords = {
            "vulnerability_detection": [
                "fuzzing", "static analysis", "dynamic analysis",
                "symbolic execution", "taint analysis", "binary analysis",
                "vulnerability detection", "bug finding", "exploit",
                "CVE", "zero-day", "memory corruption", "buffer overflow"
            ],
            "vulnerability_repair": [
                "patch", "fix", "repair", "mitigation",
                "security update", "hotfix", "workaround",
                "vulnerability management", "patch management"
            ],
            "llm_security": [
                "LLM", "large language model", "prompt injection",
                "jailbreak", "adversarial attack", "model stealing",
                "data poisoning", "membership inference", "backdoor"
            ]
        }

        # 正则表达式模式
        self.patterns = {
            "title": r'(?:Title|题目)[:\s]*(.+)',
            "authors": r'Authors?[:\s]*(.+)',
            "abstract": r'Abstract[:\s]*(.+?)(?=\n\s*\d+\.|\n\s*Introduction|\n\s*Keywords)',
            "keywords": r'Keywords?[:\s]*(.+)',
            "doi": r'DOI[:\s]*([\d\.\/]+)',
            "year": r'(\d{4})\s*(?:IEEE|ACM|USENIX|CCS|NDSS)',
            "conference": r'(?:Proceedings of |@ )([A-Z]{2,}[A-Za-z\s]+(?:\d{4})?)'
        }

    def extract_from_text(self, text: str, pdf_path: str = None) -> Dict:
        """
        从文本中提取元数据

        Args:
            text: 论文文本
            pdf_path: PDF文件路径（用于提取文件名信息）

        Returns:
            Dict: 元数据字典
        """
        metadata = {
            "source_file": pdf_path,
            "extraction_date": datetime.now().isoformat(),
            "category": self._infer_category(text),
            "domain": "cybersecurity"
        }

        # 提取基本元数据
        metadata.update(self._extract_basic_metadata(text))

        # 提取网络安全特定元数据
        metadata.update(self._extract_security_metadata(text))

        # 从文件路径推断信息
        if pdf_path:
            metadata.update(self._extract_from_filepath(pdf_path))

        # 计算文本统计信息
        metadata.update(self._calculate_text_stats(text))

        return metadata

    def _extract_basic_metadata(self, text: str) -> Dict:
        """提取基本元数据"""
        metadata = {}

        # 提取标题（通常在前几行）
        lines = text.split('\n')[:10]
        for i, line in enumerate(lines):
            line = line.strip()
            if len(line) > 10 and len(line) < 200:  # 合理的标题长度
                # 检查是否包含常见标题关键词
                if not any(keyword in line.lower() for keyword in
                           ["abstract", "introduction", "references", "acknowledgement"]):
                    metadata["title"] = line
                    break

        # 提取作者
        author_match = re.search(self.patterns["authors"], text[:2000], re.IGNORECASE)
        if author_match:
            authors = author_match.group(1).split(';')
            metadata["authors"] = [author.strip() for author in authors]
        else:
            # 尝试从文本开头提取作者
            lines = text.split('\n')
            for i in range(min(5, len(lines))):
                if '@' in lines[i] or 'University' in lines[i]:
                    metadata["authors"] = [lines[i].strip()]
                    break

        # 提取摘要
        abstract_match = re.search(self.patterns["abstract"], text, re.IGNORECASE | re.DOTALL)
        if abstract_match:
            metadata["abstract"] = abstract_match.group(1).strip()[:1000]

        # 提取关键词
        keyword_match = re.search(self.patterns["keywords"], text, re.IGNORECASE)
        if keyword_match:
            keywords = re.split(r'[;,]', keyword_match.group(1))
            metadata["keywords"] = [kw.strip() for kw in keywords if kw.strip()]

        # 提取年份
        year_match = re.search(r'\b(19|20)\d{2}\b', text)
        if year_match:
            metadata["year"] = int(year_match.group())

        # 提取会议/期刊
        conf_match = re.search(self.patterns["conference"], text, re.IGNORECASE)
        if conf_match:
            metadata["venue"] = conf_match.group(1)

        return metadata

    def _extract_security_metadata(self, text: str) -> Dict:
        """提取网络安全特定元数据"""
        metadata = {
            "security_metadata": {}
        }

        text_lower = text.lower()

        # 检测漏洞类型
        vuln_types = []
        for vuln_type in ["memory", "web", "binary", "cryptography", "network"]:
            if vuln_type in text_lower:
                vuln_types.append(vuln_type)

        if vuln_types:
            metadata["security_metadata"]["vulnerability_types"] = vuln_types

        # 检测技术方法
        techniques = []
        for technique in self.security_keywords["vulnerability_detection"] + \
                         self.security_keywords["vulnerability_repair"] + \
                         self.security_keywords["llm_security"]:
            if technique in text_lower:
                techniques.append(technique)

        if techniques:
            metadata["security_metadata"]["techniques"] = list(set(techniques))

        # 检测工具
        tools_detected = []
        common_tools = ["afl", "klee", "angr", "soot", "wireshark", "metasploit", "burp", "ghidra"]
        for tool in common_tools:
            if tool in text_lower:
                tools_detected.append(tool)

        if tools_detected:
            metadata["security_metadata"]["tools_mentioned"] = tools_detected

        # 检测CVE编号
        cve_pattern = r'CVE-\d{4}-\d{4,7}'
        cve_matches = re.findall(cve_pattern, text, re.IGNORECASE)
        if cve_matches:
            metadata["security_metadata"]["cve_references"] = list(set(cve_matches))

        return metadata

    def _infer_category(self, text: str) -> str:
        """根据内容推断类别"""
        text_lower = text.lower()

        category_scores = {}

        # 计算每个类别的得分
        for category, keywords in self.security_keywords.items():
            score = 0
            for keyword in keywords:
                if keyword in text_lower:
                    score += 1
            category_scores[category] = score

        # 返回得分最高的类别
        if category_scores:
            max_category = max(category_scores.items(), key=lambda x: x[1])
            if max_category[1] > 0:
                return max_category[0]

        return "others"

    def _extract_from_filepath(self, filepath: str) -> Dict:
        """从文件路径提取信息"""
        metadata = {}

        # 从路径推断年份和类别
        path_parts = filepath.split(os.sep)

        for part in path_parts:
            # 检查年份
            year_match = re.search(r'\b(20\d{2})\b', part)
            if year_match:
                metadata["inferred_year"] = int(year_match.group())

            # 检查类别
            for category in ["vulnerability_detection", "vulnerability_repair", "llm_security", "others"]:
                if category in part:
                    metadata["inferred_category"] = category

        return metadata

    def _calculate_text_stats(self, text: str) -> Dict:
        """计算文本统计信息"""
        words = re.findall(r'\b\w+\b', text)
        sentences = re.split(r'[.!?]+', text)

        return {
            "text_statistics": {
                "word_count": len(words),
                "sentence_count": len([s for s in sentences if s.strip()]),
                "avg_word_length": sum(len(w) for w in words) / max(1, len(words)),
                "reading_level": self._estimate_reading_level(text)
            }
        }

    def _estimate_reading_level(self, text: str) -> str:
        """估计阅读难度级别"""
        words = re.findall(r'\b\w+\b', text)
        sentences = re.split(r'[.!?]+', text)

        if not words or not sentences:
            return "unknown"

        avg_sentence_length = len(words) / len(sentences)

        # 简单估计
        if avg_sentence_length < 15:
            return "beginner"
        elif avg_sentence_length < 25:
            return "intermediate"
        else:
            return "advanced"