from typing import List, Dict, Any, Optional, Tuple
import re
from dataclasses import dataclass
import logging
from sentence_transformers import SentenceTransformer
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)


@dataclass
class TextChunk:
    """文本块数据类"""
    chunk_id: str
    content: str
    metadata: Dict[str, Any]
    start_char: int
    end_char: int
    section: Optional[str] = None
    chunk_type: str = "text"


class TextChunker:
    """文本分割器，实现多种分割策略"""

    def __init__(self, config: Dict):
        """
        初始化文本分割器

        Args:
            config: 分割配置
        """
        self.config = config
        self.strategies = {}
        self._init_strategies()

        # 加载语义分割模型（按需）
        self.semantic_model = None
        if config.get("semantic_strategy", {}).get("enabled", False):
            self._load_semantic_model()

    def _init_strategies(self):
        """初始化分割策略"""
        self.strategies = {
            "fixed_size": self._chunk_by_fixed_size,
            "semantic": self._chunk_by_semantic,
            "recursive": self._chunk_recursive,
            "section_based": self._chunk_by_sections,
            "hierarchical": self._chunk_hierarchical
        }

    def _load_semantic_model(self):
        """加载语义分割模型"""
        try:
            model_name = self.config["semantic_strategy"].get("model_name", "all-MiniLM-L6-v2")
            self.semantic_model = SentenceTransformer(model_name)
            logger.info(f"加载语义分割模型: {model_name}")
        except Exception as e:
            logger.warning(f"无法加载语义模型: {e}")
            self.semantic_model = None

    def chunk_document(self,
                       text: str,
                       metadata: Dict,
                       strategy: str = "fixed_size",
                       **kwargs) -> List[TextChunk]:
        """
        分割文档

        Args:
            text: 文档文本
            metadata: 文档元数据
            strategy: 分割策略
            **kwargs: 策略特定参数

        Returns:
            List[TextChunk]: 文本块列表
        """
        if strategy not in self.strategies:
            raise ValueError(f"未知的分割策略: {strategy}")

        logger.info(f"使用分割策略: {strategy}")

        # 执行分割
        chunks = self.strategies[strategy](text, metadata, **kwargs)

        # 后处理
        chunks = self._postprocess_chunks(chunks, metadata)

        logger.info(f"生成了 {len(chunks)} 个文本块")
        return chunks

    def _chunk_by_fixed_size(self,
                             text: str,
                             metadata: Dict,
                             chunk_size: int = None,
                             chunk_overlap: int = None) -> List[TextChunk]:
        """固定大小分割"""
        config = self.config.get("basic_strategy", {})
        chunk_size = chunk_size or config.get("chunk_size", 500)
        chunk_overlap = chunk_overlap or config.get("chunk_overlap", 100)

        chunks = []
        start = 0
        chunk_id = 0

        # 使用句子边界进行更智能的分割
        sentences = self._split_into_sentences(text)

        current_chunk = []
        current_length = 0

        for sentence in sentences:
            sentence_length = len(sentence)

            # 如果当前块加上新句子超过chunk_size，保存当前块
            if current_length + sentence_length > chunk_size and current_chunk:
                chunk_text = " ".join(current_chunk)
                chunk = TextChunk(
                    chunk_id=f"{metadata.get('doc_id', 'doc')}_chunk{chunk_id}",
                    content=chunk_text,
                    metadata=metadata.copy(),
                    start_char=start,
                    end_char=start + len(chunk_text),
                    chunk_type="fixed_size"
                )
                chunks.append(chunk)

                # 保留重叠部分
                overlap_start = max(0, len(current_chunk) - chunk_overlap // 20)  # 估计句子数
                current_chunk = current_chunk[overlap_start:]
                current_length = sum(len(s) for s in current_chunk)

                chunk_id += 1
                start += len(chunk_text) - len(" ".join(current_chunk))

            current_chunk.append(sentence)
            current_length += sentence_length

        # 添加最后一个块
        if current_chunk:
            chunk_text = " ".join(current_chunk)
            chunk = TextChunk(
                chunk_id=f"{metadata.get('doc_id', 'doc')}_chunk{chunk_id}",
                content=chunk_text,
                metadata=metadata.copy(),
                start_char=start,
                end_char=start + len(chunk_text),
                chunk_type="fixed_size"
            )
            chunks.append(chunk)

        return chunks

    def _chunk_by_semantic(self,
                           text: str,
                           metadata: Dict,
                           threshold: float = None) -> List[TextChunk]:
        """语义分割"""
        if self.semantic_model is None:
            logger.warning("语义模型未加载，回退到固定大小分割")
            return self._chunk_by_fixed_size(text, metadata)

        config = self.config.get("semantic_strategy", {})
        threshold = threshold or config.get("threshold", 0.5)

        # 将文本分割成句子
        sentences = self._split_into_sentences(text)

        # 计算句子嵌入
        embeddings = self.semantic_model.encode(sentences)

        chunks = []
        current_chunk = []
        chunk_start_idx = 0

        for i in range(1, len(sentences)):
            # 计算相邻句子的相似度
            similarity = cosine_similarity(
                embeddings[i - 1:i],
                embeddings[i:i + 1]
            )[0][0]

            # 如果相似度低于阈值，开始新块
            if similarity < threshold:
                if current_chunk:
                    chunk_text = " ".join(current_chunk)
                    chunk = TextChunk(
                        chunk_id=f"{metadata.get('doc_id', 'doc')}_semantic_{len(chunks)}",
                        content=chunk_text,
                        metadata=metadata.copy(),
                        start_char=chunk_start_idx,
                        end_char=chunk_start_idx + len(chunk_text),
                        chunk_type="semantic"
                    )
                    chunks.append(chunk)

                current_chunk = [sentences[i]]
                chunk_start_idx = sum(len(s) + 1 for s in sentences[:i])
            else:
                current_chunk.append(sentences[i])

        # 添加最后一个块
        if current_chunk:
            chunk_text = " ".join(current_chunk)
            chunk = TextChunk(
                chunk_id=f"{metadata.get('doc_id', 'doc')}_semantic_{len(chunks)}",
                content=chunk_text,
                metadata=metadata.copy(),
                start_char=chunk_start_idx,
                end_char=chunk_start_idx + len(chunk_text),
                chunk_type="semantic"
            )
            chunks.append(chunk)

        return chunks

    def _chunk_by_sections(self, text: str, metadata: Dict) -> List[TextChunk]:
        """按章节分割（针对学术论文）"""
        sections = self._detect_sections(text)

        chunks = []
        chunk_id = 0

        for section_name, section_text in sections.items():
            # 如果章节太长，进一步分割
            if len(section_text) > self.config.get("section_strategy", {}).get("max_section_length", 1000):
                # 使用固定大小分割章节内部
                section_chunks = self._chunk_by_fixed_size(
                    section_text,
                    metadata,
                    chunk_size=400,
                    chunk_overlap=50
                )

                for i, schunk in enumerate(section_chunks):
                    # 更新元数据
                    schunk.metadata["section"] = section_name
                    schunk.metadata["subsection"] = i
                    schunk.chunk_id = f"{metadata.get('doc_id', 'doc')}_{section_name}_sub{i}"
                    schunk.section = section_name

                    chunks.append(schunk)
                    chunk_id += 1
            else:
                # 直接作为单个块
                chunk = TextChunk(
                    chunk_id=f"{metadata.get('doc_id', 'doc')}_{section_name}",
                    content=section_text,
                    metadata=metadata.copy(),
                    start_char=0,  # 需要计算实际位置
                    end_char=len(section_text),
                    section=section_name,
                    chunk_type="section"
                )
                chunk.metadata["section"] = section_name
                chunks.append(chunk)
                chunk_id += 1

        return chunks

    def _detect_sections(self, text: str) -> Dict[str, str]:
        """检测论文章节"""
        section_patterns = self.config.get("section_strategy", {}).get("section_patterns", {})

        sections = {}
        current_section = "header"
        section_content = []

        lines = text.split('\n')

        for line in lines:
            line_stripped = line.strip()

            # 检查是否为新章节
            section_found = False
            for section_name, patterns in section_patterns.items():
                for pattern in patterns:
                    if re.match(pattern, line_stripped, re.IGNORECASE):
                        # 保存前一章节
                        if section_content and current_section:
                            sections[current_section] = '\n'.join(section_content)

                        # 开始新章节
                        current_section = section_name
                        section_content = [line_stripped]
                        section_found = True
                        break

                if section_found:
                    break

            if not section_found:
                section_content.append(line_stripped)

        # 添加最后一章
        if section_content and current_section:
            sections[current_section] = '\n'.join(section_content)

        return sections

    def _chunk_hierarchical(self, text: str, metadata: Dict) -> List[TextChunk]:
        """层次分割"""
        hierarchical_config = self.config.get("hierarchical_strategy", {})

        # Level 1: 文档级分割
        doc_chunks = self._chunk_by_fixed_size(
            text, metadata,
            chunk_size=hierarchical_config.get("document", 2000),
            chunk_overlap=200
        )

        all_chunks = []

        for doc_chunk in doc_chunks:
            # Level 2: 段落级分割
            paragraphs = self._split_into_paragraphs(doc_chunk.content)

            for para_idx, paragraph in enumerate(paragraphs):
                if len(paragraph) > hierarchical_config.get("paragraph", 400):
                    # Level 3: 句子级分割
                    sentences = self._split_into_sentences(paragraph)

                    current_sentences = []
                    current_length = 0

                    for sentence in sentences:
                        if current_length + len(sentence) > hierarchical_config.get("sentence", 200):
                            if current_sentences:
                                chunk_text = " ".join(current_sentences)
                                chunk = TextChunk(
                                    chunk_id=f"{doc_chunk.chunk_id}_para{para_idx}_sent{len(all_chunks)}",
                                    content=chunk_text,
                                    metadata=metadata.copy(),
                                    start_char=doc_chunk.start_char,
                                    end_char=doc_chunk.start_char + len(chunk_text),
                                    chunk_type="hierarchical_sentence"
                                )
                                chunk.metadata["hierarchy_level"] = "sentence"
                                all_chunks.append(chunk)

                            current_sentences = [sentence]
                            current_length = len(sentence)
                        else:
                            current_sentences.append(sentence)
                            current_length += len(sentence)

                    # 添加最后一部分
                    if current_sentences:
                        chunk_text = " ".join(current_sentences)
                        chunk = TextChunk(
                            chunk_id=f"{doc_chunk.chunk_id}_para{para_idx}_sent{len(all_chunks)}",
                            content=chunk_text,
                            metadata=metadata.copy(),
                            start_char=doc_chunk.start_char,
                            end_char=doc_chunk.start_char + len(chunk_text),
                            chunk_type="hierarchical_sentence"
                        )
                        chunk.metadata["hierarchy_level"] = "sentence"
                        all_chunks.append(chunk)
                else:
                    # 直接作为段落级块
                    chunk = TextChunk(
                        chunk_id=f"{doc_chunk.chunk_id}_para{para_idx}",
                        content=paragraph,
                        metadata=metadata.copy(),
                        start_char=doc_chunk.start_char,
                        end_char=doc_chunk.start_char + len(paragraph),
                        chunk_type="hierarchical_paragraph"
                    )
                    chunk.metadata["hierarchy_level"] = "paragraph"
                    all_chunks.append(chunk)

        return all_chunks

    def _chunk_recursive(self, text: str, metadata: Dict) -> List[TextChunk]:
        """递归分割"""
        separators = self.config.get("basic_strategy", {}).get("separators", ["\n\n", "\n", ". ", " ", ""])
        chunk_size = self.config.get("basic_strategy", {}).get("chunk_size", 500)

        return self._recursive_split(text, metadata, separators, chunk_size)

    def _recursive_split(self, text: str, metadata: Dict, separators: List[str], target_size: int) -> List[TextChunk]:
        """递归分割实现"""
        chunks = []

        # 尝试每个分隔符
        for separator in separators:
            if separator == "":
                # 最后的分隔符，直接分割
                chunks = self._split_by_length(text, target_size)
                break

            splits = text.split(separator)

            # 检查分割结果是否合适
            if len(splits) > 1 and all(len(s) <= target_size * 1.5 for s in splits):
                # 对每个分割部分递归处理
                for i, split in enumerate(splits):
                    if split.strip():
                        if len(split) > target_size:
                            # 继续递归分割
                            sub_chunks = self._recursive_split(
                                split, metadata, separators[separators.index(separator) + 1:], target_size
                            )
                            chunks.extend(sub_chunks)
                        else:
                            chunks.append(split)
                break

        # 转换为TextChunk对象
        text_chunks = []
        current_pos = 0

        for i, chunk_text in enumerate(chunks):
            if chunk_text.strip():
                chunk = TextChunk(
                    chunk_id=f"{metadata.get('doc_id', 'doc')}_recursive_{i}",
                    content=chunk_text.strip(),
                    metadata=metadata.copy(),
                    start_char=current_pos,
                    end_char=current_pos + len(chunk_text),
                    chunk_type="recursive"
                )
                text_chunks.append(chunk)

            current_pos += len(chunk_text) + len(separator) if i < len(chunks) - 1 else 0

        return text_chunks

    def _split_by_length(self, text: str, chunk_size: int) -> List[str]:
        """按长度分割"""
        words = text.split()
        chunks = []
        current_chunk = []
        current_length = 0

        for word in words:
            if current_length + len(word) + 1 > chunk_size:
                if current_chunk:
                    chunks.append(' '.join(current_chunk))
                current_chunk = [word]
                current_length = len(word)
            else:
                current_chunk.append(word)
                current_length += len(word) + 1

        if current_chunk:
            chunks.append(' '.join(current_chunk))

        return chunks

    def _split_into_sentences(self, text: str) -> List[str]:
        """分割成句子"""
        # 使用简单的正则表达式分割句子
        sentence_endings = r'(?<=[.!?])\s+(?=[A-Z])'
        sentences = re.split(sentence_endings, text)

        # 清理句子
        cleaned_sentences = []
        for sentence in sentences:
            sentence = sentence.strip()
            if sentence:
                cleaned_sentences.append(sentence)

        return cleaned_sentences

    def _split_into_paragraphs(self, text: str) -> List[str]:
        """分割成段落"""
        paragraphs = text.split('\n\n')

        # 清理段落
        cleaned_paragraphs = []
        for para in paragraphs:
            para = para.strip()
            if para:
                cleaned_paragraphs.append(para)

        return cleaned_paragraphs

    def _postprocess_chunks(self, chunks: List[TextChunk], metadata: Dict) -> List[TextChunk]:
        """后处理文本块"""
        processed_chunks = []

        for chunk in chunks:
            # 清理文本
            chunk.content = self._clean_chunk_text(chunk.content)

            # 跳过太短的块（除非是重要的部分）
            if len(chunk.content) < 50 and chunk.section not in ["abstract", "keywords"]:
                continue

            # 添加块级元数据
            chunk.metadata.update({
                "chunk_size": len(chunk.content),
                "word_count": len(chunk.content.split()),
                "chunk_strategy": chunk.chunk_type,
                "processing_timestamp": self._get_timestamp()
            })

            # 提取块的关键词
            chunk_keywords = self._extract_chunk_keywords(chunk.content)
            if chunk_keywords:
                chunk.metadata["chunk_keywords"] = chunk_keywords

            processed_chunks.append(chunk)

        return processed_chunks

    def _clean_chunk_text(self, text: str) -> str:
        """清理块文本"""
        # 移除多余的空白
        text = re.sub(r'\s+', ' ', text)

        # 移除孤立的字符
        text = re.sub(r'\b\w\b', '', text)

        # 确保以句子结束
        if text and text[-1] not in ['.', '!', '?', '"', "'"]:
            # 找到最后一个句子结束符
            last_period = text.rfind('.')
            last_excl = text.rfind('!')
            last_question = text.rfind('?')

            last_end = max(last_period, last_excl, last_question)

            if last_end > 0 and last_end > len(text) - 100:  # 如果不是太远
                text = text[:last_end + 1]

        return text.strip()

    def _extract_chunk_keywords(self, text: str, max_keywords: int = 5) -> List[str]:
        """提取块关键词"""
        words = re.findall(r'\b[a-zA-Z]{3,}\b', text.lower())

        # 停用词
        stopwords = set([
            'the', 'and', 'for', 'with', 'that', 'this', 'from', 'have', 'which',
            'their', 'they', 'been', 'were', 'will', 'would', 'should', 'could',
            'when', 'where', 'what', 'how', 'why', 'then', 'than', 'also', 'more'
        ])

        # 计算词频
        word_freq = {}
        for word in words:
            if word not in stopwords and len(word) > 2:
                word_freq[word] = word_freq.get(word, 0) + 1

        # 获取最频繁的词
        sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)

        return [word for word, freq in sorted_words[:max_keywords]]

    def _get_timestamp(self) -> str:
        """获取时间戳"""
        from datetime import datetime
        return datetime.now().isoformat()