import os
import fitz  # PyMuPDF
import pdfplumber
from typing import Dict, List, Tuple, Optional
import logging
from dataclasses import dataclass
import re

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class PDFPage:
    """PDF页面数据类"""
    page_num: int
    text: str
    metadata: Dict
    images: List = None
    tables: List = None


class PDFProcessor:
    """PDF文档处理器"""

    def __init__(self, extractor: str = "pymupdf"):
        """
        初始化PDF处理器

        Args:
            extractor: PDF解析器类型 ("pymupdf" 或 "pdfplumber")
        """
        self.extractor = extractor
        self.setup_extractor()

    def setup_extractor(self):
        """设置PDF解析器"""
        if self.extractor == "pymupdf":
            logger.info("使用PyMuPDF解析器")
        elif self.extractor == "pdfplumber":
            logger.info("使用pdfplumber解析器")
        else:
            raise ValueError(f"不支持的解析器: {self.extractor}")

    def extract_text_from_pdf(self, pdf_path: str) -> List[PDFPage]:
        """
        从PDF提取文本内容

        Args:
            pdf_path: PDF文件路径

        Returns:
            List[PDFPage]: 页面数据列表
        """
        logger.info(f"处理PDF文件: {pdf_path}")

        if self.extractor == "pymupdf":
            return self._extract_with_pymupdf(pdf_path)
        else:
            return self._extract_with_pdfplumber(pdf_path)

    def _extract_with_pymupdf(self, pdf_path: str) -> List[PDFPage]:
        """使用PyMuPDF提取文本"""
        pages = []

        try:
            doc = fitz.open(pdf_path)

            for page_num in range(len(doc)):
                page = doc.load_page(page_num)

                # 提取文本
                text = page.get_text()

                # 提取元数据
                metadata = {
                    "page_num": page_num + 1,
                    "rotation": page.rotation,
                    "cropbox": str(page.cropbox),
                }

                # 提取图像（可选）
                images = self._extract_images(page)

                pages.append(PDFPage(
                    page_num=page_num + 1,
                    text=text,
                    metadata=metadata,
                    images=images
                ))

            doc.close()

        except Exception as e:
            logger.error(f"PyMuPDF解析失败: {e}")
            raise

        return pages

    def _extract_with_pdfplumber(self, pdf_path: str) -> List[PDFPage]:
        """使用pdfplumber提取文本"""
        pages = []

        try:
            with pdfplumber.open(pdf_path) as pdf:
                for page_num, page in enumerate(pdf.pages):
                    # 提取文本
                    text = page.extract_text()

                    # 提取表格
                    tables = page.extract_tables()

                    # 提取元数据
                    metadata = {
                        "page_num": page_num + 1,
                        "width": page.width,
                        "height": page.height,
                    }

                    pages.append(PDFPage(
                        page_num=page_num + 1,
                        text=text,
                        metadata=metadata,
                        tables=tables
                    ))

        except Exception as e:
            logger.error(f"pdfplumber解析失败: {e}")
            raise

        return pages

    def _extract_images(self, page) -> List:
        """提取页面中的图像（基础实现）"""
        images = []
        try:
            image_list = page.get_images(full=True)

            for img_index, img in enumerate(image_list):
                image_info = {
                    "index": img_index,
                    "xref": img[0],
                    "width": img[2],
                    "height": img[3],
                }
                images.append(image_info)

        except Exception as e:
            logger.warning(f"图像提取失败: {e}")

        return images

    def clean_text(self, text: str) -> str:
        """
        清理提取的文本

        Args:
            text: 原始文本

        Returns:
            str: 清理后的文本
        """
        if not text:
            return ""

        # 移除多余的空白字符
        text = re.sub(r'\s+', ' ', text)

        # 移除页眉页脚常见模式
        text = self._remove_header_footer(text)

        # 修复换行导致的单词分割
        text = self._fix_hyphenated_words(text)

        # 标准化标点
        text = re.sub(r'([,.;:])\s+', r'\1 ', text)

        return text.strip()

    def _remove_header_footer(self, text: str) -> str:
        """移除页眉页脚"""
        # 常见的页眉页脚模式
        patterns = [
            r'\d+\s*\n',  # 页码
            r'Proceedings of .*\n',  # 会议名称
            r'© \d+ .*\n',  # 版权信息
            r'arXiv:\d+\.\d+v\d+.*\n',  # arXiv标识
        ]

        for pattern in patterns:
            text = re.sub(pattern, '', text, flags=re.IGNORECASE)

        return text

    def _fix_hyphenated_words(self, text: str) -> str:
        """修复因换行导致的连字符分割"""
        # 匹配以连字符结尾的行
        lines = text.split('\n')
        fixed_lines = []

        i = 0
        while i < len(lines):
            line = lines[i].strip()

            # 检查是否以连字符结尾
            if line.endswith('-') and i + 1 < len(lines):
                next_line = lines[i + 1].strip()
                # 移除连字符并连接单词
                if next_line:
                    line = line[:-1] + next_line
                    i += 1

            fixed_lines.append(line)
            i += 1

        return '\n'.join(fixed_lines)