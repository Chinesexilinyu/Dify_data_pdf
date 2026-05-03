import os
import yaml
import re
import logging
from typing import List, Dict, Any
import json
from tqdm import tqdm

logger = logging.getLogger(__name__)


def load_config(config_path: str) -> Dict:
    """加载配置文件"""
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        logger.info(f"配置文件加载成功: {config_path}")
        return config
    except Exception as e:
        logger.error(f"配置文件加载失败: {e}")
        raise


def find_pdf_files(base_dir: str, categories: List[str] = None) -> Dict[str, List[str]]:
    """
    查找PDF文件

    Args:
        base_dir: 基础目录
        categories: 类别列表

    Returns:
        Dict[类别, List[文件路径]]
    """
    if categories is None:
        categories = ["vulnerability_detection", "vulnerability_repair", "llm_security", "others"]

    pdf_files = {}

    for category in categories:
        category_path = os.path.join(base_dir, category)

        if not os.path.exists(category_path):
            logger.warning(f"类别目录不存在: {category_path}")
            pdf_files[category] = []
            continue

        # 递归查找PDF文件
        category_pdfs = []
        for root, dirs, files in os.walk(category_path):
            for file in files:
                if file.lower().endswith('.pdf'):
                    file_path = os.path.join(root, file)
                    category_pdfs.append(file_path)

        pdf_files[category] = category_pdfs
        logger.info(f"在 {category} 中找到 {len(category_pdfs)} 个PDF文件")

    return pdf_files


def process_pdf_batch(pdf_files: List[str],
                      processor_config: Dict,
                      output_dir: str,
                      batch_size: int = 10) -> List[Dict]:
    """
    批量处理PDF文件

    Args:
        pdf_files: PDF文件列表
        processor_config: 处理器配置
        output_dir: 输出目录
        batch_size: 批量大小

    Returns:
        List[Dict]: 处理结果列表
    """
    from .pdf_processor import PDFProcessor
    from .metadata_extractor import MetadataExtractor
    from .text_chunker import TextChunker
    from .post_processor import PostProcessor

    # 初始化组件
    pdf_processor = PDFProcessor(extractor=processor_config.get("extractor", "pymupdf"))
    metadata_extractor = MetadataExtractor()
    text_chunker = TextChunker(processor_config)
    post_processor = PostProcessor(processor_config)

    results = []

    # 分批处理
    for i in tqdm(range(0, len(pdf_files), batch_size), desc="处理PDF批次"):
        batch = pdf_files[i:i + batch_size]
        batch_results = []

        for pdf_path in batch:
            try:
                # 提取文本
                pages = pdf_processor.extract_text_from_pdf(pdf_path)
                full_text = "\n\n".join([pdf_processor.clean_text(page.text) for page in pages])

                # 提取元数据
                metadata = metadata_extractor.extract_from_text(full_text, pdf_path)

                # 文本分割
                chunks = text_chunker.chunk_document(
                    full_text,
                    metadata,
                    strategy=processor_config.get("chunking_strategy", "fixed_size")
                )

                # 后处理
                processed_chunks = post_processor.process_chunks(chunks, metadata)

                # 保存结果
                output_filename = os.path.basename(pdf_path).replace('.pdf', '_chunks.jsonl')
                output_path = os.path.join(output_dir, output_filename)
                post_processor.save_chunks(processed_chunks, output_path)

                result = {
                    "file": pdf_path,
                    "status": "success",
                    "chunks_count": len(processed_chunks),
                    "output_path": output_path,
                    "metadata": metadata
                }
                batch_results.append(result)

            except Exception as e:
                logger.error(f"处理文件失败 {pdf_path}: {e}")
                batch_results.append({
                    "file": pdf_path,
                    "status": "failed",
                    "error": str(e)
                })

        results.extend(batch_results)

    return results


def analyze_chunking_results(results: List[Dict]) -> Dict:
    """
    分析分割结果

    Args:
        results: 处理结果列表

    Returns:
        Dict: 分析统计
    """
    total_files = len(results)
    successful = sum(1 for r in results if r["status"] == "success")
    failed = total_files - successful

    if successful == 0:
        return {"error": "没有成功的处理结果"}

    # 收集统计信息
    chunk_counts = []
    categories = {}
    chunk_sizes = []

    for result in results:
        if result["status"] == "success":
            chunk_counts.append(result["chunks_count"])

            # 按类别统计
            category = result["metadata"].get("category", "unknown")
            categories[category] = categories.get(category, 0) + 1

    # 计算统计指标
    stats = {
        "processing_summary": {
            "total_files": total_files,
            "successful": successful,
            "failed": failed,
            "success_rate": successful / total_files if total_files > 0 else 0
        },
        "chunk_statistics": {
            "total_chunks": sum(chunk_counts),
            "avg_chunks_per_file": sum(chunk_counts) / successful if successful > 0 else 0,
            "min_chunks_per_file": min(chunk_counts) if chunk_counts else 0,
            "max_chunks_per_file": max(chunk_counts) if chunk_counts else 0,
            "median_chunks_per_file": sorted(chunk_counts)[len(chunk_counts) // 2] if chunk_counts else 0
        },
        "category_distribution": categories,
        "recommendations": []
    }

    # 生成建议
    avg_chunk_size = stats["chunk_statistics"]["avg_chunks_per_file"]
    if avg_chunk_size > 50:
        stats["recommendations"].append("平均块数较多，考虑增加chunk_size或优化分割策略")
    elif avg_chunk_size < 10:
        stats["recommendations"].append("平均块数较少，考虑减小chunk_size")

    return stats


def save_analysis_report(stats: Dict, output_path: str):
    """保存分析报告"""
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    logger.info(f"分析报告已保存到: {output_path}")

    # 打印摘要
    print("\n" + "=" * 50)
    print("文本分割分析报告")
    print("=" * 50)
    print(f"处理文件总数: {stats['processing_summary']['total_files']}")
    print(f"成功: {stats['processing_summary']['successful']}")
    print(f"失败: {stats['processing_summary']['failed']}")
    print(f"成功率: {stats['processing_summary']['success_rate']:.2%}")
    print(f"总块数: {stats['chunk_statistics']['total_chunks']}")
    print(f"平均每文件块数: {stats['chunk_statistics']['avg_chunks_per_file']:.1f}")
    print("\n类别分布:")
    for category, count in stats['category_distribution'].items():
        print(f"  {category}: {count}")

    if stats['recommendations']:
        print("\n建议:")
        for rec in stats['recommendations']:
            print(f"  • {rec}")
    print("=" * 50)