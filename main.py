#!/usr/bin/env python3
"""
网络安全论文文本分割主程序
"""

import os
import sys
import argparse
import logging
from datetime import datetime

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.utils import (
    load_config,
    find_pdf_files,
    process_pdf_batch,
    analyze_chunking_results,
    save_analysis_report
)


def setup_logging(log_dir: str = "logs"):
    """设置日志"""
    os.makedirs(log_dir, exist_ok=True)

    log_filename = f"chunking_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    log_path = os.path.join(log_dir, log_filename)

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_path, encoding='utf-8'),
            logging.StreamHandler(sys.stdout)
        ]
    )

    return logging.getLogger(__name__)


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="网络安全论文文本分割工具")
    parser.add_argument("--config", type=str, default="config/chunking_config.yaml",
                        help="配置文件路径")
    parser.add_argument("--input-dir", type=str, default="data/raw_pdfs",
                        help="PDF输入目录")
    parser.add_argument("--output-dir", type=str, default="data/processed/chunks",
                        help="输出目录")
    parser.add_argument("--categories", type=str, nargs="+",
                        default=["vulnerability_detection", "vulnerability_repair", "llm_security", "others"],
                        help="处理的类别")
    parser.add_argument("--batch-size", type=int, default=20,
                        help="批处理大小")
    parser.add_argument("--strategy", type=str, default="fixed_size",
                        choices=["fixed_size", "semantic", "section_based", "hierarchical", "recursive"],
                        help="文本分割策略")
    parser.add_argument("--test-mode", action="store_true",
                        help="测试模式（只处理前10个文件）")

    args = parser.parse_args()

    # 设置日志
    logger = setup_logging()
    logger.info("启动网络安全论文文本分割工具")
    logger.info(f"参数: {args}")

    try:
        # 加载配置
        config = load_config(args.config)
        config["chunking_strategy"] = args.strategy

        # 创建输出目录
        os.makedirs(args.output_dir, exist_ok=True)

        # 查找PDF文件
        logger.info(f"在 {args.input_dir} 中查找PDF文件...")
        pdf_files_by_category = find_pdf_files(args.input_dir, args.categories)

        # 汇总所有PDF文件
        all_pdf_files = []
        for category, files in pdf_files_by_category.items():
            logger.info(f"类别 {category}: {len(files)} 个文件")
            all_pdf_files.extend(files)

        logger.info(f"总共找到 {len(all_pdf_files)} 个PDF文件")

        if not all_pdf_files:
            logger.error("未找到PDF文件")
            return

        # 测试模式：只处理前10个文件
        if args.test_mode:
            all_pdf_files = all_pdf_files[:10]
            logger.info(f"测试模式：只处理前 {len(all_pdf_files)} 个文件")

        # 处理PDF文件
        logger.info("开始处理PDF文件...")
        results = process_pdf_batch(
            all_pdf_files,
            config,
            args.output_dir,
            batch_size=args.batch_size
        )

        # 分析结果
        logger.info("分析处理结果...")
        stats = analyze_chunking_results(results)

        # 保存分析报告
        report_path = os.path.join(args.output_dir, f"analysis_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
        save_analysis_report(stats, report_path)

        # 保存处理摘要
        summary_path = os.path.join(args.output_dir, "processing_summary.txt")
        with open(summary_path, 'w', encoding='utf-8') as f:
            f.write(f"处理时间: {datetime.now()}\n")
            f.write(f"输入目录: {args.input_dir}\n")
            f.write(f"输出目录: {args.output_dir}\n")
            f.write(f"分割策略: {args.strategy}\n")
            f.write(f"处理文件数: {len(all_pdf_files)}\n")
            f.write(f"成功: {stats['processing_summary']['successful']}\n")
            f.write(f"失败: {stats['processing_summary']['failed']}\n")
            f.write(f"生成块总数: {stats['chunk_statistics']['total_chunks']}\n")

        logger.info("处理完成！")
        logger.info(f"结果保存到: {args.output_dir}")
        logger.info(f"分析报告: {report_path}")

    except Exception as e:
        logger.error(f"处理过程中发生错误: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()