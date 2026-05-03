#!/usr/bin/env python3
"""
将本地JSONL格式的论文文本块数据，转换为Dify知识库批量导入所需的JSON格式。
输入：多个JSONL文件（每个文件对应一篇论文）
输出：单个Dify兼容的JSON文件
"""

import json
import os
import glob
from datetime import datetime
from tqdm import tqdm  # 用于显示进度条，可通过 pip install tqdm 安装


def convert_chunk_to_dify_format(chunk_data, file_index, chunk_index):
    """
    将单个文本块数据转换为Dify要求的格式。

    Args:
        chunk_data: 从JSONL中读取的单个字典对象
        file_index: 原文件序号（用于生成唯一名称）
        chunk_index: 块序号（用于生成唯一名称）

    Returns:
        dict: Dify格式的文档字典
    """
    # 获取原始元数据，避免直接修改原数据
    original_metadata = chunk_data.get("metadata", {})

    # --- 构建Dify必需的'name'字段 ---
    # 规则：优先使用论文标题 + 块序号，若无则使用文件名
    paper_title = original_metadata.get("title", f"论文_{file_index}")
    # 清理标题中的非法文件名字符（如有）
    safe_title = "".join(c for c in paper_title if c.isalnum() or c in (' ', '-', '_')).strip()
    if not safe_title:
        safe_title = f"论文_{file_index}"

    # --- 构建Dify格式 ---
    dify_doc = {
        # 1. Dify必需字段：知识片段的显示名称
        "name": f"{safe_title}_片段{chunk_index}",

        # 2. Dify必需字段：知识内容的核心文本
        "text": chunk_data.get("content", ""),

        # 3. 自定义元数据：将原始所有元数据并入，便于后续在Dify中过滤检索
        "metadata": {
            # 保留原始的所有元数据
            **original_metadata,

            # 特别保留网络安全相关的元数据（如果存在）
            **original_metadata.get("security_metadata", {}),

            # 添加处理过程信息（便于追溯）
            "conversion_time": datetime.now().isoformat(),
            "original_chunk_id": chunk_data.get("chunk_id", ""),
            "source_file_index": file_index
        }
    }

    # 清理：移除可能嵌套的security_metadata（因为已展开）
    if "security_metadata" in dify_doc["metadata"]:
        dify_doc["metadata"].pop("security_metadata")

    return dify_doc


def process_all_jsonl_files(input_pattern, output_path):
    """
    处理所有匹配的JSONL文件，并输出为Dify格式。

    Args:
        input_pattern: 输入文件的路径模式（如"./data/processed/chunks/*.jsonl"）
        output_path: 输出JSON文件的路径
    """
    # 1. 查找所有输入文件
    input_files = sorted(glob.glob(input_pattern))
    if not input_files:
        print(f"❌ 未找到匹配的文件: {input_pattern}")
        return

    print(f"📁 找到 {len(input_files)} 个JSONL文件，开始转换...")

    # 2. 准备存储所有转换后的文档
    all_dify_documents = []
    processed_file_count = 0
    total_chunks_converted = 0

    # 3. 遍历每个文件（使用tqdm显示进度条）
    for file_idx, file_path in enumerate(tqdm(input_files, desc="转换文件中")):
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                file_chunks = []
                # 读取文件中的每一行（每行是一个JSON对象）
                for line_idx, line in enumerate(f):
                    line = line.strip()
                    if not line:
                        continue

                    try:
                        chunk_data = json.loads(line)
                        # 转换为Dify格式
                        dify_doc = convert_chunk_to_dify_format(
                            chunk_data,
                            file_idx,
                            line_idx
                        )
                        file_chunks.append(dify_doc)
                        total_chunks_converted += 1
                    except json.JSONDecodeError as e:
                        print(f"  警告：文件 {os.path.basename(file_path)} 第{line_idx + 1}行JSON解析失败: {e}")
                        continue

                # 将该文件的所有块加入总列表
                all_dify_documents.extend(file_chunks)
                processed_file_count += 1

        except Exception as e:
            print(f"❌ 处理文件 {file_path} 时出错: {e}")
            continue

    # 4. 构建Dify批量导入所需的最终格式
    # Dify API要求一个包含所有文档的列表
    output_data = all_dify_documents  # 直接使用文档列表

    # 5. 写入输出文件
    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)

        # 6. 打印详细的转换摘要
        print("\n" + "=" * 50)
        print("✅ 转换完成！")
        print("=" * 50)
        print(f"📊 转换摘要:")
        print(f"   - 处理的输入文件数: {processed_file_count}/{len(input_files)}")
        print(f"   - 生成的Dify文档总数: {total_chunks_converted}")
        print(f"   - 输出文件路径: {os.path.abspath(output_path)}")
        print(f"   - 输出文件大小: {os.path.getsize(output_path) / 1024 / 1024:.2f} MB")

        # 显示前3个文档的结构示例
        if all_dify_documents:
            print(f"\n📋 输出文件结构示例（前3个文档）:")
            for i in range(min(3, len(all_dify_documents))):
                doc = all_dify_documents[i]
                print(f"\n  文档 {i + 1}:")
                print(f"    name: {doc['name']}")
                print(f"    text预览: {doc['text'][:80]}...")
                print(f"    metadata键: {list(doc['metadata'].keys())}")

    except Exception as e:
        print(f"❌ 写入输出文件失败: {e}")
        return

    # 7. 生成辅助的元数据统计文件（可选，用于分析）
    generate_metadata_report(all_dify_documents, output_path)


def generate_metadata_report(documents, output_path):
    """生成元数据统计报告，帮助了解数据特征"""
    if not documents:
        return

    # 统计各类别分布
    category_counter = {}
    year_counter = {}
    security_techniques = set()

    for doc in documents:
        meta = doc.get("metadata", {})

        # 统计类别
        category = meta.get("category", "unknown")
        category_counter[category] = category_counter.get(category, 0) + 1

        # 统计年份
        year = meta.get("year")
        if year:
            year_counter[str(year)] = year_counter.get(str(year), 0) + 1

        # 收集安全技术关键词
        techniques = meta.get("techniques", [])
        if isinstance(techniques, list):
            security_techniques.update(techniques)

    # 生成报告文件
    report_path = os.path.join(
        os.path.dirname(output_path),
        "conversion_report.txt"
    )

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("Dify数据转换统计报告\n")
        f.write("=" * 40 + "\n")
        f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"总文档数: {len(documents)}\n\n")

        f.write("📈 类别分布:\n")
        for cat, count in sorted(category_counter.items(), key=lambda x: x[1], reverse=True):
            f.write(f"  {cat}: {count} 篇 ({count / len(documents) * 100:.1f}%)\n")

        f.write(f"\n📅 年份分布 (共{len(year_counter)}个不同年份):\n")
        for year, count in sorted(year_counter.items(), key=lambda x: x[0], reverse=True):
            f.write(f"  {year}: {count} 篇\n")

        f.write(f"\n🛡️ 涉及的安全技术 (共{len(security_techniques)}种):\n")
        for tech in sorted(security_techniques):
            f.write(f"  - {tech}\n")

    print(f"📈 详细统计报告已生成: {report_path}")


def main():
    """主函数：配置路径并执行转换"""
    # ============ 配置区 ============
    # 输入文件路径模式（支持通配符*）
    # 示例：假设您的200个JSONL文件都在 ./data/processed/chunks/ 目录下
    INPUT_FILES_PATTERN = "./data/processed/chunks/*.jsonl"

    # 输出文件路径
    OUTPUT_FILE_PATH = "./data/dify_ready_documents.json"
    # ================================

    print("🔧 Dify知识库数据转换工具")
    print("=" * 50)

    # 检查输入文件是否存在
    sample_files = glob.glob(INPUT_FILES_PATTERN)[:3]
    if not sample_files:
        print(f"⚠️  警告：未找到匹配的输入文件。")
        print(f"   当前配置的搜索路径是: {INPUT_FILES_PATTERN}")
        print(f"   请确认：")
        print(f"   1. 路径中的目录是否存在")
        print(f"   2. 文件名后缀是否为 .jsonl")
        print(f"   3. 路径分隔符是否正确（Windows使用反斜杠）")
        return

    print(f"输入模式: {INPUT_FILES_PATTERN}")
    print(f"输出文件: {OUTPUT_FILE_PATH}")
    print(f"示例文件（前3个）:")
    for f in sample_files:
        print(f"  - {os.path.basename(f)}")
    print()

    # 执行转换
    process_all_jsonl_files(INPUT_FILES_PATTERN, OUTPUT_FILE_PATH)

    # 下一步提示
    print("\n🎯 下一步操作建议:")
    print("1. 检查上面的输出文件结构示例，确保格式正确")
    print(f"2. 使用上一步提供的 import_to_dify.py 脚本，将 {OUTPUT_FILE_PATH} 导入Dify")
    print("3. 或在Dify控制台手动上传该JSON文件")


if __name__ == "__main__":
    # 如果需要，安装进度条库: pip install tqdm
    main()