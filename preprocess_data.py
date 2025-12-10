#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
批量预处理数据脚本
将 data/data_training 和 data/data_testing 目录下的 tfrecord 文件预处理为 .pkl 格式
"""
import os
import sys
from data.waymo_preprocess import extract_intersection_scenarios
from tqdm import tqdm

def preprocess_directory(input_dir, output_dir):
    """预处理目录下的所有 tfrecord 文件"""
    if not os.path.exists(input_dir):
        print(f"✗ 输入目录不存在: {input_dir}")
        return 0

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 查找所有 tfrecord 文件
    tfrecord_files = [f for f in os.listdir(input_dir) if f.endswith('.tfrecord') or '.tfrecord' in f]

    if len(tfrecord_files) == 0:
        print(f"⚠️  在 {input_dir} 中没有找到 tfrecord 文件")
        return 0

    print(f"\n找到 {len(tfrecord_files)} 个 tfrecord 文件")
    print(f"输出目录: {output_dir}")

    success_count = 0
    for tfrecord_file in tqdm(tfrecord_files, desc="预处理中"):
        input_path = os.path.join(input_dir, tfrecord_file)
        try:
            extract_intersection_scenarios(input_path, output_dir)
            success_count += 1
        except Exception as e:
            print(f"\n✗ 处理 {tfrecord_file} 时出错: {e}")
            import traceback
            traceback.print_exc()
            continue

    print(f"\n✓ 预处理完成: {success_count}/{len(tfrecord_files)} 个文件成功")
    return success_count

def main():
    """主函数"""
    print("=" * 60)
    print("批量预处理数据")
    print("=" * 60)

    # 预处理训练数据
    print("\n1. 预处理训练数据...")
    train_input_dir = 'data/data_training'
    train_output_dir = 'data/data_training'
    train_count = preprocess_directory(train_input_dir, train_output_dir)

    # 预处理测试数据
    print("\n2. 预处理测试数据...")
    test_input_dir = 'data/data_testing'
    test_output_dir = 'data/data_testing'
    test_count = preprocess_directory(test_input_dir, test_output_dir)

    print("\n" + "=" * 60)
    print("预处理总结")
    print("=" * 60)
    print(f"训练数据: {train_count} 个文件")
    print(f"测试数据: {test_count} 个文件")
    print("\n✓ 预处理完成！现在可以运行 train.py 和 test.py")

if __name__ == "__main__":
    main()

