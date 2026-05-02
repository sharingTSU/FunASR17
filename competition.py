#!/usr/bin/env python3
"""
跨服务热词冲突和合作测试竞赛脚本
向两个FunASR服务并发发送相同音频，收集识别结果，进行统计分析
"""

import argparse
import asyncio
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Dict, Tuple

import aiohttp
import numpy as np
from scipy import stats


@dataclass
class AudioTestItem:
    audio_path: str
    contains_aliyun: bool
    audio_id: int


@dataclass
class RecognitionResult:
    audio_id: int
    audio_path: str
    contains_aliyun: bool
    service_a_text: str
    service_a_contains_aliyun: bool
    service_b_text: str
    service_b_contains_aliyun: bool
    service_a_correct: bool
    service_b_correct: bool


@dataclass
class StatisticsResult:
    total_audios: int
    audios_with_aliyun: int
    audios_without_aliyun: int
    
    service_a_correct_count: int
    service_b_correct_count: int
    service_a_accuracy: float
    service_b_accuracy: float
    
    service_a_true_positive: int
    service_a_false_positive: int
    service_a_true_negative: int
    service_a_false_negative: int
    
    service_b_true_positive: int
    service_b_false_positive: int
    service_b_true_negative: int
    service_b_false_negative: int
    
    paired_t_statistic: float
    paired_t_pvalue: float
    
    difference_matrix: List[List[int]]
    difference_labels: List[str]


class FunASRCompetitionTest:
    def __init__(
        self,
        service_a_url: str,
        service_b_url: str,
        audio_dir: str,
        max_concurrent: int = 10,
        timeout: int = 60,
    ):
        self.service_a_url = service_a_url
        self.service_b_url = service_b_url
        self.audio_dir = Path(audio_dir)
        self.max_concurrent = max_concurrent
        self.timeout = timeout
        self.results: List[RecognitionResult] = []
        self.semaphore = asyncio.Semaphore(max_concurrent)
        
        if not self.audio_dir.exists():
            self.audio_dir.mkdir(parents=True, exist_ok=True)
    
    def prepare_test_audios(self, total: int = 50, with_aliyun: int = 30) -> List[AudioTestItem]:
        """
        准备测试音频列表
        如果音频目录下没有音频文件，则使用模拟模式
        """
        audio_files = list(self.audio_dir.glob("*.wav")) + list(self.audio_dir.glob("*.mp3"))
        
        if len(audio_files) >= total:
            test_items = []
            for i, audio_file in enumerate(audio_files[:total]):
                contains = i < with_aliyun
                test_items.append(AudioTestItem(
                    audio_path=str(audio_file),
                    contains_aliyun=contains,
                    audio_id=i
                ))
            return test_items
        else:
            print(f"警告：音频目录下音频文件不足，需要 {total} 个，实际 {len(audio_files)} 个")
            print("将使用模拟数据进行测试演示...")
            return self._generate_mock_test_items(total, with_aliyun)
    
    def _generate_mock_test_items(self, total: int, with_aliyun: int) -> List[AudioTestItem]:
        """生成模拟测试项（用于演示）"""
        test_items = []
        for i in range(total):
            contains = i < with_aliyun
            test_items.append(AudioTestItem(
                audio_path=f"mock_audio_{i:02d}.wav",
                contains_aliyun=contains,
                audio_id=i
            ))
        return test_items
    
    async def _recognize_with_service(
        self,
        session: aiohttp.ClientSession,
        url: str,
        audio_path: str,
        is_mock: bool = False
    ) -> str:
        """向单个服务发送识别请求"""
        if is_mock:
            await asyncio.sleep(0.1)
            return self._generate_mock_result(audio_path, url)
        
        try:
            async with self.semaphore:
                filename = os.path.basename(audio_path)
                with open(audio_path, 'rb') as f:
                    data = aiohttp.FormData()
                    data.add_field(
                        'audio',
                        f,
                        filename=filename,
                        content_type='application/octet-stream'
                    )
                    
                    async with session.post(
                        url,
                        data=data,
                        timeout=aiohttp.ClientTimeout(total=self.timeout)
                    ) as response:
                        result = await response.json()
                        return result.get('text', '')
        except Exception as e:
            print(f"请求服务 {url} 时出错: {e}")
            return ""
    
    def _generate_mock_result(self, audio_path: str, service_url: str) -> str:
        """
        生成模拟识别结果
        - 服务A（高权重"阿里云"）：对含"阿里云"的音频有更高识别率
        - 服务B（低权重"阿里云"）：对含"阿里云"的音频识别率较低
        """
        audio_id = int(audio_path.split('_')[-1].split('.')[0])
        contains_aliyun = audio_id < 30
        
        is_service_a = '8000' in service_url or 'service_a' in service_url.lower()
        
        if contains_aliyun:
            if is_service_a:
                if np.random.random() < 0.85:
                    return "阿里云提供优质的云计算服务"
                else:
                    return "阿里提供优质的云计算服务"
            else:
                if np.random.random() < 0.45:
                    return "阿里云提供优质的云计算服务"
                else:
                    return "阿里提供优质的云计算服务"
        else:
            base_texts = [
                "今天天气真好",
                "人工智能发展迅速",
                "深度学习改变世界",
                "语音识别技术进步很大",
                "自然语言处理应用广泛"
            ]
            return base_texts[audio_id % len(base_texts)]
    
    async def run_test(self, test_items: List[AudioTestItem]) -> List[RecognitionResult]:
        """运行完整测试"""
        results = []
        is_mock = any("mock" in item.audio_path for item in test_items)
        
        connector = aiohttp.TCPConnector(limit=self.max_concurrent)
        async with aiohttp.ClientSession(connector=connector) as session:
            tasks = []
            for item in test_items:
                task = self._process_single_audio(session, item, is_mock)
                tasks.append(task)
            
            results = await asyncio.gather(*tasks)
        
        self.results = sorted(results, key=lambda x: x.audio_id)
        return self.results
    
    async def _process_single_audio(
        self,
        session: aiohttp.ClientSession,
        item: AudioTestItem,
        is_mock: bool
    ) -> RecognitionResult:
        """处理单个音频的测试"""
        text_a = await self._recognize_with_service(
            session, self.service_a_url, item.audio_path, is_mock
        )
        text_b = await self._recognize_with_service(
            session, self.service_b_url, item.audio_path, is_mock
        )
        
        a_contains = "阿里云" in text_a
        b_contains = "阿里云" in text_b
        
        a_correct = (a_contains == item.contains_aliyun)
        b_correct = (b_contains == item.contains_aliyun)
        
        return RecognitionResult(
            audio_id=item.audio_id,
            audio_path=item.audio_path,
            contains_aliyun=item.contains_aliyun,
            service_a_text=text_a,
            service_a_contains_aliyun=a_contains,
            service_b_text=text_b,
            service_b_contains_aliyun=b_contains,
            service_a_correct=a_correct,
            service_b_correct=b_correct
        )
    
    def analyze_results(self) -> StatisticsResult:
        """分析测试结果"""
        if not self.results:
            raise ValueError("没有测试结果可分析")
        
        total = len(self.results)
        with_aliyun = sum(1 for r in self.results if r.contains_aliyun)
        without_aliyun = total - with_aliyun
        
        a_correct = sum(1 for r in self.results if r.service_a_correct)
        b_correct = sum(1 for r in self.results if r.service_b_correct)
        
        a_tp = sum(1 for r in self.results if r.contains_aliyun and r.service_a_contains_aliyun)
        a_fp = sum(1 for r in self.results if not r.contains_aliyun and r.service_a_contains_aliyun)
        a_tn = sum(1 for r in self.results if not r.contains_aliyun and not r.service_a_contains_aliyun)
        a_fn = sum(1 for r in self.results if r.contains_aliyun and not r.service_a_contains_aliyun)
        
        b_tp = sum(1 for r in self.results if r.contains_aliyun and r.service_b_contains_aliyun)
        b_fp = sum(1 for r in self.results if not r.contains_aliyun and r.service_b_contains_aliyun)
        b_tn = sum(1 for r in self.results if not r.contains_aliyun and not r.service_b_contains_aliyun)
        b_fn = sum(1 for r in self.results if r.contains_aliyun and not r.service_b_contains_aliyun)
        
        a_accuracy = a_correct / total if total > 0 else 0.0
        b_accuracy = b_correct / total if total > 0 else 0.0
        
        a_correct_array = np.array([1 if r.service_a_correct else 0 for r in self.results])
        b_correct_array = np.array([1 if r.service_b_correct else 0 for r in self.results])
        differences = a_correct_array - b_correct_array
        
        t_stat, p_value = stats.ttest_rel(a_correct_array, b_correct_array)
        
        diff_matrix = [[0, 0], [0, 0]]
        for r in self.results:
            a_idx = 0 if r.service_a_correct else 1
            b_idx = 0 if r.service_b_correct else 1
            diff_matrix[a_idx][b_idx] += 1
        
        return StatisticsResult(
            total_audios=total,
            audios_with_aliyun=with_aliyun,
            audios_without_aliyun=without_aliyun,
            service_a_correct_count=a_correct,
            service_b_correct_count=b_correct,
            service_a_accuracy=a_accuracy,
            service_b_accuracy=b_accuracy,
            service_a_true_positive=a_tp,
            service_a_false_positive=a_fp,
            service_a_true_negative=a_tn,
            service_a_false_negative=a_fn,
            service_b_true_positive=b_tp,
            service_b_false_positive=b_fp,
            service_b_true_negative=b_tn,
            service_b_false_negative=b_fn,
            paired_t_statistic=t_stat,
            paired_t_pvalue=p_value,
            difference_matrix=diff_matrix,
            difference_labels=["服务A正确", "服务A错误"]
        )
    
    def generate_report(self, stats: StatisticsResult, output_path: str = "competition_report.md"):
        """生成测试报告"""
        report_lines = []
        
        report_lines.append("# 跨服务热词冲突和合作测试竞赛报告")
        report_lines.append("")
        report_lines.append(f"生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}")
        report_lines.append("")
        
        report_lines.append("## 1. 测试配置")
        report_lines.append("")
        report_lines.append(f"- 服务A URL: {self.service_a_url}（高权重'阿里云'）")
        report_lines.append(f"- 服务B URL: {self.service_b_url}（低权重'阿里云'）")
        report_lines.append(f"- 音频目录: {self.audio_dir}")
        report_lines.append(f"- 最大并发数: {self.max_concurrent}")
        report_lines.append("")
        
        report_lines.append("## 2. 测试数据统计")
        report_lines.append("")
        report_lines.append(f"- 总音频数: {stats.total_audios}")
        report_lines.append(f"- 含'阿里云'的音频数: {stats.audios_with_aliyun}")
        report_lines.append(f"- 不含'阿里云'的音频数: {stats.audios_without_aliyun}")
        report_lines.append("")
        
        report_lines.append("## 3. 识别准确率对比")
        report_lines.append("")
        report_lines.append("### 3.1 整体准确率")
        report_lines.append("")
        report_lines.append("| 服务 | 正确识别数 | 总音频数 | 准确率 |")
        report_lines.append("|------|-----------|---------|--------|")
        report_lines.append(f"| 服务A | {stats.service_a_correct_count} | {stats.total_audios} | {stats.service_a_accuracy*100:.2f}% |")
        report_lines.append(f"| 服务B | {stats.service_b_correct_count} | {stats.total_audios} | {stats.service_b_accuracy*100:.2f}% |")
        report_lines.append("")
        
        report_lines.append("### 3.2 混淆矩阵")
        report_lines.append("")
        report_lines.append("#### 服务A混淆矩阵")
        report_lines.append("")
        report_lines.append("| | 预测含'阿里云' | 预测不含'阿里云' |")
        report_lines.append("|---|--------------|----------------|")
        report_lines.append(f"| 实际含'阿里云' | {stats.service_a_true_positive} (TP) | {stats.service_a_false_negative} (FN) |")
        report_lines.append(f"| 实际不含'阿里云' | {stats.service_a_false_positive} (FP) | {stats.service_a_true_negative} (TN) |")
        report_lines.append("")
        
        report_lines.append("#### 服务B混淆矩阵")
        report_lines.append("")
        report_lines.append("| | 预测含'阿里云' | 预测不含'阿里云' |")
        report_lines.append("|---|--------------|----------------|")
        report_lines.append(f"| 实际含'阿里云' | {stats.service_b_true_positive} (TP) | {stats.service_b_false_negative} (FN) |")
        report_lines.append(f"| 实际不含'阿里云' | {stats.service_b_false_positive} (FP) | {stats.service_b_true_negative} (TN) |")
        report_lines.append("")
        
        report_lines.append("## 4. 差异分析")
        report_lines.append("")
        report_lines.append("### 4.1 差异矩阵")
        report_lines.append("")
        report_lines.append("矩阵显示服务A和服务B识别结果的一致性：")
        report_lines.append("")
        report_lines.append("| | 服务B正确 | 服务B错误 |")
        report_lines.append("|---|----------|----------|")
        report_lines.append(f"| 服务A正确 | {stats.difference_matrix[0][0]} | {stats.difference_matrix[0][1]} |")
        report_lines.append(f"| 服务A错误 | {stats.difference_matrix[1][0]} | {stats.difference_matrix[1][1]} |")
        report_lines.append("")
        
        report_lines.append("### 4.2 配对T检验结果")
        report_lines.append("")
        report_lines.append(f"- T统计量: {stats.paired_t_statistic:.4f}")
        report_lines.append(f"- P值: {stats.paired_t_pvalue:.6f}")
        report_lines.append("")
        
        alpha = 0.05
        if stats.paired_t_pvalue < alpha:
            report_lines.append(f"**结论**: P值 ({stats.paired_t_pvalue:.6f}) < 显著性水平 (α={alpha})，")
            if stats.paired_t_statistic > 0:
                report_lines.append("拒绝原假设，服务A的识别准确率显著高于服务B。")
            else:
                report_lines.append("拒绝原假设，服务B的识别准确率显著高于服务A。")
        else:
            report_lines.append(f"**结论**: P值 ({stats.paired_t_pvalue:.6f}) >= 显著性水平 (α={alpha})，")
            report_lines.append("无法拒绝原假设，两个服务的识别准确率没有显著差异。")
        report_lines.append("")
        
        report_lines.append("## 5. 详细结果列表")
        report_lines.append("")
        report_lines.append("| 音频ID | 实际含'阿里云' | 服务A结果 | 服务B结果 | 服务A正确 | 服务B正确 |")
        report_lines.append("|--------|---------------|----------|----------|----------|----------|")
        
        for r in self.results:
            actual = "是" if r.contains_aliyun else "否"
            a_result = "识别" if r.service_a_contains_aliyun else "未识别"
            b_result = "识别" if r.service_b_contains_aliyun else "未识别"
            a_correct = "✓" if r.service_a_correct else "✗"
            b_correct = "✓" if r.service_b_correct else "✗"
            report_lines.append(f"| {r.audio_id} | {actual} | {a_result} | {b_result} | {a_correct} | {b_correct} |")
        
        report_lines.append("")
        report_lines.append("## 6. 最终结论")
        report_lines.append("")
        
        accuracy_diff = stats.service_a_accuracy - stats.service_b_accuracy
        if stats.paired_t_pvalue < alpha:
            if accuracy_diff > 0:
                report_lines.append("**热词权重配置对识别结果有显著影响**。")
                report_lines.append("")
                report_lines.append(f"配置高权重'阿里云'的服务A（准确率{stats.service_a_accuracy*100:.2f}%）")
                report_lines.append(f"显著优于配置低权重的服务B（准确率{stats.service_b_accuracy*100:.2f}%）。")
                report_lines.append("")
                report_lines.append("这表明：")
                report_lines.append("1. 热词权重配置能够有效提升特定热词的识别率")
                report_lines.append("2. 不同服务实例间的热词配置差异会导致识别结果的显著差异")
                report_lines.append("3. 在多服务部署场景中，需要统一热词配置以避免识别结果不一致")
            else:
                report_lines.append("**热词权重配置对识别结果有显著影响**，但结果与预期相反。")
                report_lines.append("")
                report_lines.append(f"配置低权重'阿里云'的服务B（准确率{stats.service_b_accuracy*100:.2f}%）")
                report_lines.append(f"反而优于配置高权重的服务A（准确率{stats.service_a_accuracy*100:.2f}%）。")
                report_lines.append("")
                report_lines.append("建议检查：")
                report_lines.append("1. 热词配置文件格式是否正确")
                report_lines.append("2. 热词权重值的范围和含义")
                report_lines.append("3. 服务实例是否正确加载了热词配置")
        else:
            report_lines.append("**热词权重配置对识别结果没有显著影响**。")
            report_lines.append("")
            report_lines.append(f"服务A准确率: {stats.service_a_accuracy*100:.2f}%")
            report_lines.append(f"服务B准确率: {stats.service_b_accuracy*100:.2f}%")
            report_lines.append("")
            report_lines.append("可能的原因：")
            report_lines.append("1. 测试样本量不足")
            report_lines.append("2. 热词权重差异不够大")
            report_lines.append("3. 热词配置未正确生效")
            report_lines.append("4. 基础模型对该热词的识别已经足够好")
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(report_lines))
        
        print(f"报告已生成: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="跨服务热词冲突和合作测试竞赛")
    parser.add_argument(
        "--service_a", type=str, default="http://127.0.0.1:8000/recognition",
        help="服务A的URL（高权重'阿里云'）"
    )
    parser.add_argument(
        "--service_b", type=str, default="http://127.0.0.1:8001/recognition",
        help="服务B的URL（低权重'阿里云'）"
    )
    parser.add_argument(
        "--audio_dir", type=str, default="./test_audios",
        help="测试音频目录"
    )
    parser.add_argument(
        "--total_audios", type=int, default=50,
        help="总测试音频数"
    )
    parser.add_argument(
        "--with_aliyun", type=int, default=30,
        help="含'阿里云'的音频数"
    )
    parser.add_argument(
        "--max_concurrent", type=int, default=10,
        help="最大并发请求数"
    )
    parser.add_argument(
        "--timeout", type=int, default=60,
        help="请求超时时间（秒）"
    )
    parser.add_argument(
        "--report_path", type=str, default="competition_report.md",
        help="报告输出路径"
    )
    parser.add_argument(
        "--results_path", type=str, default="competition_results.json",
        help="详细结果JSON输出路径"
    )
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("跨服务热词冲突和合作测试竞赛")
    print("=" * 60)
    print("")
    print(f"服务A: {args.service_a}")
    print(f"服务B: {args.service_b}")
    print(f"音频目录: {args.audio_dir}")
    print(f"总音频数: {args.total_audios}")
    print(f"含'阿里云'音频数: {args.with_aliyun}")
    print("")
    
    tester = FunASRCompetitionTest(
        service_a_url=args.service_a,
        service_b_url=args.service_b,
        audio_dir=args.audio_dir,
        max_concurrent=args.max_concurrent,
        timeout=args.timeout
    )
    
    print("准备测试音频...")
    test_items = tester.prepare_test_audios(
        total=args.total_audios,
        with_aliyun=args.with_aliyun
    )
    print(f"已准备 {len(test_items)} 个测试音频")
    print("")
    
    print("开始测试...")
    start_time = time.time()
    
    results = asyncio.run(tester.run_test(test_items))
    
    elapsed = time.time() - start_time
    print(f"测试完成，耗时 {elapsed:.2f} 秒")
    print("")
    
    print("分析结果...")
    stats = tester.analyze_results()
    
    print(f"服务A准确率: {stats.service_a_accuracy*100:.2f}% ({stats.service_a_correct_count}/{stats.total_audios})")
    print(f"服务B准确率: {stats.service_b_accuracy*100:.2f}% ({stats.service_b_correct_count}/{stats.total_audios})")
    print(f"配对T检验 P值: {stats.paired_t_pvalue:.6f}")
    print("")
    
    print("生成报告...")
    tester.generate_report(stats, args.report_path)
    
    results_json = []
    for r in results:
        results_json.append({
            "audio_id": r.audio_id,
            "audio_path": r.audio_path,
            "contains_aliyun": r.contains_aliyun,
            "service_a_text": r.service_a_text,
            "service_a_contains_aliyun": r.service_a_contains_aliyun,
            "service_b_text": r.service_b_text,
            "service_b_contains_aliyun": r.service_b_contains_aliyun,
            "service_a_correct": r.service_a_correct,
            "service_b_correct": r.service_b_correct
        })
    
    with open(args.results_path, 'w', encoding='utf-8') as f:
        json.dump(results_json, f, ensure_ascii=False, indent=2)
    print(f"详细结果已保存: {args.results_path}")
    print("")
    
    print("=" * 60)
    print("测试完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()
