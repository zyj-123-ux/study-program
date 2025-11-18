#!/usr/bin/env python
# -*- coding: utf-8 -*-


import numpy as np
import pandas as pd
import yaml
from pathlib import Path
from typing import Dict, List, Tuple
import json
from tqdm import tqdm
import random

from decision_ml_model import (
    DecisionMLModel,
    YOLODetectionInput,
    EnvironmentalInput
)


class DecisionDatasetGenerator:
    """决策模型数据集生成器"""
    
    def __init__(self, config_path: str = "decision_model_config.yaml"):
        """
        初始化数据集生成器
        
        Args:
            config_path: 配置文件路径
        """
        # 加载配置
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        
        # 加载病害信息
        with open('pepper_disease.yaml', 'r', encoding='utf-8') as f:
            disease_config = yaml.safe_load(f)
        self.disease_names = disease_config['names']
        
        # 初始化决策模型（用于生成标注）
        self.decision_model = DecisionMLModel(config_path)
        
        print(f"✓ 数据集生成器初始化完成")
        print(f"  病害类别数: {len(self.disease_names)}")
    
    def generate_synthetic_yolo_detection(self, disease_id: int = None) -> YOLODetectionInput:
        """
        生成合成的YOLO检测结果
        
        Args:
            disease_id: 指定病害ID，如果为None则随机选择
            
        Returns:
            YOLO检测输入
        """
        # 随机选择病害
        if disease_id is None:
            disease_id = random.randint(0, len(self.disease_names) - 1)
        
        disease_type = self.disease_names[disease_id]
        
        # 模拟检测参数（使用真实的分布）
        confidence = np.random.beta(8, 2)  # 偏向高置信度
        
        # 病斑数量（泊松分布）
        lesion_count = int(np.random.poisson(lam=12) + 1)
        lesion_count = min(lesion_count, 100)
        
        # 病斑总面积占比（与数量相关）
        base_area_ratio = np.random.beta(2, 8)  # 偏向低面积
        area_ratio = min(base_area_ratio * (1 + lesion_count / 100), 0.95)
        
        # 平均病斑大小
        avg_lesion_size = (area_ratio / max(lesion_count, 1)) * 10000 * np.random.uniform(0.8, 1.2)
        
        # 边界框坐标（随机）
        x1 = random.randint(50, 300)
        y1 = random.randint(50, 300)
        x2 = x1 + random.randint(100, 400)
        y2 = y1 + random.randint(100, 400)
        
        return YOLODetectionInput(
            disease_type=disease_type,
            disease_id=disease_id,
            confidence=confidence,
            lesion_count=lesion_count,
            total_area_ratio=area_ratio,
            avg_lesion_size=avg_lesion_size,
            bbox_coords=[x1, y1, x2, y2]
        )
    
    def generate_synthetic_environmental(self, season: str = None) -> EnvironmentalInput:
        """
        生成合成的环境信息
        
        Args:
            season: 季节（春/夏/秋/冬），如果为None则随机选择
            
        Returns:
            环境输入
        """
        # 生长期
        growth_stages = ['苗期', '生长期', '开花期', '结果期']
        growth_stage = random.choice(growth_stages)
        
        # 根据季节生成温湿度
        if season is None:
            season = random.choice(['春', '夏', '秋', '冬'])
        
        if season == '春':
            temperature = np.random.normal(20, 3)
            humidity = np.random.normal(65, 10)
        elif season == '夏':
            temperature = np.random.normal(28, 4)
            humidity = np.random.normal(75, 12)
        elif season == '秋':
            temperature = np.random.normal(22, 3)
            humidity = np.random.normal(70, 10)
        else:  # 冬
            temperature = np.random.normal(15, 3)
            humidity = np.random.normal(60, 10)
        
        # 限制范围
        temperature = np.clip(temperature, 10, 40)
        humidity = np.clip(humidity, 30, 100)
        
        return EnvironmentalInput(
            growth_stage=growth_stage,
            temperature=temperature,
            humidity=humidity
        )
    
    def generate_expert_label(
        self,
        yolo_input: YOLODetectionInput,
        env_input: EnvironmentalInput
    ) -> Dict:
        """
        使用专家规则生成标注数据
        
        Args:
            yolo_input: YOLO检测输入
            env_input: 环境输入
            
        Returns:
            标注数据字典
        """
        # 使用决策模型的专家规则
        decision = self.decision_model.predict(
            yolo_input,
            env_input,
            use_ml=False  # 仅使用专家规则
        )
        
        return {
            'drug_a_dosage': decision.drug_a_dosage,
            'drug_b_dosage': decision.drug_b_dosage,
            'drug_c_dosage': decision.drug_c_dosage,
            'total_dosage': decision.total_dosage,
            'expected_efficacy': decision.expected_efficacy,
            'control_rate': decision.control_rate,
            'recurrence_rate': decision.recurrence_rate,
            'yield_impact': decision.yield_impact,
            'recovery_days': decision.recovery_days
        }
    
    def add_noise_to_label(self, label: Dict, noise_level: float = 0.1) -> Dict:
        """
        向标注数据添加噪声（模拟专家差异）
        
        Args:
            label: 原始标注
            noise_level: 噪声水平（0-1）
            
        Returns:
            添加噪声后的标注
        """
        noisy_label = label.copy()
        
        for key in ['drug_a_dosage', 'drug_b_dosage', 'drug_c_dosage', 'expected_efficacy']:
            if key in noisy_label:
                noise = np.random.normal(0, noise_level * noisy_label[key])
                noisy_label[key] = max(0, noisy_label[key] + noise)
        
        # 重新计算总量
        noisy_label['total_dosage'] = (
            noisy_label['drug_a_dosage'] +
            noisy_label['drug_b_dosage'] +
            noisy_label['drug_c_dosage']
        )
        
        return noisy_label
    
    def generate_dataset(
        self,
        num_samples: int = 10000,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        noise_level: float = 0.05,
        save_dir: str = "decision_dataset"
    ) -> Dict[str, pd.DataFrame]:
        """
        生成完整数据集
        
        Args:
            num_samples: 样本数量
            train_ratio: 训练集比例
            val_ratio: 验证集比例
            test_ratio: 测试集比例
            noise_level: 标注噪声水平
            save_dir: 保存目录
            
        Returns:
            包含train/val/test的数据集字典
        """
        print(f"\n{'=' * 70}")
        print(f"生成决策模型数据集")
        print(f"{'=' * 70}")
        print(f"样本数量: {num_samples}")
        print(f"数据划分: 训练 {train_ratio:.0%} / 验证 {val_ratio:.0%} / 测试 {test_ratio:.0%}")
        print(f"噪声水平: {noise_level:.1%}")
        
        # 创建保存目录
        save_path = Path(save_dir)
        save_path.mkdir(exist_ok=True, parents=True)
        
        # 生成数据
        dataset = []
        
        print(f"\n⏳ 正在生成数据...")
        for i in tqdm(range(num_samples)):
            # 生成输入
            yolo_input = self.generate_synthetic_yolo_detection()
            env_input = self.generate_synthetic_environmental()
            
            # 生成标注
            label = self.generate_expert_label(yolo_input, env_input)
            
            # 添加噪声
            if noise_level > 0:
                label = self.add_noise_to_label(label, noise_level)
            
            # 构造样本
            sample = {
                # 输入特征
                'disease_type': yolo_input.disease_type,
                'disease_id': yolo_input.disease_id,
                'confidence': yolo_input.confidence,
                'lesion_count': yolo_input.lesion_count,
                'total_area_ratio': yolo_input.total_area_ratio,
                'avg_lesion_size': yolo_input.avg_lesion_size,
                'growth_stage': env_input.growth_stage,
                'temperature': env_input.temperature,
                'humidity': env_input.humidity,
                
                # 标注（输出）
                'drug_a_dosage': label['drug_a_dosage'],
                'drug_b_dosage': label['drug_b_dosage'],
                'drug_c_dosage': label['drug_c_dosage'],
                'total_dosage': label['total_dosage'],
                'expected_efficacy': label['expected_efficacy'],
                'control_rate': label['control_rate'],
                'recurrence_rate': label['recurrence_rate'],
                'yield_impact': label['yield_impact'],
                'recovery_days': label['recovery_days']
            }
            
            dataset.append(sample)
        
        # 转换为DataFrame
        df = pd.DataFrame(dataset)
        
        # 划分数据集
        print(f"\n⏳ 划分数据集...")
        
        # 打乱数据
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)
        
        # 计算分割点
        train_size = int(num_samples * train_ratio)
        val_size = int(num_samples * val_ratio)
        
        train_df = df[:train_size]
        val_df = df[train_size:train_size + val_size]
        test_df = df[train_size + val_size:]
        
        # 保存数据集
        print(f"\n⏳ 保存数据集...")
        
        train_df.to_csv(save_path / "train.csv", index=False, encoding='utf-8')
        val_df.to_csv(save_path / "val.csv", index=False, encoding='utf-8')
        test_df.to_csv(save_path / "test.csv", index=False, encoding='utf-8')
        
        # 保存数据集元信息
        metadata = {
            'total_samples': num_samples,
            'train_samples': len(train_df),
            'val_samples': len(val_df),
            'test_samples': len(test_df),
            'num_diseases': len(self.disease_names),
            'disease_names': self.disease_names,
            'input_features': list(df.columns[:9]),
            'output_labels': list(df.columns[9:]),
            'noise_level': noise_level,
            'generation_date': pd.Timestamp.now().isoformat()
        }
        
        with open(save_path / "metadata.json", 'w', encoding='utf-8') as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
        
        # 生成统计报告
        self._generate_statistics_report(train_df, val_df, test_df, save_path)
        
        print(f"\n✓ 数据集生成完成!")
        print(f"  训练集: {len(train_df)} 样本")
        print(f"  验证集: {len(val_df)} 样本")
        print(f"  测试集: {len(test_df)} 样本")
        print(f"  保存路径: {save_path.absolute()}")
        
        return {
            'train': train_df,
            'val': val_df,
            'test': test_df
        }
    
    def _generate_statistics_report(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
        save_path: Path
    ):
        """生成数据集统计报告"""
        report_lines = []
        
        report_lines.append("=" * 70)
        report_lines.append("数据集统计报告")
        report_lines.append("=" * 70)
        
        # 数据集规模
        report_lines.append("\n## 数据集规模")
        report_lines.append(f"训练集: {len(train_df)} 样本")
        report_lines.append(f"验证集: {len(val_df)} 样本")
        report_lines.append(f"测试集: {len(test_df)} 样本")
        report_lines.append(f"总计: {len(train_df) + len(val_df) + len(test_df)} 样本")
        
        # 病害分布
        report_lines.append("\n## 病害类型分布（训练集）")
        disease_dist = train_df['disease_type'].value_counts()
        for disease, count in disease_dist.items():
            percentage = count / len(train_df) * 100
            report_lines.append(f"  {disease}: {count} ({percentage:.1f}%)")
        
        # 生长期分布
        report_lines.append("\n## 生长期分布（训练集）")
        stage_dist = train_df['growth_stage'].value_counts()
        for stage, count in stage_dist.items():
            percentage = count / len(train_df) * 100
            report_lines.append(f"  {stage}: {count} ({percentage:.1f}%)")
        
        # 输入特征统计
        report_lines.append("\n## 输入特征统计（训练集）")
        input_features = [
            'confidence', 'lesion_count', 'total_area_ratio',
            'avg_lesion_size', 'temperature', 'humidity'
        ]
        
        for feature in input_features:
            stats = train_df[feature].describe()
            report_lines.append(f"\n### {feature}")
            report_lines.append(f"  均值: {stats['mean']:.2f}")
            report_lines.append(f"  标准差: {stats['std']:.2f}")
            report_lines.append(f"  最小值: {stats['min']:.2f}")
            report_lines.append(f"  最大值: {stats['max']:.2f}")
        
        # 输出标签统计
        report_lines.append("\n## 输出标签统计（训练集）")
        output_labels = [
            'drug_a_dosage', 'drug_b_dosage', 'drug_c_dosage',
            'total_dosage', 'expected_efficacy'
        ]
        
        for label in output_labels:
            stats = train_df[label].describe()
            report_lines.append(f"\n### {label}")
            report_lines.append(f"  均值: {stats['mean']:.2f}")
            report_lines.append(f"  标准差: {stats['std']:.2f}")
            report_lines.append(f"  最小值: {stats['min']:.2f}")
            report_lines.append(f"  最大值: {stats['max']:.2f}")
        
        # 保存报告
        report_text = "\n".join(report_lines)
        with open(save_path / "statistics_report.txt", 'w', encoding='utf-8') as f:
            f.write(report_text)
        
        print(f"\n✓ 统计报告已保存: {save_path / 'statistics_report.txt'}")
    
    def visualize_dataset(self, df: pd.DataFrame, save_path: Path):
        """可视化数据集分布"""
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns
            
            plt.rcParams['font.sans-serif'] = ['SimHei']  # 中文字体
            plt.rcParams['axes.unicode_minus'] = False
            
            fig, axes = plt.subplots(3, 3, figsize=(15, 12))
            fig.suptitle('数据集分布可视化', fontsize=16)
            
            # 1. 病害类型分布
            ax = axes[0, 0]
            disease_counts = df['disease_type'].value_counts()
            disease_counts.plot(kind='bar', ax=ax)
            ax.set_title('病害类型分布')
            ax.set_xlabel('病害类型')
            ax.set_ylabel('样本数')
            ax.tick_params(axis='x', rotation=45)
            
            # 2. 生长期分布
            ax = axes[0, 1]
            stage_counts = df['growth_stage'].value_counts()
            stage_counts.plot(kind='pie', ax=ax, autopct='%1.1f%%')
            ax.set_title('生长期分布')
            
            # 3. 置信度分布
            ax = axes[0, 2]
            ax.hist(df['confidence'], bins=30, edgecolor='black')
            ax.set_title('检测置信度分布')
            ax.set_xlabel('置信度')
            ax.set_ylabel('频数')
            
            # 4. 病斑数量分布
            ax = axes[1, 0]
            ax.hist(df['lesion_count'], bins=30, edgecolor='black')
            ax.set_title('病斑数量分布')
            ax.set_xlabel('病斑数量')
            ax.set_ylabel('频数')
            
            # 5. 病斑面积占比分布
            ax = axes[1, 1]
            ax.hist(df['total_area_ratio'], bins=30, edgecolor='black')
            ax.set_title('病斑面积占比分布')
            ax.set_xlabel('面积占比')
            ax.set_ylabel('频数')
            
            # 6. 温度分布
            ax = axes[1, 2]
            ax.hist(df['temperature'], bins=30, edgecolor='black')
            ax.set_title('温度分布')
            ax.set_xlabel('温度 (℃)')
            ax.set_ylabel('频数')
            
            # 7. 药剂剂量分布
            ax = axes[2, 0]
            ax.hist(df['drug_a_dosage'], bins=30, alpha=0.5, label='药剂A', edgecolor='black')
            ax.hist(df['drug_b_dosage'], bins=30, alpha=0.5, label='药剂B', edgecolor='black')
            ax.hist(df['drug_c_dosage'], bins=30, alpha=0.5, label='药剂C', edgecolor='black')
            ax.set_title('药剂剂量分布')
            ax.set_xlabel('剂量 (ml/亩)')
            ax.set_ylabel('频数')
            ax.legend()
            
            # 8. 总施药量分布
            ax = axes[2, 1]
            ax.hist(df['total_dosage'], bins=30, edgecolor='black')
            ax.set_title('总施药量分布')
            ax.set_xlabel('总剂量 (ml/亩)')
            ax.set_ylabel('频数')
            
            # 9. 预期效果分布
            ax = axes[2, 2]
            ax.hist(df['expected_efficacy'], bins=30, edgecolor='black')
            ax.set_title('预期效果分布')
            ax.set_xlabel('效果评分')
            ax.set_ylabel('频数')
            
            plt.tight_layout()
            plt.savefig(save_path / 'dataset_visualization.png', dpi=300, bbox_inches='tight')
            print(f"✓ 可视化图表已保存: {save_path / 'dataset_visualization.png'}")
            
        except ImportError:
            print("⚠️ 未安装 matplotlib/seaborn，跳过可视化")


def main():
    """主函数"""
    print("=" * 70)
    print("决策模型数据集生成工具")
    print("=" * 70)
    
    # 初始化生成器
    generator = DecisionDatasetGenerator()
    
    # 生成数据集
    dataset = generator.generate_dataset(
        num_samples=10000,
        train_ratio=0.7,
        val_ratio=0.15,
        test_ratio=0.15,
        noise_level=0.05,
        save_dir="decision_dataset"
    )
    
    # 可视化（可选）
    try:
        save_path = Path("decision_dataset")
        generator.visualize_dataset(dataset['train'], save_path)
    except Exception as e:
        print(f"⚠️ 可视化失败: {e}")
    
    print(f"\n{'=' * 70}")
    print("✓ 数据集生成完成!")
    print("=" * 70)
    print("\n后续步骤:")
    print("1. 检查生成的数据集: decision_dataset/")
    print("2. 查看统计报告: decision_dataset/statistics_report.txt")
    print("3. 运行训练脚本: python train_decision_model.py")


if __name__ == "__main__":
    main()

