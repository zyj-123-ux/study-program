#!/usr/bin/env python
# -*- coding: utf-8 -*-


import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import yaml
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import logging
from dataclasses import dataclass
from datetime import datetime

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════
# 数据类定义
# ═══════════════════════════════════════════════════════════

@dataclass
class YOLODetectionInput:
    """YOLOv8模型1的输出结果"""
    disease_type: str          # 病害类型
    disease_id: int            # 病害ID (0-20)
    confidence: float          # 检测置信度
    lesion_count: int          # 病斑数量
    total_area_ratio: float    # 病斑总面积占比
    avg_lesion_size: float     # 平均病斑大小
    bbox_coords: List[float]   # 边界框坐标 [x1, y1, x2, y2]


@dataclass
class EnvironmentalInput:
    """环境和作物信息"""
    growth_stage: str          # 生长期: 苗期/生长期/开花期/结果期
    temperature: float         # 温度 (℃)
    humidity: float            # 湿度 (%)


@dataclass
class SprayingDecision:
    """施药决策输出"""
    drug_a_dosage: float       # 药剂A剂量 (ml/亩)
    drug_b_dosage: float       # 药剂B剂量 (ml/亩)
    drug_c_dosage: float       # 药剂C剂量 (ml/亩)
    total_dosage: float        # 总施药量 (ml/亩)
    expected_efficacy: float   # 预期效果 (0-100分)
    
    # 额外信息
    control_rate: float        # 预期防治率 (%)
    recurrence_rate: float     # 预期复发率 (%)
    yield_impact: float        # 产量影响 (%)
    recovery_days: int         # 预期恢复天数
    
    # 成本分析
    drug_cost: float           # 药剂成本 (元/亩)
    expected_benefit: float    # 预期收益 (元/亩)
    roi: float                 # 投资回报率
    
    # 施药方案
    application_method: str    # 施药方式
    application_timing: str    # 施药时间
    warnings: List[str]        # 注意事项


# ═══════════════════════════════════════════════════════════
# 神经网络模型定义
# ═══════════════════════════════════════════════════════════

class DecisionMLNetwork(nn.Module):
    """施药决策神经网络"""
    
    def __init__(self, config: Dict):
        super(DecisionMLNetwork, self).__init__()
        
        self.config = config
        arch = config['model']['architecture']
        
        # 输入层
        input_size = arch['input_features']
        hidden_layers = arch['hidden_layers']
        output_size = arch['output_features']
        dropout = arch['dropout']
        
        # 构建网络层
        layers = []
        prev_size = input_size
        
        for hidden_size in hidden_layers:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.BatchNorm1d(hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_size = hidden_size
        
        # 输出层
        layers.append(nn.Linear(prev_size, output_size))
        
        self.network = nn.Sequential(*layers)
        
        # 初始化权重
        self._initialize_weights()
    
    def _initialize_weights(self):
        """初始化网络权重"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        """前向传播"""
        return self.network(x)


# ═══════════════════════════════════════════════════════════
# 决策模型主类
# ═══════════════════════════════════════════════════════════

class DecisionMLModel:
    """施药决策ML模型主类"""
    
    def __init__(self, config_path: str = "decision_model_config.yaml"):
        """
        初始化决策模型
        
        Args:
            config_path: 配置文件路径
        """
        # 加载配置
        self.config = self._load_config(config_path)
        
        # 初始化神经网络
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = DecisionMLNetwork(self.config).to(self.device)
        
        # 专家规则库
        self.expert_rules = self.config['expert_rules']
        
        # 病害名称映射
        self.disease_mapping = self._load_disease_mapping()
        
        # 模型是否已训练
        self.is_trained = False
        
        logger.info(f"决策模型初始化完成，使用设备: {self.device}")
    
    def _load_config(self, config_path: str) -> Dict:
        """加载配置文件"""
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
            logger.info(f"配置文件加载成功: {config_path}")
            return config
        except Exception as e:
            logger.error(f"配置文件加载失败: {e}")
            raise
    
    def _load_disease_mapping(self) -> Dict[int, str]:
        """加载病害ID到名称的映射"""
        try:
            with open('pepper_disease.yaml', 'r', encoding='utf-8') as f:
                disease_config = yaml.safe_load(f)
            
            mapping = {}
            for idx, name in enumerate(disease_config['names']):
                mapping[idx] = name
            
            return mapping
        except Exception as e:
            logger.warning(f"病害映射加载失败: {e}")
            return {}
    
    def load_model(self, model_path: str):
        """
        加载训练好的模型
        
        Args:
            model_path: 模型文件路径
        """
        try:
            checkpoint = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.model.eval()
            self.is_trained = True
            logger.info(f"模型加载成功: {model_path}")
        except Exception as e:
            logger.error(f"模型加载失败: {e}")
            raise
    
    def save_model(self, save_path: str, epoch: int, optimizer_state: Optional[Dict] = None):
        """
        保存模型
        
        Args:
            save_path: 保存路径
            epoch: 训练轮次
            optimizer_state: 优化器状态
        """
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'config': self.config,
            'timestamp': datetime.now().isoformat()
        }
        
        if optimizer_state:
            checkpoint['optimizer_state_dict'] = optimizer_state
        
        torch.save(checkpoint, save_path)
        logger.info(f"模型保存成功: {save_path}")
    
    # ═══════════════════════════════════════════════════════════
    # 特征工程
    # ═══════════════════════════════════════════════════════════
    
    def extract_features(
        self,
        yolo_input: YOLODetectionInput,
        env_input: EnvironmentalInput
    ) -> torch.Tensor:
        """
        提取输入特征
        
        Args:
            yolo_input: YOLO检测结果
            env_input: 环境信息
            
        Returns:
            特征张量
        """
        features = []
        
        # 1. 病害类型编码（使用病害ID）
        features.append(float(yolo_input.disease_id))
        
        # 2. 检测置信度
        features.append(yolo_input.confidence)
        
        # 3. 病斑数量（归一化）
        features.append(min(yolo_input.lesion_count / 100.0, 1.0))
        
        # 4. 病斑总面积占比
        features.append(yolo_input.total_area_ratio)
        
        # 5. 平均病斑大小（归一化）
        features.append(min(yolo_input.avg_lesion_size / 10000.0, 1.0))
        
        # 6. 生长期编码
        growth_stage_map = {"苗期": 0, "生长期": 1, "开花期": 2, "结果期": 3}
        features.append(growth_stage_map.get(env_input.growth_stage, 1))
        
        # 7. 温度（归一化）
        features.append((env_input.temperature - 10) / 30.0)
        
        # 8. 湿度（归一化）
        features.append((env_input.humidity - 30) / 70.0)
        
        # 转换为张量
        feature_tensor = torch.tensor(features, dtype=torch.float32).unsqueeze(0)
        return feature_tensor.to(self.device)
    
    # ═══════════════════════════════════════════════════════════
    # 专家规则引擎
    # ═══════════════════════════════════════════════════════════
    
    def apply_expert_rules(
        self,
        yolo_input: YOLODetectionInput,
        env_input: EnvironmentalInput
    ) -> Dict[str, float]:
        """
        应用专家规则计算基础药量
        
        Args:
            yolo_input: YOLO检测结果
            env_input: 环境信息
            
        Returns:
            基础药量建议
        """
        disease_name = yolo_input.disease_type
        
        # 获取病害对应的药剂配方
        disease_rules = self.expert_rules['disease_drug_mapping'].get(
            disease_name,
            {
                'primary_drug': '药剂A',
                'secondary_drug': '药剂B',
                'base_dosage': 250,
                'severity_multiplier': 1.0
            }
        )
        
        base_dosage = disease_rules['base_dosage']
        severity_multiplier = disease_rules['severity_multiplier']
        
        # 根据严重程度调整
        severity_factor = self._calculate_severity_factor(yolo_input)
        adjusted_dosage = base_dosage * severity_factor * severity_multiplier
        
        # 环境条件调整
        env_factor = self._calculate_environmental_factor(env_input)
        adjusted_dosage *= env_factor
        
        # 生长期调整
        growth_factor = self._calculate_growth_stage_factor(env_input.growth_stage)
        adjusted_dosage *= growth_factor
        
        # 分配药剂比例
        primary_ratio = 0.6
        secondary_ratio = 0.3
        tertiary_ratio = 0.1
        
        return {
            'drug_a': adjusted_dosage * primary_ratio if disease_rules['primary_drug'] == '药剂A' else adjusted_dosage * secondary_ratio,
            'drug_b': adjusted_dosage * primary_ratio if disease_rules['primary_drug'] == '药剂B' else adjusted_dosage * secondary_ratio,
            'drug_c': adjusted_dosage * primary_ratio if disease_rules['primary_drug'] == '药剂C' else adjusted_dosage * tertiary_ratio,
        }
    
    def _calculate_severity_factor(self, yolo_input: YOLODetectionInput) -> float:
        """计算严重程度因子"""
        area_ratio = yolo_input.total_area_ratio
        
        if area_ratio < 0.05:
            return 0.6  # 轻微
        elif area_ratio < 0.20:
            return 1.0  # 中等
        else:
            return 1.5  # 严重
    
    def _calculate_environmental_factor(self, env_input: EnvironmentalInput) -> float:
        """计算环境条件因子"""
        factor = 1.0
        
        # 温度调整
        temp = env_input.temperature
        if temp < 20:
            factor *= 0.8
        elif temp > 28:
            factor *= 1.2
        
        # 湿度调整
        humidity = env_input.humidity
        if humidity < 60:
            factor *= 1.1
        elif humidity > 80:
            factor *= 0.9
        
        return factor
    
    def _calculate_growth_stage_factor(self, growth_stage: str) -> float:
        """计算生长期因子"""
        stage_factors = {
            '苗期': 0.7,
            '生长期': 1.0,
            '开花期': 0.8,
            '结果期': 0.9
        }
        return stage_factors.get(growth_stage, 1.0)
    
    # ═══════════════════════════════════════════════════════════
    # 主决策函数
    # ═══════════════════════════════════════════════════════════
    
    def predict(
        self,
        yolo_input: YOLODetectionInput,
        env_input: EnvironmentalInput,
        use_ml: bool = True,
        ml_weight: float = 0.7
    ) -> SprayingDecision:
        """
        进行施药决策预测
        
        Args:
            yolo_input: YOLO检测结果
            env_input: 环境信息
            use_ml: 是否使用ML模型（False则仅用专家规则）
            ml_weight: ML模型权重（专家规则权重 = 1 - ml_weight）
            
        Returns:
            施药决策结果
        """
        # 1. 专家规则计算
        expert_dosages = self.apply_expert_rules(yolo_input, env_input)
        
        # 2. ML模型预测
        if use_ml and self.is_trained:
            features = self.extract_features(yolo_input, env_input)
            
            with torch.no_grad():
                ml_output = self.model(features).cpu().numpy()[0]
            
            # ML输出: [drug_a, drug_b, drug_c, total, efficacy]
            ml_dosages = {
                'drug_a': ml_output[0],
                'drug_b': ml_output[1],
                'drug_c': ml_output[2],
            }
            expected_efficacy = ml_output[4]
            
            # 混合决策
            final_dosages = {
                'drug_a': ml_weight * ml_dosages['drug_a'] + (1 - ml_weight) * expert_dosages['drug_a'],
                'drug_b': ml_weight * ml_dosages['drug_b'] + (1 - ml_weight) * expert_dosages['drug_b'],
                'drug_c': ml_weight * ml_dosages['drug_c'] + (1 - ml_weight) * expert_dosages['drug_c'],
            }
        else:
            # 仅使用专家规则
            final_dosages = expert_dosages
            expected_efficacy = self._estimate_efficacy_by_rules(yolo_input, final_dosages)
        
        # 3. 应用安全约束
        final_dosages = self._apply_safety_constraints(final_dosages, env_input)
        
        # 4. 计算总药量
        total_dosage = sum(final_dosages.values())
        
        # 5. 预测防治效果
        control_rate = self._predict_control_rate(expected_efficacy)
        recurrence_rate = self._predict_recurrence_rate(yolo_input, final_dosages)
        yield_impact = self._predict_yield_impact(yolo_input)
        recovery_days = self._estimate_recovery_days(yolo_input)
        
        # 6. 成本效益分析
        drug_cost = self._calculate_drug_cost(final_dosages)
        expected_benefit = self._calculate_expected_benefit(control_rate, yield_impact)
        roi = expected_benefit / drug_cost if drug_cost > 0 else 0
        
        # 7. 生成施药方案
        application_method = self._determine_application_method(yolo_input)
        application_timing = self._determine_application_timing(env_input)
        warnings = self._generate_warnings(yolo_input, env_input, final_dosages)
        
        # 8. 构建决策输出
        decision = SprayingDecision(
            drug_a_dosage=round(final_dosages['drug_a'], 2),
            drug_b_dosage=round(final_dosages['drug_b'], 2),
            drug_c_dosage=round(final_dosages['drug_c'], 2),
            total_dosage=round(total_dosage, 2),
            expected_efficacy=round(expected_efficacy, 2),
            control_rate=round(control_rate, 2),
            recurrence_rate=round(recurrence_rate, 2),
            yield_impact=round(yield_impact, 2),
            recovery_days=recovery_days,
            drug_cost=round(drug_cost, 2),
            expected_benefit=round(expected_benefit, 2),
            roi=round(roi, 2),
            application_method=application_method,
            application_timing=application_timing,
            warnings=warnings
        )
        
        return decision
    
    def _apply_safety_constraints(
        self,
        dosages: Dict[str, float],
        env_input: EnvironmentalInput
    ) -> Dict[str, float]:
        """应用安全约束"""
        constraints = self.config['safety_constraints']
        
        # 单一药剂限制
        max_single = constraints['max_dosage']['单一药剂']
        for drug in dosages:
            dosages[drug] = min(dosages[drug], max_single)
        
        # 总量限制
        max_total = constraints['max_dosage']['单次总量']
        total = sum(dosages.values())
        if total > max_total:
            scale = max_total / total
            for drug in dosages:
                dosages[drug] *= scale
        
        # 特殊时期禁用
        restricted_periods = constraints.get('restricted_periods', [])
        for restriction in restricted_periods:
            if restriction['stage'] == env_input.growth_stage:
                for restricted_drug in restriction['restricted_drugs']:
                    drug_key = restricted_drug.replace('药剂', 'drug_').lower()
                    if drug_key in dosages:
                        dosages[drug_key] = 0
        
        return dosages
    
    def _estimate_efficacy_by_rules(
        self,
        yolo_input: YOLODetectionInput,
        dosages: Dict[str, float]
    ) -> float:
        """基于规则估算效果"""
        # 简化估算：基于病害严重程度和药量
        severity = yolo_input.total_area_ratio
        total_dosage = sum(dosages.values())
        
        # 基础效果
        base_efficacy = 70
        
        # 病害越轻，效果越好
        severity_bonus = (1 - severity) * 20
        
        # 药量适中时效果最好
        optimal_dosage = 300
        dosage_bonus = 10 * (1 - abs(total_dosage - optimal_dosage) / optimal_dosage)
        
        efficacy = base_efficacy + severity_bonus + dosage_bonus
        return min(max(efficacy, 0), 100)
    
    def _predict_control_rate(self, efficacy: float) -> float:
        """预测防治率"""
        # 效果分数转换为防治率
        return efficacy * 0.9
    
    def _predict_recurrence_rate(
        self,
        yolo_input: YOLODetectionInput,
        dosages: Dict[str, float]
    ) -> float:
        """预测复发率"""
        # 病害越严重，复发率越高
        base_recurrence = yolo_input.total_area_ratio * 30
        
        # 药量足够时，复发率降低
        total_dosage = sum(dosages.values())
        dosage_reduction = min(total_dosage / 300 * 10, 15)
        
        recurrence = base_recurrence - dosage_reduction
        return min(max(recurrence, 5), 40)
    
    def _predict_yield_impact(self, yolo_input: YOLODetectionInput) -> float:
        """预测产量影响"""
        # 病害对产量的负面影响
        severity = yolo_input.total_area_ratio
        
        if severity < 0.05:
            return -5  # 轻微: -5%
        elif severity < 0.20:
            return -15  # 中等: -15%
        else:
            return -30  # 严重: -30%
    
    def _estimate_recovery_days(self, yolo_input: YOLODetectionInput) -> int:
        """估算恢复天数"""
        severity = yolo_input.total_area_ratio
        
        if severity < 0.05:
            return 5
        elif severity < 0.20:
            return 10
        else:
            return 15
    
    def _calculate_drug_cost(self, dosages: Dict[str, float]) -> float:
        """计算药剂成本"""
        costs = self.config['cost_benefit']['drug_costs']
        
        cost_map = {
            'drug_a': costs['药剂A'],
            'drug_b': costs['药剂B'],
            'drug_c': costs['药剂C']
        }
        
        total_cost = sum(dosages[drug] * cost_map[drug] for drug in dosages)
        return total_cost
    
    def _calculate_expected_benefit(self, control_rate: float, yield_impact: float) -> float:
        """计算预期收益"""
        benefits = self.config['cost_benefit']['benefits']
        
        # 防治效益 = 防治率 * 病害防治价值
        disease_control_benefit = (control_rate / 100) * benefits['病害防治']
        
        # 产量提升效益 = 避免的产量损失
        yield_benefit = (-yield_impact / 100) * benefits['产量提升']
        
        # 品质改善
        quality_benefit = benefits['品质改善'] * 0.5
        
        total_benefit = disease_control_benefit + yield_benefit + quality_benefit
        return total_benefit
    
    def _determine_application_method(self, yolo_input: YOLODetectionInput) -> str:
        """确定施药方式"""
        severity = yolo_input.total_area_ratio
        
        if severity < 0.05:
            return "叶面喷雾（常规喷雾器）"
        elif severity < 0.20:
            return "叶面喷雾（细雾喷头，均匀覆盖）"
        else:
            return "叶面喷雾 + 灌根（严重区域重点处理）"
    
    def _determine_application_timing(self, env_input: EnvironmentalInput) -> str:
        """确定施药时间"""
        # 根据温度和湿度推荐施药时间
        if env_input.temperature > 30:
            return "傍晚（避免高温时段，减少药害）"
        elif env_input.humidity > 85:
            return "上午晴天（有利于药液干燥，提高效果）"
        else:
            return "早晨或傍晚（避开强光，提高药效）"
    
    def _generate_warnings(
        self,
        yolo_input: YOLODetectionInput,
        env_input: EnvironmentalInput,
        dosages: Dict[str, float]
    ) -> List[str]:
        """生成注意事项"""
        warnings = []
        
        # 安全间隔期
        if env_input.growth_stage == '结果期':
            warnings.append("⚠️ 注意采收安全间隔期至少7天")
        
        # 开花期警告
        if env_input.growth_stage == '开花期':
            warnings.append("⚠️ 开花期施药需避开授粉时段，避免影响坐果")
        
        # 高温警告
        if env_input.temperature > 32:
            warnings.append("⚠️ 温度较高，建议傍晚施药，避免药害")
        
        # 高湿度警告
        if env_input.humidity > 85:
            warnings.append("⚠️ 湿度较大，施药后注意通风，防止病害蔓延")
        
        # 严重病害警告
        if yolo_input.total_area_ratio > 0.25:
            warnings.append("⚠️ 病害较严重，建议7天后进行第二次施药")
        
        # 剂量警告
        total_dosage = sum(dosages.values())
        if total_dosage > 800:
            warnings.append("⚠️ 施药量较大，注意稀释比例，避免浓度过高")
        
        # 混配警告
        if dosages['drug_a'] > 0 and dosages['drug_c'] > 0:
            warnings.append("⚠️ 药剂A和药剂C混配需注意顺序，先加药剂A后加药剂C")
        
        # 通用建议
        warnings.append("✓ 施药时佩戴防护用品，注意个人安全")
        warnings.append("✓ 施药后设备及时清洗，避免残留")
        
        return warnings
    
    # ═══════════════════════════════════════════════════════════
    # 工具函数
    # ═══════════════════════════════════════════════════════════
    
    def format_decision_to_json(self, decision: SprayingDecision) -> Dict:
        """将决策结果格式化为JSON"""
        return {
            '施药方案': {
                '药剂配方': [
                    {
                        '药剂名称': '药剂A（杀菌剂）',
                        '剂量': decision.drug_a_dosage,
                        '单位': 'ml/亩',
                    },
                    {
                        '药剂名称': '药剂B（保护剂）',
                        '剂量': decision.drug_b_dosage,
                        '单位': 'ml/亩',
                    },
                    {
                        '药剂名称': '药剂C（增效剂）',
                        '剂量': decision.drug_c_dosage,
                        '单位': 'ml/亩',
                    }
                ],
                '总施药量': f"{decision.total_dosage} ml/亩",
                '施药方式': decision.application_method,
                '施药时间': decision.application_timing
            },
            '预期效果': {
                '综合评分': f"{decision.expected_efficacy} 分",
                '防治率': f"{decision.control_rate}%",
                '复发率': f"{decision.recurrence_rate}%",
                '产量影响': f"{decision.yield_impact}%",
                '预期恢复天数': f"{decision.recovery_days} 天"
            },
            '成本分析': {
                '药剂成本': f"{decision.drug_cost} 元/亩",
                '预期收益': f"{decision.expected_benefit} 元/亩",
                '投资回报率': f"{decision.roi}",
                '经济效益': '优秀' if decision.roi > 3.0 else '良好' if decision.roi > 2.0 else '一般'
            },
            '注意事项': decision.warnings
        }
    
    def get_model_info(self) -> Dict:
        """获取模型信息"""
        return {
            'model_name': self.config['model']['name'],
            'model_version': self.config['model']['version'],
            'device': str(self.device),
            'is_trained': self.is_trained,
            'input_features': self.config['model']['architecture']['input_features'],
            'output_features': self.config['model']['architecture']['output_features'],
            'hidden_layers': self.config['model']['architecture']['hidden_layers']
        }


# ═══════════════════════════════════════════════════════════
# 测试示例
# ═══════════════════════════════════════════════════════════

def test_decision_model():
    """测试决策模型"""
    print("=" * 70)
    print("施药决策ML模型测试")
    print("=" * 70)
    
    # 初始化模型
    model = DecisionMLModel()
    print(f"\n✓ 模型初始化成功")
    print(f"  设备: {model.device}")
    
    # 构造测试输入
    yolo_input = YOLODetectionInput(
        disease_type='辣椒疮疝病',
        disease_id=0,
        confidence=0.92,
        lesion_count=15,
        total_area_ratio=0.12,
        avg_lesion_size=850.0,
        bbox_coords=[100, 100, 300, 300]
    )
    
    env_input = EnvironmentalInput(
        growth_stage='生长期',
        temperature=25.0,
        humidity=70.0
    )
    
    print(f"\n✓ 测试输入准备完成")
    print(f"  病害类型: {yolo_input.disease_type}")
    print(f"  病斑数量: {yolo_input.lesion_count}")
    print(f"  面积占比: {yolo_input.total_area_ratio:.1%}")
    print(f"  生长期: {env_input.growth_stage}")
    
    # 进行决策（仅使用专家规则）
    print(f"\n⏳ 正在进行施药决策...")
    decision = model.predict(yolo_input, env_input, use_ml=False)
    
    # 输出结果
    print(f"\n{'=' * 70}")
    print("施药决策结果")
    print("=" * 70)
    
    print(f"\n📊 施药方案:")
    print(f"  • 药剂A: {decision.drug_a_dosage} ml/亩")
    print(f"  • 药剂B: {decision.drug_b_dosage} ml/亩")
    print(f"  • 药剂C: {decision.drug_c_dosage} ml/亩")
    print(f"  • 总用量: {decision.total_dosage} ml/亩")
    
    print(f"\n📈 预期效果:")
    print(f"  • 综合评分: {decision.expected_efficacy} 分")
    print(f"  • 防治率: {decision.control_rate}%")
    print(f"  • 复发率: {decision.recurrence_rate}%")
    print(f"  • 恢复天数: {decision.recovery_days} 天")
    
    print(f"\n💰 成本分析:")
    print(f"  • 药剂成本: {decision.drug_cost} 元/亩")
    print(f"  • 预期收益: {decision.expected_benefit} 元/亩")
    print(f"  • 投资回报率: {decision.roi}")
    
    print(f"\n⚙️ 施药方式:")
    print(f"  • 方式: {decision.application_method}")
    print(f"  • 时间: {decision.application_timing}")
    
    print(f"\n⚠️ 注意事项:")
    for warning in decision.warnings:
        print(f"  {warning}")
    
    # JSON格式输出
    print(f"\n{'=' * 70}")
    print("JSON格式输出")
    print("=" * 70)
    import json
    json_output = model.format_decision_to_json(decision)
    print(json.dumps(json_output, ensure_ascii=False, indent=2))
    
    print(f"\n✓ 测试完成!")


if __name__ == "__main__":
    test_decision_model()
