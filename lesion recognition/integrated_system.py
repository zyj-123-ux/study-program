#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
辣椒病害智能诊断系统 - 两级决策版
集成 YOLOv8 检测 + ML施药决策模型
"""

import cv2
import yaml
from pathlib import Path
from ultralytics import YOLO
from datetime import datetime
import json
import logging

# 导入决策模型
try:
    from decision_ml_model import (
        DecisionMLModel,
        YOLODetectionInput,
        EnvironmentalInput
    )
    ML_DECISION_AVAILABLE = True
except ImportError:
    ML_DECISION_AVAILABLE = False
    logging.warning("决策ML模型未导入，将使用基础规则引擎")

# 配置日志
logging.basicConfig(level=logging.INFO)


def find_best_model():
    """查找最佳模型文件"""
    model_paths = [
        Path("runs/detect/pepper_disease_20250924_175511/weights/best.pt"),
        Path("best.pt"),
        Path("yolov8n.pt")
    ]
    
    for path in model_paths:
        if path.exists():
            return str(path)
    
    return None


class IntegratedDiagnosisSystem:
    """集成诊断系统 - 两级模型架构"""
    
    def __init__(self, model_path, use_ml_decision=True, ml_model_path=None):
        """
        初始化系统
        
        Args:
            model_path: YOLOv8检测模型路径
            use_ml_decision: 是否使用ML决策模型
            ml_model_path: ML决策模型路径（如果有训练好的模型）
        """
        # 模型1：YOLOv8检测模型
        self.model_path = model_path
        self.model = YOLO(model_path)
        
        # 模型2：ML决策模型
        self.use_ml_decision = use_ml_decision and ML_DECISION_AVAILABLE
        self.decision_model = None
        
        if self.use_ml_decision:
            try:
                self.decision_model = DecisionMLModel()
                
                # 如果有训练好的模型，加载它
                if ml_model_path and Path(ml_model_path).exists():
                    self.decision_model.load_model(ml_model_path)
                    print(f"✓ ML决策模型加载成功: {ml_model_path}")
                else:
                    print(f"⚠️  ML决策模型未训练，将使用专家规则引擎")
            except Exception as e:
                print(f"⚠️  ML决策模型初始化失败: {e}")
                self.use_ml_decision = False
        
        # 加载疾病和药物数据
        self.load_data()
        
        print(f"✓ YOLOv8检测模型加载成功: {model_path}")
        print(f"✓ 决策模式: {'ML模型' if self.use_ml_decision else '规则引擎'}")
    
    def load_data(self):
        """加载疾病和药物数据"""
        # 加载疾病类别
        disease_config = Path("pepper_disease.yaml")
        if disease_config.exists():
            with open(disease_config, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
                self.disease_names = config.get('names', {})
        else:
            self.disease_names = {}
        
        # 加载药物数据库
        drug_db = Path("drug_database.yaml")
        if drug_db.exists():
            with open(drug_db, 'r', encoding='utf-8') as f:
                data = yaml.safe_load(f)
                self.drugs = {drug['name']: drug for drug in data.get('drugs', [])}
        else:
            self.drugs = {}
    
    def _calculate_iou(self, box1, box2):
        """
        计算两个检测框的IoU（交并比）
        
        Args:
            box1: [x1, y1, x2, y2]
            box2: [x1, y1, x2, y2]
            
        Returns:
            IoU值 (0-1)
        """
        # 计算交集区域
        x1_inter = max(box1[0], box2[0])
        y1_inter = max(box1[1], box2[1])
        x2_inter = min(box1[2], box2[2])
        y2_inter = min(box1[3], box2[3])
        
        if x2_inter < x1_inter or y2_inter < y1_inter:
            return 0.0
        
        inter_area = (x2_inter - x1_inter) * (y2_inter - y1_inter)
        
        # 计算并集区域
        box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
        box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union_area = box1_area + box2_area - inter_area
        
        if union_area == 0:
            return 0.0
        
        return inter_area / union_area
    
    def diagnose(self, image_path, save_results=True, temperature=25.0, humidity=70.0, growth_stage='生长期', 
                 conf_threshold=0.15, verbose=True):
        
        if verbose:
            print(f"\n开始诊断: {image_path}")
            print(f"参数: conf={conf_threshold}, iou=0.45")
        
        # ═══════════════════════════════════════════════════════════
        # 阶段1：YOLOv8病害检测
        # ═══════════════════════════════════════════════════════════
        # 降低置信度阈值以提高检测灵敏度（从0.25降到0.15）
        results = self.model(image_path, conf=conf_threshold, iou=0.45, verbose=verbose)
        result = results[0]
        
        if verbose:
            print(f"检测到 {len(result.boxes)} 个目标")
        
        # 解析检测结果（优化版）
        detections = []
        class_counts = {}
        weighted_class_counts = {}  # 加权计数
        total_area = 0  # 病斑总面积
        total_weighted_area = 0  # 加权总面积
        
        # 获取图像尺寸
        img = cv2.imread(image_path)
        if img is not None:
            img_height, img_width = img.shape[:2]
            img_area = img_width * img_height
        else:
            img_area = 1
        
        # 按置信度排序检测框，优先处理高置信度的
        sorted_boxes = sorted(result.boxes, key=lambda b: float(b.conf[0]), reverse=True)
        
        # 用于去重的已处理区域
        processed_regions = []
        
        for box in sorted_boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            xyxy = box.xyxy[0].cpu().numpy()
            
            disease_name = self.disease_names.get(cls_id, f"类别{cls_id}")
            
            # 跳过健康类别
            if '健康' in disease_name:
                continue
            
            # 计算病斑面积
            box_width = xyxy[2] - xyxy[0]
            box_height = xyxy[3] - xyxy[1]
            box_area = box_width * box_height
            
            # 检查是否与已有检测框重叠过多（IoU > 0.6）
            is_duplicate = False
            for processed in processed_regions:
                iou = self._calculate_iou(xyxy, processed['bbox'])
                if iou > 0.6:
                    is_duplicate = True
                    break
            
            if is_duplicate:
                continue
            
            # 置信度权重：低置信度检测降权
            # 0.15-0.3: 0.5权重
            # 0.3-0.5: 0.7权重
            # 0.5-0.7: 0.9权重
            # 0.7+: 1.0权重
            if conf < 0.3:
                conf_weight = 0.5
            elif conf < 0.5:
                conf_weight = 0.7
            elif conf < 0.7:
                conf_weight = 0.9
            else:
                conf_weight = 1.0
            
            weighted_area = box_area * conf_weight
            total_area += box_area
            total_weighted_area += weighted_area
            
            detections.append({
                'class_id': cls_id,
                'class_name': disease_name,
                'confidence': conf,
                'confidence_weight': conf_weight,
                'bbox': [float(x) for x in xyxy],
                'area': float(box_area),
                'weighted_area': float(weighted_area)
            })
            
            class_counts[disease_name] = class_counts.get(disease_name, 0) + 1
            weighted_class_counts[disease_name] = weighted_class_counts.get(disease_name, 0) + conf_weight
            
            processed_regions.append({'bbox': xyxy, 'conf': conf})
        
        # 计算病斑总面积占比
        total_area_ratio = total_area / img_area if img_area > 0 else 0
        
        # 计算平均病斑大小
        avg_lesion_size = total_area / len(detections) if detections else 0
        
        # 保存标注图像
        output_image = None
        if save_results:
            output_dir = Path("results")
            output_dir.mkdir(exist_ok=True)
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_image = output_dir / f"result_{timestamp}.jpg"
            
            # 绘制检测结果
            annotated = result.plot()
            cv2.imwrite(str(output_image), annotated)
        
        # ═══════════════════════════════════════════════════════════
        # 阶段2：ML施药决策
        # ═══════════════════════════════════════════════════════════
        
        # 计算平均置信度
        avg_confidence = sum(d['confidence'] for d in detections) / len(detections) if detections else 0.0
        
        # 生成用药推荐（优化的规则引擎）
        recommendation = self.generate_recommendation(
            class_counts, 
            total_area_ratio=total_area_ratio,
            avg_confidence=avg_confidence,
            detections=detections
        )
        
        # 如果启用ML决策模型，则使用模型2进行精准决策
        ml_decision = None
        if self.use_ml_decision and self.decision_model and detections:
            try:
                # 选择主要病害（置信度最高的）
                primary_detection = max(detections, key=lambda x: x['confidence'])
                
                # 构造YOLO输入
                yolo_input = YOLODetectionInput(
                    disease_type=primary_detection['class_name'],
                    disease_id=primary_detection['class_id'],
                    confidence=primary_detection['confidence'],
                    lesion_count=len(detections),
                    total_area_ratio=total_area_ratio,
                    avg_lesion_size=avg_lesion_size,
                    bbox_coords=primary_detection['bbox']
                )
                
                # 构造环境输入
                env_input = EnvironmentalInput(
                    growth_stage=growth_stage,
                    temperature=temperature,
                    humidity=humidity
                )
                
                # 使用ML模型进行决策
                ml_decision_result = self.decision_model.predict(
                    yolo_input,
                    env_input,
                    use_ml=self.decision_model.is_trained,
                    ml_weight=0.7  # ML模型权重70%，专家规则30%
                )
                
                # 格式化ML决策结果
                ml_decision = self.decision_model.format_decision_to_json(ml_decision_result)
                
                # 更新推荐信息（使用ML决策覆盖基础推荐）
                recommendation['ml_enhanced'] = True
                recommendation['ml_decision'] = ml_decision
                
            except Exception as e:
                logging.error(f"ML决策失败: {e}")
                ml_decision = None
        
        return {
            'detection': {
                'total_detections': len(detections),
                'class_counts': class_counts,
                'weighted_class_counts': {k: round(v, 2) for k, v in weighted_class_counts.items()},
                'detections': detections,
                'total_area_ratio': float(total_area_ratio),
                'total_weighted_area_ratio': float(total_weighted_area / img_area if img_area > 0 else 0),
                'avg_lesion_size': float(avg_lesion_size),
                'output_image': str(output_image) if output_image else None
            },
            'recommendation': recommendation,
            'ml_decision': ml_decision,
            'environment': {
                'temperature': temperature,
                'humidity': humidity,
                'growth_stage': growth_stage
            }
        }
    
    def generate_recommendation(self, class_counts, total_area_ratio=0.0, avg_confidence=0.0, detections=None):
        """
        生成用药推荐（优化版）
        
        Args:
            class_counts: 病害计数字典 {病害名称: 数量}
            total_area_ratio: 病斑总面积占图像的比例
            avg_confidence: 平均检测置信度
            detections: 检测详情列表
            
        Returns:
            推荐结果字典
        """
        if not class_counts:
            return {
                'status': 'healthy',
                'message': '未检测到病害，植株健康！',
                'drugs': []
            }
        
        # 计算平均置信度（如果未提供）
        if avg_confidence == 0.0 and detections:
            avg_confidence = sum(d['confidence'] for d in detections) / len(detections)
        
        # 优化的严重程度判断算法
        # 综合考虑：病斑数量、面积占比、平均置信度
        total_lesions = sum(class_counts.values())
        
        # 计算严重程度分数 (0-100)
        # 病斑数量权重: 40%
        # 面积占比权重: 40%
        # 置信度权重: 20%
        count_score = min(total_lesions / 15.0 * 100, 100) * 0.4
        area_score = min(total_area_ratio * 100, 100) * 0.4
        conf_score = avg_confidence * 100 * 0.2
        
        severity_score = count_score + area_score + conf_score
        
        # 根据综合分数判断严重程度
        if severity_score < 15:
            severity = 'mild'
            severity_text = '轻度'
        elif severity_score < 35:
            severity = 'moderate'
            severity_text = '中度'
        elif severity_score < 60:
            severity = 'severe'
            severity_text = '重度'
        else:
            severity = 'critical'
            severity_text = '严重'
        
        # 优化的药物推荐算法
        recommended_drugs = []
        drug_scores = {}  # 药物匹配分数
        
        for disease_name, count in class_counts.items():
            # 查找针对该病害的药物
            for drug_name, drug_info in self.drugs.items():
                target_diseases = drug_info.get('target_diseases', [])
                
                # 智能匹配：计算药物与病害的匹配度
                match_score = 0
                matched_diseases = []
                
                for target_disease in target_diseases:
                    # 完全匹配：+100分
                    if target_disease == disease_name:
                        match_score += 100
                        matched_diseases.append(target_disease)
                    # 部分匹配（包含关系）：+50分
                    elif target_disease in disease_name or disease_name in target_disease:
                        match_score += 50
                        matched_diseases.append(target_disease)
                    # 关键词匹配（例如"疫病"）：+30分
                    else:
                        keywords = ['疫病', '斑点', '枯萎', '霉病', '病毒', '炭疽']
                        for keyword in keywords:
                            if keyword in target_disease and keyword in disease_name:
                                match_score += 30
                                matched_diseases.append(target_disease)
                                break
                
                if match_score > 0:
                    # 考虑病害数量增加权重
                    match_score *= (1 + count * 0.1)
                    
                    if drug_name not in drug_scores:
                        drug_scores[drug_name] = {
                            'score': match_score,
                            'info': drug_info,
                            'matched_diseases': matched_diseases
                        }
                    else:
                        # 累加匹配分数
                        drug_scores[drug_name]['score'] += match_score
                        drug_scores[drug_name]['matched_diseases'].extend(matched_diseases)
        
        # 按匹配分数排序，选择前3个最佳药物
        sorted_drugs = sorted(drug_scores.items(), key=lambda x: x[1]['score'], reverse=True)[:3]
        
        for drug_name, drug_data in sorted_drugs:
            drug_info = drug_data['info']
            min_dose = drug_info.get('min_dosage', 1.0)
            max_dose = drug_info.get('max_dosage', 2.0)
            
            # 优化的剂量计算算法
            # 基于严重程度分数进行线性插值
            dosage_ratio = min(severity_score / 100.0, 1.0)
            dosage = min_dose + (max_dose - min_dose) * dosage_ratio
            
            # 根据病斑面积微调剂量（面积大则增加5-15%）
            if total_area_ratio > 0.1:
                area_adjustment = 1.0 + min(total_area_ratio, 0.15)
                dosage *= area_adjustment
            
            # 确保不超过最大剂量
            dosage = min(dosage, max_dose)
            
            recommended_drugs.append({
                'name': drug_name,
                'active_ingredient': drug_info.get('active_ingredient', drug_name),
                'concentration': drug_info.get('concentration', 50.0),
                'dosage': round(dosage, 2),
                'unit_price': drug_info.get('unit_price', 1.0),
                'target_diseases': list(set(drug_data['matched_diseases'])),
                'match_score': round(drug_data['score'], 1)
            })
        
        # 如果没找到对应药物，推荐通用药物
        if not recommended_drugs and self.drugs:
            general_drugs = ['多菌灵', '代森锰锌']
            for drug_name in general_drugs:
                if drug_name in self.drugs:
                    drug_info = self.drugs[drug_name]
                    recommended_drugs.append({
                        'name': drug_name,
                        'active_ingredient': drug_info.get('active_ingredient', drug_name),
                        'concentration': drug_info.get('concentration', 50.0),
                        'dosage': 1.5,
                        'unit_price': drug_info.get('unit_price', 1.0),
                        'target_diseases': ['通用杀菌剂']
                    })
        
        return {
            'status': severity,
            'severity_text': severity_text,
            'severity_score': round(severity_score, 2),
            'total_lesions': total_lesions,
            'diseases': list(class_counts.keys()),
            'message': f'检测到{severity_text}病害感染（评分: {severity_score:.1f}/100），共{total_lesions}处病斑，面积占比{total_area_ratio*100:.2f}%',
            'drugs': recommended_drugs,
            'metrics': {
                'count_contribution': round(count_score, 2),
                'area_contribution': round(area_score, 2),
                'confidence_contribution': round(conf_score, 2)
            }
        }


if __name__ == '__main__':
    # 测试代码
    model_path = find_best_model()
    if model_path:
        system = IntegratedDiagnosisSystem(model_path)
        print("系统初始化成功！")
    else:
        print("未找到模型文件！")

