#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试优化后的算法
"""

from integrated_system import IntegratedDiagnosisSystem, find_best_model
from pathlib import Path
import json

def test_algorithm():
    """测试优化后的诊断算法"""
    
    print("=" * 60)
    print("测试优化后的病害诊断算法")
    print("=" * 60)
    
    # 1. 查找模型
    model_path = find_best_model()
    if not model_path:
        print("❌ 未找到模型文件")
        return
    
    print(f"✓ 找到模型: {model_path}\n")
    
    # 2. 初始化系统
    system = IntegratedDiagnosisSystem(model_path, use_ml_decision=False)
    print()
    
    # 3. 查找测试图像
    results_dir = Path("results")
    test_images = list(results_dir.glob("*.jpg"))[:3]  # 取前3张测试
    
    if not test_images:
        print("❌ 未找到测试图像")
        return
    
    print(f"找到 {len(test_images)} 张测试图像\n")
    
    # 4. 测试每张图像
    for i, img_path in enumerate(test_images, 1):
        print(f"\n{'=' * 60}")
        print(f"测试图像 {i}: {img_path.name}")
        print(f"{'=' * 60}")
        
        # 执行诊断
        result = system.diagnose(
            str(img_path),
            save_results=False,
            temperature=25.0,
            humidity=70.0,
            growth_stage='生长期',
            conf_threshold=0.2,
            verbose=False
        )
        
        # 显示检测结果
        detection = result['detection']
        print(f"\n📊 检测统计:")
        print(f"  - 检测到病斑数: {detection['total_detections']}")
        print(f"  - 病斑面积占比: {detection['total_area_ratio']*100:.2f}%")
        print(f"  - 加权面积占比: {detection['total_weighted_area_ratio']*100:.2f}%")
        
        if detection['class_counts']:
            print(f"\n  病害分布:")
            for disease, count in detection['class_counts'].items():
                weighted = detection['weighted_class_counts'].get(disease, count)
                print(f"    • {disease}: {count}个 (加权: {weighted:.2f})")
        
        # 显示推荐结果
        recommendation = result['recommendation']
        print(f"\n💊 用药推荐:")
        print(f"  - 严重程度: {recommendation['severity_text']} ({recommendation['severity_score']:.1f}/100)")
        print(f"  - {recommendation['message']}")
        
        if 'metrics' in recommendation:
            metrics = recommendation['metrics']
            print(f"\n  评分贡献:")
            print(f"    • 数量贡献: {metrics['count_contribution']:.1f}")
            print(f"    • 面积贡献: {metrics['area_contribution']:.1f}")
            print(f"    • 置信度贡献: {metrics['confidence_contribution']:.1f}")
        
        if recommendation['drugs']:
            print(f"\n  推荐药物:")
            for drug in recommendation['drugs']:
                print(f"    • {drug['name']}")
                print(f"      - 有效成分: {drug['active_ingredient']}")
                print(f"      - 浓度: {drug['concentration']}%")
                print(f"      - 用量: {drug['dosage']} 克/亩")
                if 'match_score' in drug:
                    print(f"      - 匹配度: {drug['match_score']}")
                print(f"      - 针对病害: {', '.join(drug['target_diseases'])}")
        else:
            print("  ⚠️  未找到合适的药物推荐")
        
        # 显示详细检测信息
        if detection['detections']:
            print(f"\n🔍 详细检测:")
            for j, det in enumerate(detection['detections'][:5], 1):  # 只显示前5个
                print(f"    {j}. {det['class_name']}")
                print(f"       置信度: {det['confidence']:.3f} (权重: {det['confidence_weight']:.2f})")
                print(f"       面积: {det['area']:.0f} px² (加权: {det['weighted_area']:.0f} px²)")
    
    print(f"\n{'=' * 60}")
    print("✓ 测试完成!")
    print(f"{'=' * 60}\n")
    
    # 保存一个完整的结果示例
    if test_images:
        print("保存完整结果示例...")
        result = system.diagnose(
            str(test_images[0]),
            save_results=False,
            verbose=False
        )
        
        output_file = Path("test_algorithm_result.json")
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"✓ 结果已保存到: {output_file}\n")


def compare_severity_algorithms():
    """对比新旧严重程度判断算法"""
    
    print("\n" + "=" * 60)
    print("严重程度判断算法对比")
    print("=" * 60)
    
    test_cases = [
        {"lesions": 2, "area_ratio": 0.02, "confidence": 0.8, "desc": "少量高置信度病斑"},
        {"lesions": 5, "area_ratio": 0.05, "confidence": 0.6, "desc": "中等数量中等置信度"},
        {"lesions": 10, "area_ratio": 0.15, "confidence": 0.7, "desc": "大量病斑大面积"},
        {"lesions": 15, "area_ratio": 0.25, "confidence": 0.9, "desc": "严重感染"},
        {"lesions": 8, "area_ratio": 0.03, "confidence": 0.3, "desc": "中等数量但低置信度"},
    ]
    
    for case in test_cases:
        lesions = case['lesions']
        area_ratio = case['area_ratio']
        confidence = case['confidence']
        
        # 旧算法
        if lesions <= 3:
            old_severity = "轻度"
        elif lesions <= 8:
            old_severity = "中度"
        else:
            old_severity = "重度"
        
        # 新算法
        count_score = min(lesions / 15.0 * 100, 100) * 0.4
        area_score = min(area_ratio * 100, 100) * 0.4
        conf_score = confidence * 100 * 0.2
        severity_score = count_score + area_score + conf_score
        
        if severity_score < 15:
            new_severity = "轻度"
        elif severity_score < 35:
            new_severity = "中度"
        elif severity_score < 60:
            new_severity = "重度"
        else:
            new_severity = "严重"
        
        print(f"\n{case['desc']}:")
        print(f"  病斑数: {lesions}, 面积: {area_ratio*100:.1f}%, 置信度: {confidence:.2f}")
        print(f"  旧算法: {old_severity}")
        print(f"  新算法: {new_severity} (分数: {severity_score:.1f}/100)")
        print(f"    - 数量贡献: {count_score:.1f}")
        print(f"    - 面积贡献: {area_score:.1f}")
        print(f"    - 置信度贡献: {conf_score:.1f}")


if __name__ == '__main__':
    # 测试主要功能
    test_algorithm()
    
    # 对比算法
    compare_severity_algorithms()

