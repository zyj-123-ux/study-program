#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
直接启动训练 - 无需用户确认
"""

from ultralytics import YOLO
from pathlib import Path
import yaml
import shutil
from datetime import datetime

def train_model():
    """训练YOLOv8检测模型"""
    print("\n" + "="*70)
    print("🎯 开始训练YOLOv8辣椒病害检测模型")
    print("="*70 + "\n")
    
    # 1. 检查数据集
    print("[1/5] 检查数据集...")
    dataset_config = Path("pepper_disease.yaml")
    
    if not dataset_config.exists():
        print("  ✗ 未找到数据集配置文件: pepper_disease.yaml")
        return False
    
    # 读取配置
    with open(dataset_config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 检查数据集路径
    dataset_path = Path(config.get('path', 'dataset'))
    train_images = dataset_path / config.get('train', 'train/images')
    val_images = dataset_path / config.get('val', 'val/images')
    
    # 统计图像数量
    train_count = len(list(train_images.glob("*.png"))) + len(list(train_images.glob("*.jpg")))
    val_count = len(list(val_images.glob("*.png"))) + len(list(val_images.glob("*.jpg")))
    
    print(f"  ✓ 训练集: {train_count} 张图像")
    print(f"  ✓ 验证集: {val_count} 张图像")
    print(f"  ✓ 类别数: {config.get('nc', 0)}")
    
    if train_count == 0:
        print("  ✗ 训练集为空!")
        return False
    
    # 2. 加载预训练模型
    print("\n[2/5] 加载预训练模型...")
    try:
        model = YOLO('yolov8n.pt')  # 使用nano版本
        print("  ✓ 模型加载成功")
    except Exception as e:
        print(f"  ✗ 模型加载失败: {e}")
        return False
    
    # 3. 配置训练参数
    print("\n[3/5] 配置训练参数...")
    training_args = {
        'data': str(dataset_config.absolute()),
        'epochs': 100,
        'imgsz': 640,
        'batch': 16,
        'patience': 20,
        'save': True,
        'save_period': 10,
        'device': 0,  # GPU
        'workers': 4,
        'project': 'runs/detect',
        'name': f'pepper_disease_{datetime.now().strftime("%Y%m%d_%H%M%S")}',
        'exist_ok': True,
        'pretrained': True,
        'optimizer': 'SGD',
        'verbose': True,
        'seed': 42,
        'cos_lr': True,
        'amp': True,
    }
    
    print(f"  • 训练轮数: {training_args['epochs']}")
    print(f"  • 批次大小: {training_args['batch']}")
    print(f"  • 图像大小: {training_args['imgsz']}")
    print(f"  • 设备: GPU 0")
    
    # 4. 开始训练
    print("\n[4/5] 开始训练...")
    print("="*70)
    print("训练过程中会显示损失、精度等指标")
    print("训练可能需要1-3小时，请耐心等待...")
    print("按 Ctrl+C 可以提前停止训练")
    print("="*70 + "\n")
    
    try:
        results = model.train(**training_args)
        
        print("\n" + "="*70)
        print("✅ 训练完成!")
        print("="*70)
        
        # 5. 复制最佳模型
        print("\n[5/5] 复制最佳模型到根目录...")
        
        # 找到最新的训练结果
        runs_dir = Path("runs/detect")
        train_dirs = sorted([d for d in runs_dir.iterdir() if d.is_dir() and 'pepper_disease' in d.name])
        
        if train_dirs:
            latest_run = train_dirs[-1]
            best_model = latest_run / "weights" / "best.pt"
            
            if best_model.exists():
                shutil.copy2(best_model, "best.pt")
                print(f"  ✓ 最佳模型已复制到: best.pt")
                print(f"  ✓ 原始位置: {best_model}")
                
                # 显示结果路径
                print(f"\n📊 训练结果保存在: {latest_run}")
                print(f"  • 权重文件: {latest_run}/weights/")
                print(f"  • 训练图表: {latest_run}/results.png")
                print(f"  • 验证结果: {latest_run}/val_batch*_pred.jpg")
                
                return True
            else:
                print(f"  ✗ 未找到最佳模型: {best_model}")
                return False
        else:
            print("  ✗ 未找到训练结果目录")
            return False
            
    except KeyboardInterrupt:
        print("\n\n⚠️  训练被用户中断")
        print("最后的checkpoint已保存")
        return False
    except Exception as e:
        print(f"\n❌ 训练失败: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    print("="*70)
    print("辣椒病害检测模型 - 直接训练")
    print("="*70)
    
    success = train_model()
    
    if success:
        print("\n" + "="*70)
        print("🎉 训练成功完成!")
        print("="*70)
        print("\n下一步: 运行 python run_fastapi.py 启动服务器")
    else:
        print("\n" + "="*70)
        print("❌ 训练未成功完成")
        print("="*70)

