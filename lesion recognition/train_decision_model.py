#!/usr/bin/env python
# -*- coding: utf-8 -*-


import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Tuple
import logging
from tqdm import tqdm
import matplotlib.pyplot as plt
import yaml
from datetime import datetime

from decision_ml_model import DecisionMLModel, DecisionMLNetwork

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════
# 数据集类
# ═══════════════════════════════════════════════════════════

class DecisionDataset(Dataset):
    """决策模型数据集"""
    
    def __init__(self, csv_file: str, transform=None):
        """
        初始化数据集
        
        Args:
            csv_file: CSV数据文件路径
            transform: 数据转换函数
        """
        self.df = pd.read_csv(csv_file)
        self.transform = transform
        
        # 输入特征列
        self.input_features = [
            'disease_id', 'confidence', 'lesion_count',
            'total_area_ratio', 'avg_lesion_size',
            'temperature', 'humidity'
        ]
        
        # 生长期编码
        self.growth_stage_map = {"苗期": 0, "生长期": 1, "开花期": 2, "结果期": 3}
        
        # 输出标签列
        self.output_labels = [
            'drug_a_dosage', 'drug_b_dosage', 'drug_c_dosage',
            'total_dosage', 'expected_efficacy'
        ]
        
        # 归一化参数
        self._compute_normalization_params()
    
    def _compute_normalization_params(self):
        """计算归一化参数"""
        self.input_mean = {}
        self.input_std = {}
        
        for feature in self.input_features:
            if feature in self.df.columns:
                self.input_mean[feature] = self.df[feature].mean()
                self.input_std[feature] = self.df[feature].std()
        
        # 生长期特殊处理
        self.input_mean['growth_stage_encoded'] = 0
        self.input_std['growth_stage_encoded'] = 1
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        """获取单个样本"""
        row = self.df.iloc[idx]
        
        # 提取输入特征
        features = []
        
        # 1. disease_id
        features.append(float(row['disease_id']))
        
        # 2. confidence
        features.append(float(row['confidence']))
        
        # 3. lesion_count (归一化)
        features.append(min(float(row['lesion_count']) / 100.0, 1.0))
        
        # 4. total_area_ratio
        features.append(float(row['total_area_ratio']))
        
        # 5. avg_lesion_size (归一化)
        features.append(min(float(row['avg_lesion_size']) / 10000.0, 1.0))
        
        # 6. growth_stage (编码)
        growth_stage = row['growth_stage']
        features.append(float(self.growth_stage_map.get(growth_stage, 1)))
        
        # 7. temperature (归一化)
        features.append((float(row['temperature']) - 10) / 30.0)
        
        # 8. humidity (归一化)
        features.append((float(row['humidity']) - 30) / 70.0)
        
        # 提取输出标签
        labels = [float(row[label]) for label in self.output_labels]
        
        # 转换为张量
        features_tensor = torch.tensor(features, dtype=torch.float32)
        labels_tensor = torch.tensor(labels, dtype=torch.float32)
        
        if self.transform:
            features_tensor = self.transform(features_tensor)
        
        return features_tensor, labels_tensor


# ═══════════════════════════════════════════════════════════
# 训练器类
# ═══════════════════════════════════════════════════════════

class DecisionModelTrainer:
    """决策模型训练器"""
    
    def __init__(self, config_path: str = "decision_model_config.yaml"):
        """
        初始化训练器
        
        Args:
            config_path: 配置文件路径
        """
        # 加载配置
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        
        # 设备
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"使用设备: {self.device}")
        
        # 初始化模型
        self.model = DecisionMLNetwork(self.config).to(self.device)
        logger.info(f"模型初始化完成")
        
        # 优化器
        optimizer_config = self.config['training']['optimizer']
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=optimizer_config['learning_rate'],
            weight_decay=optimizer_config['weight_decay']
        )
        
        # 学习率调度器
        lr_scheduler_config = self.config['training']['lr_scheduler']
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=lr_scheduler_config['factor'],
            patience=lr_scheduler_config['patience'],
            min_lr=lr_scheduler_config['min_lr']
        )
        
        # 损失函数（加权MSE）
        loss_weights = self.config['training']['loss']['weights']
        self.loss_weights = torch.tensor(loss_weights, dtype=torch.float32).to(self.device)
        
        # 训练历史
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'learning_rate': []
        }
        
        # 最佳验证损失
        self.best_val_loss = float('inf')
    
    def weighted_mse_loss(self, predictions, targets):
        """加权MSE损失"""
        squared_diff = (predictions - targets) ** 2
        weighted_squared_diff = squared_diff * self.loss_weights
        return weighted_squared_diff.mean()
    
    def train_epoch(self, train_loader: DataLoader) -> float:
        """训练一个epoch"""
        self.model.train()
        total_loss = 0.0
        
        for features, labels in tqdm(train_loader, desc="Training", leave=False):
            features = features.to(self.device)
            labels = labels.to(self.device)
            
            # 前向传播
            self.optimizer.zero_grad()
            outputs = self.model(features)
            
            # 计算损失
            loss = self.weighted_mse_loss(outputs, labels)
            
            # 反向传播
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / len(train_loader)
        return avg_loss
    
    def validate(self, val_loader: DataLoader) -> Dict[str, float]:
        """验证模型"""
        self.model.eval()
        total_loss = 0.0
        
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for features, labels in tqdm(val_loader, desc="Validating", leave=False):
                features = features.to(self.device)
                labels = labels.to(self.device)
                
                # 前向传播
                outputs = self.model(features)
                
                # 计算损失
                loss = self.weighted_mse_loss(outputs, labels)
                total_loss += loss.item()
                
                # 收集预测和目标
                all_predictions.append(outputs.cpu().numpy())
                all_targets.append(labels.cpu().numpy())
        
        # 计算平均损失
        avg_loss = total_loss / len(val_loader)
        
        # 计算评估指标
        predictions = np.vstack(all_predictions)
        targets = np.vstack(all_targets)
        
        mae = np.mean(np.abs(predictions - targets))
        rmse = np.sqrt(np.mean((predictions - targets) ** 2))
        
        # 计算R²
        ss_res = np.sum((targets - predictions) ** 2)
        ss_tot = np.sum((targets - np.mean(targets, axis=0)) ** 2)
        r2 = 1 - (ss_res / ss_tot)
        
        metrics = {
            'loss': avg_loss,
            'mae': mae,
            'rmse': rmse,
            'r2': r2
        }
        
        return metrics
    
    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int,
        save_dir: str = "runs/decision"
    ):
        """
        训练模型
        
        Args:
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            epochs: 训练轮数
            save_dir: 模型保存目录
        """
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Early stopping
        early_stopping_config = self.config['training']['parameters']['early_stopping']
        patience = early_stopping_config['patience']
        min_delta = early_stopping_config['min_delta']
        patience_counter = 0
        
        logger.info(f"开始训练，共 {epochs} 个epoch")
        
        for epoch in range(epochs):
            print(f"\n{'=' * 70}")
            print(f"Epoch {epoch + 1}/{epochs}")
            print("=" * 70)
            
            # 训练
            train_loss = self.train_epoch(train_loader)
            
            # 验证
            val_metrics = self.validate(val_loader)
            val_loss = val_metrics['loss']
            
            # 更新学习率
            self.scheduler.step(val_loss)
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # 记录历史
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['learning_rate'].append(current_lr)
            
            # 打印信息
            print(f"Train Loss: {train_loss:.4f}")
            print(f"Val Loss: {val_loss:.4f}")
            print(f"Val MAE: {val_metrics['mae']:.4f}")
            print(f"Val RMSE: {val_metrics['rmse']:.4f}")
            print(f"Val R²: {val_metrics['r2']:.4f}")
            print(f"Learning Rate: {current_lr:.6f}")
            
            # 保存最佳模型
            if val_loss < self.best_val_loss - min_delta:
                self.best_val_loss = val_loss
                patience_counter = 0
                
                # 保存模型
                checkpoint = {
                    'epoch': epoch + 1,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_loss': val_loss,
                    'val_metrics': val_metrics,
                    'config': self.config,
                    'timestamp': datetime.now().isoformat()
                }
                
                torch.save(checkpoint, save_path / 'best_model.pt')
                print(f"✓ 最佳模型已保存 (Val Loss: {val_loss:.4f})")
            else:
                patience_counter += 1
                print(f"Early stopping counter: {patience_counter}/{patience}")
            
            # Early stopping
            if patience_counter >= patience:
                print(f"\n早停触发！验证损失在 {patience} 个epoch内未改善")
                break
            
            # 定期保存检查点
            if (epoch + 1) % 10 == 0:
                checkpoint_path = save_path / f'checkpoint_epoch_{epoch + 1}.pt'
                torch.save(checkpoint, checkpoint_path)
                print(f"✓ 检查点已保存: {checkpoint_path}")
        
        # 保存最终模型
        final_checkpoint = {
            'epoch': epoch + 1,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'history': self.history,
            'config': self.config,
            'timestamp': datetime.now().isoformat()
        }
        torch.save(final_checkpoint, save_path / 'final_model.pt')
        
        logger.info(f"训练完成！模型已保存至: {save_path}")
        
        # 绘制训练曲线
        self.plot_training_curves(save_path)
    
    def plot_training_curves(self, save_path: Path):
        """绘制训练曲线"""
        try:
            plt.rcParams['font.sans-serif'] = ['SimHei']
            plt.rcParams['axes.unicode_minus'] = False
            
            fig, axes = plt.subplots(1, 2, figsize=(12, 4))
            
            # 损失曲线
            ax = axes[0]
            epochs = range(1, len(self.history['train_loss']) + 1)
            ax.plot(epochs, self.history['train_loss'], label='训练损失', marker='o')
            ax.plot(epochs, self.history['val_loss'], label='验证损失', marker='s')
            ax.set_xlabel('Epoch')
            ax.set_ylabel('Loss')
            ax.set_title('训练和验证损失')
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            # 学习率曲线
            ax = axes[1]
            ax.plot(epochs, self.history['learning_rate'], marker='o', color='green')
            ax.set_xlabel('Epoch')
            ax.set_ylabel('Learning Rate')
            ax.set_title('学习率变化')
            ax.set_yscale('log')
            ax.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(save_path / 'training_curves.png', dpi=300, bbox_inches='tight')
            logger.info(f"训练曲线已保存: {save_path / 'training_curves.png'}")
            
        except Exception as e:
            logger.warning(f"绘制训练曲线失败: {e}")
    
    def test(self, test_loader: DataLoader) -> Dict[str, float]:
        """测试模型"""
        logger.info("开始测试...")
        
        metrics = self.validate(test_loader)
        
        print(f"\n{'=' * 70}")
        print("测试结果")
        print("=" * 70)
        print(f"Test Loss: {metrics['loss']:.4f}")
        print(f"Test MAE: {metrics['mae']:.4f}")
        print(f"Test RMSE: {metrics['rmse']:.4f}")
        print(f"Test R²: {metrics['r2']:.4f}")
        
        return metrics


# ═══════════════════════════════════════════════════════════
# 主函数
# ═══════════════════════════════════════════════════════════

def main():
    """主函数"""
    print("=" * 70)
    print("决策模型训练脚本")
    print("=" * 70)
    
    # 配置
    config_path = "decision_model_config.yaml"
    dataset_dir = "decision_dataset"
    
    # 加载配置
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    training_config = config['training']['parameters']
    batch_size = training_config['batch_size']
    epochs = training_config['epochs']
    
    print(f"\n配置信息:")
    print(f"  Batch Size: {batch_size}")
    print(f"  Epochs: {epochs}")
    print(f"  Dataset: {dataset_dir}")
    
    # 加载数据集
    print(f"\n⏳ 加载数据集...")
    
    train_dataset = DecisionDataset(f"{dataset_dir}/train.csv")
    val_dataset = DecisionDataset(f"{dataset_dir}/val.csv")
    test_dataset = DecisionDataset(f"{dataset_dir}/test.csv")
    
    print(f"✓ 数据集加载完成")
    print(f"  训练集: {len(train_dataset)} 样本")
    print(f"  验证集: {len(val_dataset)} 样本")
    print(f"  测试集: {len(test_dataset)} 样本")
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,  # Windows兼容性
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    # 初始化训练器
    trainer = DecisionModelTrainer(config_path)
    
    # 训练模型
    print(f"\n{'=' * 70}")
    print("开始训练")
    print("=" * 70)
    
    trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=epochs,
        save_dir="runs/decision"
    )
    
    # 测试模型
    print(f"\n{'=' * 70}")
    print("模型测试")
    print("=" * 70)
    
    # 加载最佳模型
    best_model_path = Path("runs/decision/best_model.pt")
    if best_model_path.exists():
        checkpoint = torch.load(best_model_path, map_location=trainer.device)
        trainer.model.load_state_dict(checkpoint['model_state_dict'])
        print(f"✓ 已加载最佳模型")
    
    test_metrics = trainer.test(test_loader)
    
    # 保存测试结果
    results = {
        'test_metrics': test_metrics,
        'training_history': trainer.history,
        'config': config,
        'timestamp': datetime.now().isoformat()
    }
    
    import json
    with open('runs/decision/test_results.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"\n{'=' * 70}")
    print("✓ 训练完成！")
    print("=" * 70)
    print("\n模型文件:")
    print(f"  • 最佳模型: runs/decision/best_model.pt")
    print(f"  • 最终模型: runs/decision/final_model.pt")
    print(f"  • 训练曲线: runs/decision/training_curves.png")
    print(f"  • 测试结果: runs/decision/test_results.json")
    
    print("\n后续步骤:")
    print("1. 查看训练曲线: runs/decision/training_curves.png")
    print("2. 测试模型: python -m decision_ml_model")
    print("3. 集成到Web应用: 更新 app.py")


if __name__ == "__main__":
    main()

