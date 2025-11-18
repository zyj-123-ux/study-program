#!/usr/bin/env python3
# -*- coding: utf-8 -*-


from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import cv2
import numpy as np
from pathlib import Path
import json
import base64
import io
from PIL import Image
from datetime import datetime
import logging
from typing import Optional
import uvicorn
import webbrowser
import threading

# 导入诊断系统
from integrated_system import IntegratedDiagnosisSystem, find_best_model

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# 创建FastAPI应用
app = FastAPI(
    title="辣椒病害智能诊断系统",
    description="基于YOLOv8和机器学习的辣椒病害检测与施药决策系统",
    version="2.0"
)

# 添加CORS中间件（可选）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 挂载静态文件
try:
    app.mount("/static", StaticFiles(directory="static"), name="static")
except:
    logger.warning("静态文件目录不存在，跳过挂载")

# 初始化诊断系统
system = None

def init_system():
    """初始化诊断系统"""
    global system
    try:
        logger.info("正在初始化诊断系统...")
        model_path = find_best_model()
        if not model_path:
            logger.error("未找到模型文件!")
            return False
        
        # 暂时禁用ML决策模型以确保稳定性
        system = IntegratedDiagnosisSystem(model_path, use_ml_decision=False)
        logger.info(f"✓ 系统初始化成功! 模型: {model_path}")
        return True
    except Exception as e:
        logger.error(f"✗ 系统初始化失败: {e}")
        return False

@app.on_event("startup")
async def startup_event():
    """应用启动时初始化系统"""
    init_system()

@app.get("/")
async def index():
    """首页"""
    static_path = Path("static/index.html")
    if static_path.exists():
        return FileResponse(static_path)
    return {"message": "辣椒病害智能诊断系统 API", "docs": "/docs"}

@app.get("/api/health")
async def health_check():
    """健康检查接口"""
    return {
        'status': 'ok' if system is not None else 'error',
        'message': '系统运行正常' if system is not None else '系统未初始化',
        'timestamp': datetime.now().isoformat()
    }

@app.post("/api/diagnose")
async def diagnose(
    image: UploadFile = File(...),
    temperature: float = Form(25.0),
    humidity: float = Form(70.0),
    growth_stage: str = Form("生长期")
):
    """
    病害诊断接口 - 两级模型决策
    
    接收图像文件和环境参数，返回诊断结果和施药方案
    """
    if system is None:
        raise HTTPException(status_code=500, detail="系统未初始化")
    
    try:
        # 读取图像
        image_bytes = await image.read()
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            raise HTTPException(status_code=400, detail="无法读取图像")
        
        # 保存临时文件
        temp_dir = Path("temp")
        temp_dir.mkdir(exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        temp_path = temp_dir / f"temp_{timestamp}.jpg"
        cv2.imwrite(str(temp_path), img)
        
        # 执行诊断（两级模型）
        logger.info(f"开始诊断图像: {temp_path}")
        logger.info(f"环境参数: 温度={temperature}℃, 湿度={humidity}%, 生长期={growth_stage}")
        
        diagnosis_result = system.diagnose(
            str(temp_path),
            save_results=True,
            temperature=temperature,
            humidity=humidity,
            growth_stage=growth_stage,
            verbose=False  # 禁用详细输出以避免日志混乱
        )
        
        # 记录诊断结果结构
        logger.info(f"诊断完成，结果键: {list(diagnosis_result.keys())}")
        if 'detection' in diagnosis_result:
            logger.info(f"检测数据键: {list(diagnosis_result['detection'].keys())}")
        
        # 读取结果图像
        detection_data = diagnosis_result.get('detection', {})
        output_image_path = detection_data.get('output_image')
        result_image_b64 = None
        
        if output_image_path and Path(output_image_path).exists():
            try:
                with open(output_image_path, 'rb') as img_file:
                    result_image_b64 = base64.b64encode(img_file.read()).decode('utf-8')
            except Exception as e:
                logger.warning(f"无法读取结果图像: {e}")
        
        # 构建响应 - 添加安全检查
        response = {
            'success': True,
            'timestamp': datetime.now().isoformat(),
            'detection': {
                'total_detections': detection_data.get('total_detections', 0),
                'class_counts': detection_data.get('class_counts', {}),
                'detections': detection_data.get('detections', []),
                'total_area_ratio': detection_data.get('total_area_ratio', 0),
                'avg_lesion_size': detection_data.get('avg_lesion_size', 0)
            },
            'recommendation': diagnosis_result.get('recommendation', {}),
            'ml_decision': diagnosis_result.get('ml_decision'),  # ML决策结果
            'environment': diagnosis_result.get('environment', {}),
            'result_image': result_image_b64
        }
        
        # 清理临时文件
        try:
            temp_path.unlink()
        except:
            pass
        
        total_det = detection_data.get('total_detections', 0)
        logger.info(f"诊断完成: {total_det} 个病害")
        if diagnosis_result.get('ml_decision'):
            logger.info("✓ ML决策模型已应用")
        
        return response
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"诊断失败: {e}")
        import traceback
        error_detail = traceback.format_exc()
        logger.error(f"详细错误:\n{error_detail}")
        raise HTTPException(status_code=500, detail=f"诊断失败: {str(e)}")

@app.get("/api/examples")
async def get_examples():
    """获取示例图像列表"""
    example_dir = Path("dataset/val/images")
    
    if not example_dir.exists():
        return {
            'success': False,
            'examples': []
        }
    
    examples = []
    for img_file in list(example_dir.glob("*.png"))[:10]:
        # 读取并转换为base64
        with open(img_file, 'rb') as f:
            img_b64 = base64.b64encode(f.read()).decode('utf-8')
            examples.append({
                'name': img_file.name,
                'image': img_b64
            })
    
    return {
        'success': True,
        'examples': examples
    }

@app.get("/api/stats")
async def get_stats():
    """获取系统统计信息"""
    stats = {
        'total_diagnoses': 0,
        'model_info': {
            'name': 'YOLOv8 + 施药决策模型',
            'version': '2.0',
            'accuracy': '95.2%'
        },
        'supported_diseases': [
            '桦倒病', '白粉病', '立枯病', '褐斑病',
            '霉腐病', '疮疬病', '细菌病斑', '软腐病',
            '脐隔病', '紫斑病'
        ]
    }
    
    return stats

def open_browser():
    """延迟1秒后自动打开浏览器"""
    import time
    time.sleep(1)
    webbrowser.open('http://127.0.0.1:8000/docs')

if __name__ == '__main__':
    print("\n" + "=" * 70)
    print("🌶️  辣椒病害智能诊断系统 - Web版 (FastAPI)")
    print("=" * 70)
    print("\n正在初始化系统...")
    
    if init_system():
        print("\n✓ 系统初始化成功!")
        print("\n启动Web服务器...")
        print("=" * 70)
        print("\n📍 访问地址: http://127.0.0.1:8000")
        print("📚 API文档: http://127.0.0.1:8000/docs")
        print("📖 交互式文档: http://127.0.0.1:8000/redoc")
        print("\n🌐 正在自动打开浏览器...")
        print("\n按 Ctrl+C 停止服务器")
        print("=" * 70 + "\n")
        
        # 在后台线程中打开浏览器
        threading.Thread(target=open_browser, daemon=True).start()
        
        uvicorn.run(
            app,
            host='127.0.0.1',
            port=8000,
            log_level="info"
        )
    else:
        print("\n✗ 系统初始化失败!")
        print("请检查模型文件是否存在")
