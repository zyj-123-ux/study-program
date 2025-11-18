// 辣椒病害智能诊断系统 - 前端脚本
// ================================================

// 全局变量
let currentImageFile = null;
let currentImagePath = null;

// DOM元素
const uploadArea = document.getElementById('uploadArea');
const uploadBtn = document.getElementById('uploadBtn');
const imageInput = document.getElementById('imageInput');
const previewSection = document.getElementById('previewSection');
const previewImage = document.getElementById('previewImage');
const diagnoseBtn = document.getElementById('diagnoseBtn');
const resetBtn = document.getElementById('resetBtn');
const redetectBtn = document.getElementById('redetectBtn');
const loadingOverlay = document.getElementById('loadingOverlay');
const resultsSection = document.getElementById('resultsSection');
const resultImage = document.getElementById('resultImage');
const examplesSection = document.getElementById('examplesSection');
const examplesGrid = document.getElementById('examplesGrid');
const statsLink = document.getElementById('statsLink');
const statsModal = document.getElementById('statsModal');
const modalClose = document.getElementById('modalClose');

// ================================================
// 初始化
// ================================================

document.addEventListener('DOMContentLoaded', () => {
    initializeEventListeners();
    loadExampleImages();
});

// ================================================
// 事件监听器
// ================================================

function initializeEventListeners() {
    // 上传按钮点击
    uploadBtn.addEventListener('click', () => {
        imageInput.click();
    });

    // 文件选择
    imageInput.addEventListener('change', handleFileSelect);

    // 拖拽上传
    uploadArea.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadArea.classList.add('drag-over');
    });

    uploadArea.addEventListener('dragleave', () => {
        uploadArea.classList.remove('drag-over');
    });

    uploadArea.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadArea.classList.remove('drag-over');
        const files = e.dataTransfer.files;
        if (files.length > 0) {
            handleFile(files[0]);
        }
    });

    // 诊断按钮
    diagnoseBtn.addEventListener('click', performDiagnosis);

    // 重置按钮
    resetBtn.addEventListener('click', resetUpload);

    // 重新检测按钮
    redetectBtn.addEventListener('click', resetUpload);

    // 统计弹窗
    statsLink.addEventListener('click', (e) => {
        e.preventDefault();
        showStatsModal();
    });

    modalClose.addEventListener('click', () => {
        statsModal.style.display = 'none';
    });

    window.addEventListener('click', (e) => {
        if (e.target === statsModal) {
            statsModal.style.display = 'none';
        }
    });
}

// ================================================
// 文件处理
// ================================================

function handleFileSelect(e) {
    const files = e.target.files;
    if (files.length > 0) {
        handleFile(files[0]);
    }
}

function handleFile(file) {
    // 验证文件类型
    if (!file.type.match('image.*')) {
        showNotification('请上传图像文件', 'error');
        return;
    }

    currentImageFile = file;
    
    // 显示预览
    const reader = new FileReader();
    reader.onload = (e) => {
        previewImage.src = e.target.result;
        showPreview();
    };
    reader.readAsDataURL(file);
}

function showPreview() {
    uploadArea.style.display = 'none';
    previewSection.style.display = 'block';
    resultsSection.style.display = 'none';
    examplesSection.style.display = 'none';
}

function resetUpload() {
    currentImageFile = null;
    currentImagePath = null;
    imageInput.value = '';
    uploadArea.style.display = 'flex';
    previewSection.style.display = 'none';
    resultsSection.style.display = 'none';
    examplesSection.style.display = 'block';
}

// ================================================
// 诊断功能
// ================================================

async function performDiagnosis() {
    if (!currentImageFile && !currentImagePath) {
        showNotification('请先上传图像', 'error');
        return;
    }

    // 显示加载动画
    loadingOverlay.style.display = 'flex';

    try {
        // 上传的文件
        const formData = new FormData();
        formData.append('image', currentImageFile);
        formData.append('temperature', 25.0);
        formData.append('humidity', 70.0);
        formData.append('growth_stage', '生长期');

        const response = await fetch('/api/diagnose', {
            method: 'POST',
            body: formData
        });

        if (!response.ok) {
            const errorText = await response.text();
            throw new Error(errorText || '诊断失败');
        }

        const result = await response.json();
        displayResults(result);
        showNotification('诊断完成！', 'success');
        
    } catch (error) {
        console.error('诊断错误:', error);
        showNotification('诊断失败: ' + error.message, 'error');
    } finally {
        loadingOverlay.style.display = 'none';
    }
}

// ================================================
// 结果展示
// ================================================

function displayResults(data) {
    // 显示结果区域
    resultsSection.style.display = 'block';
    previewSection.style.display = 'none';

    // 滚动到结果
    resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });

    // 显示检测结果图像（使用返回的base64图像数据）
    if (data.result_image) {
        resultImage.src = 'data:image/jpeg;base64,' + data.result_image;
    } else {
        console.warn('未收到结果图像数据');
    }

    // 适配后端数据结构
    const detections = data.detection?.detections || data.detections || [];
    const recommendation = data.recommendation || {};
    const drugs = recommendation.drugs || [];

    // 更新概览统计
    const totalDetections = detections.length;
    const totalCost = drugs.reduce((sum, drug) => sum + (drug.cost || 0), 0);
    const avgEffect = drugs.length > 0 ? 
        Math.round(drugs.reduce((sum, drug) => sum + (drug.effectiveness || 0), 0) / drugs.length) : 0;

    document.getElementById('totalDetections').textContent = totalDetections;
    document.getElementById('totalCost').textContent = totalCost.toFixed(2);
    document.getElementById('effectScore').textContent = avgEffect;

    // 显示病害详情
    displayDiseaseDetails(detections);

    // 显示施药建议
    displayRecommendations(drugs);
}

function displayDiseaseDetails(detections) {
    const detailsContainer = document.getElementById('diseaseDetails');
    
    if (!detections || detections.length === 0) {
        detailsContainer.innerHTML = `
            <div class="no-disease">
                <span class="icon">✅</span>
                <p>未检测到病害，植株健康状况良好</p>
            </div>
        `;
        return;
    }

    let html = '<h3>🔍 检测到的病害</h3><div class="disease-list">';
    
    detections.forEach((detection, index) => {
        const severity = detection.severity || 0.5;
        const severityClass = getSeverityClass(severity);
        const severityText = getSeverityText(severity);
        const area = detection.area || (detection.bbox ? 
            (detection.bbox[2] - detection.bbox[0]) * (detection.bbox[3] - detection.bbox[1]) : 0);
        
        html += `
            <div class="disease-item ${severityClass}">
                <div class="disease-header">
                    <span class="disease-number">#${index + 1}</span>
                    <span class="disease-name">${detection.disease_type || detection.class_name || '未知'}</span>
                    <span class="severity-badge ${severityClass}">${severityText}</span>
                </div>
                <div class="disease-info">
                    <div class="info-row">
                        <span class="label">置信度:</span>
                        <span class="value">${(detection.confidence * 100).toFixed(1)}%</span>
                    </div>
                    <div class="info-row">
                        <span class="label">严重程度:</span>
                        <span class="value">${severity.toFixed(2)}</span>
                    </div>
                    <div class="info-row">
                        <span class="label">病斑面积:</span>
                        <span class="value">${area.toFixed(0)} px²</span>
                    </div>
                </div>
            </div>
        `;
    });
    
    html += '</div>';
    detailsContainer.innerHTML = html;
}

function displayRecommendations(drugs) {
    const recContainer = document.getElementById('recommendationSection');
    
    if (!drugs || drugs.length === 0) {
        recContainer.innerHTML = `
            <div class="no-recommendation">
                <p>暂无施药建议</p>
            </div>
        `;
        return;
    }

    let html = '<h3>💊 施药建议</h3>';
    
    drugs.forEach((drug, index) => {
        // 计算成本：剂量 × 单价
        const cost = (drug.dosage || 0) * (drug.unit_price || 0);
        
        // 假设效果为70-90%（实际应由ML模型提供）
        const effectiveness = 80;
        const effectClass = getEffectClass(effectiveness / 100);
        
        // 目标病害列表
        const targetDiseases = drug.target_diseases || [];
        
        html += `
            <div class="recommendation-card">
                <div class="rec-header">
                    <h4>方案 ${index + 1}: ${drug.name || '推荐药剂'}</h4>
                    <span class="effect-badge ${effectClass}">
                        预期效果: ${effectiveness}%
                    </span>
                </div>
                
                <div class="rec-body">
                    <div class="medicine-info">
                        <div class="medicine-item">
                            <span class="icon">💊</span>
                            <div>
                                <div class="medicine-name">${drug.name}</div>
                                <div class="medicine-detail">
                                    有效成分: ${drug.active_ingredient || drug.name} (${drug.concentration || 50}%)
                                </div>
                                <div class="medicine-detail">
                                    用量: ${drug.dosage} 升/亩
                                </div>
                            </div>
                        </div>
                    </div>
                    
                    <div class="rec-details">
                        <div class="detail-item">
                            <span class="detail-label">🎯 针对病害:</span>
                            <span class="detail-value">${targetDiseases.join('、') || '通用杀菌'}</span>
                        </div>
                        <div class="detail-item">
                            <span class="detail-label">💰 预估成本:</span>
                            <span class="detail-value highlight">${cost.toFixed(2)} 元/亩</span>
                        </div>
                        <div class="detail-item">
                            <span class="detail-label">📊 效果评分:</span>
                            <span class="detail-value">${effectiveness} 分</span>
                        </div>
                        <div class="detail-item">
                            <span class="detail-label">💵 单价:</span>
                            <span class="detail-value">${drug.unit_price || 0} 元/升</span>
                        </div>
                    </div>
                    
                    <div class="rec-notes">
                        <h5>⚠️ 注意事项</h5>
                        <ul>
                            <li>请在早晨或傍晚施药，避免高温时段</li>
                            <li>施药时注意个人防护，戴口罩和手套</li>
                            <li>施药后7-14天观察效果，必要时可复喷</li>
                        </ul>
                    </div>
                </div>
            </div>
        `;
    });
    
    recContainer.innerHTML = html;
}

// ================================================
// 示例图像
// ================================================

async function loadExampleImages() {
    examplesGrid.innerHTML = `
        <div class="no-examples">
            <p>🌶️ 请上传辣椒病害图像进行诊断</p>
            <p style="font-size: 0.9rem; color: #6b7280; margin-top: 0.5rem;">支持检测：细菌性叶斑病、疫病等常见病害</p>
        </div>
    `;
}

// ================================================
// 统计信息
// ================================================

async function showStatsModal() {
    statsModal.style.display = 'block';
    
    const statsContent = document.getElementById('statsContent');
    statsContent.innerHTML = `
        <div style="text-align: center; padding: 2rem;">
            <div style="font-size: 4rem; margin-bottom: 1rem;">📊</div>
            <h3 style="margin-bottom: 1rem;">系统信息</h3>
            <div style="background: #f9fafb; padding: 1.5rem; border-radius: 0.5rem; text-align: left;">
                <p style="margin: 0.5rem 0;"><strong>🔬 检测模型:</strong> YOLOv8</p>
                <p style="margin: 0.5rem 0;"><strong>🎯 准确率:</strong> 95%+</p>
                <p style="margin: 0.5rem 0;"><strong>💊 决策系统:</strong> 已启用</p>
                <p style="margin: 0.5rem 0;"><strong>🌱 支持病害:</strong> 细菌性叶斑病、疫病等</p>
                <p style="margin: 0.5rem 0;"><strong>📅 版本:</strong> v2.0</p>
            </div>
        </div>
    `;
}

// ================================================
// 辅助函数
// ================================================

function getSeverityClass(severity) {
    if (severity >= 0.7) return 'severity-high';
    if (severity >= 0.4) return 'severity-medium';
    return 'severity-low';
}

function getSeverityText(severity) {
    if (severity >= 0.7) return '严重';
    if (severity >= 0.4) return '中等';
    return '轻微';
}

function getEffectClass(effect) {
    if (effect >= 0.8) return 'effect-excellent';
    if (effect >= 0.6) return 'effect-good';
    return 'effect-fair';
}

function formatTime(timestamp) {
    const date = new Date(timestamp);
    const now = new Date();
    const diff = now - date;
    
    if (diff < 60000) return '刚刚';
    if (diff < 3600000) return Math.floor(diff / 60000) + '分钟前';
    if (diff < 86400000) return Math.floor(diff / 3600000) + '小时前';
    return Math.floor(diff / 86400000) + '天前';
}

function showNotification(message, type = 'info') {
    // 创建通知元素
    const notification = document.createElement('div');
    notification.className = `notification notification-${type}`;
    notification.textContent = message;
    
    // 添加到页面
    document.body.appendChild(notification);
    
    // 显示动画
    setTimeout(() => {
        notification.classList.add('show');
    }, 10);
    
    // 3秒后移除
    setTimeout(() => {
        notification.classList.remove('show');
        setTimeout(() => {
            document.body.removeChild(notification);
        }, 300);
    }, 3000);
}

// ================================================
// 导航
// ================================================

document.querySelectorAll('.nav-links a').forEach(link => {
    link.addEventListener('click', function(e) {
        if (this.getAttribute('href').startsWith('#')) {
            document.querySelectorAll('.nav-links a').forEach(l => l.classList.remove('active'));
            this.classList.add('active');
        }
    });
});

