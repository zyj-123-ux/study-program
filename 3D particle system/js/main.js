import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

// 配置
const CONFIG = {
    particleCount: 30000, // 再次翻倍粒子数量，极大提升密度
    particleSize: 0.18,   // 稍微减小单个粒子大小，配合高密度，让边缘更锐利
    textScale: 0.14,      // 再次放大文字
    colors: {
        default: new THREE.Color(0xffffff),
        text1: new THREE.Color(0xff3333), 
        text2: new THREE.Color(0x33ff33), 
        text3: new THREE.Color(0x33ffff)  
    }
};

// 全局变量
let scene, camera, renderer, particles, geometry, material;
let initialPositions = []; // 初始随机位置
let targetPositions = [];  // 目标位置 (文字)
let velocities = [];       // 粒子速度
const dummyTarget = new THREE.Vector3(); // 临时变量

// 手势状态
    const state = {
        gesture: 0,        // 0: 自由, 1: 新年快乐, 2: 上岸, 3: 风禾尽起
        expansion: 1.0,    // 扩散程度
        handDetected: false,
        targetColor: CONFIG.colors.default,
        // 防抖相关
        lastDetectedGesture: -1,
        gestureFrameCount: 0,
        confirmedGesture: 0
    };

// 1. 初始化 Three.js 场景
function initScene() {
    const container = document.getElementById('container');
    
    scene = new THREE.Scene();
    scene.background = new THREE.Color(0x050505);
    scene.fog = new THREE.FogExp2(0x050505, 0.02);

    camera = new THREE.PerspectiveCamera(75, window.innerWidth / window.innerHeight, 0.1, 1000);
    camera.position.z = 20;

    renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setPixelRatio(window.devicePixelRatio);
    renderer.setSize(window.innerWidth, window.innerHeight);
    container.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;

    // 粒子系统初始化
    createParticles();

    // 监听窗口调整
    window.addEventListener('resize', onWindowResize);

    // 启动动画
    animate();
}

function createParticles() {
    geometry = new THREE.BufferGeometry();
    const positions = new Float32Array(CONFIG.particleCount * 3);
    const colors = new Float32Array(CONFIG.particleCount * 3);

    for (let i = 0; i < CONFIG.particleCount; i++) {
        // 随机分布
        const x = (Math.random() - 0.5) * 50;
        const y = (Math.random() - 0.5) * 50;
        const z = (Math.random() - 0.5) * 50;

        positions[i * 3] = x;
        positions[i * 3 + 1] = y;
        positions[i * 3 + 2] = z;

        colors[i * 3] = 1;
        colors[i * 3 + 1] = 1;
        colors[i * 3 + 2] = 1;
        
        initialPositions.push(new THREE.Vector3(x, y, z));
        velocities.push(new THREE.Vector3(0, 0, 0));
        targetPositions.push(new THREE.Vector3(x, y, z)); // 初始目标也是随机
    }

    geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));

    // 使用 Canvas 生成简单的圆形纹理，增加发光效果
    function createCircleTexture() {
        const canvas = document.createElement('canvas');
        canvas.width = 64;
        canvas.height = 64;
        const ctx = canvas.getContext('2d');
        
        // 创建径向渐变，模拟发光球体
        const gradient = ctx.createRadialGradient(32, 32, 0, 32, 32, 32);
        gradient.addColorStop(0, 'rgba(255, 255, 255, 1)'); // 中心最亮
        gradient.addColorStop(0.4, 'rgba(255, 255, 255, 0.8)');
        gradient.addColorStop(1, 'rgba(255, 255, 255, 0)'); // 边缘透明
        
        ctx.fillStyle = gradient;
        ctx.fillRect(0, 0, 64, 64);
        
        return new THREE.CanvasTexture(canvas);
    }

    const sprite = createCircleTexture();

    material = new THREE.PointsMaterial({
        size: CONFIG.particleSize,
        vertexColors: true,
        map: sprite,
        alphaTest: 0.01, // 降低 alphaTest 以显示半透明边缘
        transparent: true,
        opacity: 0.9,
        blending: THREE.AdditiveBlending, // 使用加法混合，让重叠粒子更亮
        depthWrite: false // 禁用深度写入，避免粒子相互遮挡产生黑边
    });

    particles = new THREE.Points(geometry, material);
    scene.add(particles);
}

// 2. 文字生成逻辑
function createTextPositions(text) {
    const canvas = document.createElement('canvas');
    const ctx = canvas.getContext('2d');
    const size = 512; // 提升画布分辨率到 512x512
    canvas.width = size;
    canvas.height = size;

    ctx.fillStyle = 'black';
    ctx.fillRect(0, 0, size, size);
    
    ctx.fillStyle = 'white';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    
    // 根据文字长度调整字体大小，并使用更粗的字体
    const fontSize = text.length > 2 ? 80 : 160;
    ctx.font = `900 ${fontSize}px Arial`; // 900 = Extra Bold
    ctx.fillText(text, size / 2, size / 2);

    const imageData = ctx.getImageData(0, 0, size, size);
    const data = imageData.data;
    
    const validPositions = [];

    // 扫描像素，步长需要调整以适应更高分辨率
    // 之前是 256/2 = 128 点，现在 512/3 ≈ 170 点，密度更高
    for (let y = 0; y < size; y += 3) { 
        for (let x = 0; x < size; x += 3) {
            const index = (y * size + x) * 4;
            if (data[index] > 128) { // 如果亮度足够
                // 转换坐标
                const posX = (x - size / 2) * CONFIG.textScale; // 不需要 *2 了，因为分辨率翻倍了，scale 调整适配
                const posY = -(y - size / 2) * CONFIG.textScale; 
                const posZ = 0;
                validPositions.push(new THREE.Vector3(posX, posY, posZ));
            }
        }
    }
    return validPositions;
}

// 更新目标位置
function updateTargets(type) {
    let newTargets = [];
    let color = CONFIG.colors.default;

    if (type === 1) {
        newTargets = createTextPositions("新年快乐");
        color = CONFIG.colors.text1;
    } else if (type === 2) {
        newTargets = createTextPositions("上岸");
        color = CONFIG.colors.text2;
    } else if (type === 3) {
        newTargets = createTextPositions("风禾尽起");
        color = CONFIG.colors.text3;
    } else {
        // 自由状态 (随机云)
        newTargets = initialPositions;
        color = CONFIG.colors.default;
    }

    state.targetColor = color;

    // 分配目标位置给粒子
    // 如果粒子多于目标点，多余的粒子回到初始随机位置或隐藏
    // 如果粒子少于目标点，随机复用
    for (let i = 0; i < CONFIG.particleCount; i++) {
        if (i < newTargets.length) {
            targetPositions[i] = newTargets[i];
        } else {
            // 多余粒子，设为随机位置（或者让它在周围漂浮）
            targetPositions[i] = initialPositions[i];
        }
    }
}

// 3. MediaPipe 手势识别
function initMediaPipe() {
    const videoElement = document.getElementById('input-video');
    const loadingElement = document.getElementById('loading');

    const hands = new Hands({locateFile: (file) => {
        return `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`;
    }});

    hands.setOptions({
        maxNumHands: 1,
        modelComplexity: 1,
        minDetectionConfidence: 0.5,
        minTrackingConfidence: 0.5
    });

    hands.onResults(onResults);

    const cameraUtils = new Camera(videoElement, {
        onFrame: async () => {
            await hands.send({image: videoElement});
        },
        width: 320,
        height: 240
    });
    
    cameraUtils.start()
        .then(() => {
            loadingElement.style.display = 'none';
        })
        .catch(err => {
            console.error(err);
            loadingElement.innerText = "摄像头启动失败，请检查权限";
        });
}

function onResults(results) {
    if (results.multiHandLandmarks && results.multiHandLandmarks.length > 0) {
        state.handDetected = true;
        const landmarks = results.multiHandLandmarks[0];
        
        // 1. 分析手势 (1, 2, 3)
        const gestureInfo = detectGesture(landmarks);
        const rawGesture = gestureInfo.gesture;
        const count = gestureInfo.count;

        // 防抖逻辑：只有当手势连续保持一定帧数时才切换
        const DEBOUNCE_FRAMES = 10; // 约 0.3-0.5 秒
        
        if (rawGesture === state.lastDetectedGesture) {
            state.gestureFrameCount++;
        } else {
            state.lastDetectedGesture = rawGesture;
            state.gestureFrameCount = 0;
        }

        let displayGesture = state.confirmedGesture;

        if (state.gestureFrameCount > DEBOUNCE_FRAMES) {
            if (state.confirmedGesture !== rawGesture) {
                state.confirmedGesture = rawGesture;
                state.gesture = rawGesture;
                updateTargets(rawGesture);
            }
            displayGesture = rawGesture;
        }

        // 更新 UI (显示调试信息)
        document.getElementById('gesture-display').innerText = 
            (displayGesture > 0 ? `手势 ${displayGesture}` : "自由模式") + 
            ` (检测: ${rawGesture}, 帧: ${state.gestureFrameCount})`;
            
        document.getElementById('finger-count-display').innerText = 
            `${count} (${gestureInfo.fingers.map(f => f ? 1 : 0).join('')})`; // 显示二进制状态 11000

        // 2. 分析张合 (Expansion/Contraction)
        // 计算指尖到手掌根部(0)的平均距离
        const wrist = landmarks[0];
        const tips = [4, 8, 12, 16, 20]; // 拇指、食指...小指尖
        let totalDist = 0;
        
        tips.forEach(idx => {
            const tip = landmarks[idx];
            const dist = Math.sqrt(
                Math.pow(tip.x - wrist.x, 2) + 
                Math.pow(tip.y - wrist.y, 2)
            );
            totalDist += dist;
        });
        
        const avgDist = totalDist / 5;
        // 经验值：握拳时 avgDist 约 0.1-0.2，张开时 约 0.4-0.6
        // 映射到 expansion: 0.5 (收缩) -> 2.0 (扩散)
        
        const normalized = Math.min(Math.max((avgDist - 0.2) / 0.3, 0), 1); // 0..1
        
        // 如果是展示文字模式 (Gesture 1, 2, 3)，锁定或限制 expansion
        // 这样可以保证文字始终清晰，不会因为手指弯曲（比如手势1只有1根手指伸直）而导致文字缩成一团
        if (state.gesture !== 0) {
            // 在文字模式下，我们强制 expansion 接近 1.0，但保留一点点呼吸感
            // 或者我们可以让它固定为 1.0，最清晰
            state.expansion = 1.0; 
        } else {
            // 自由模式，完全响应张合
            state.expansion = 0.5 + normalized * 2.0; // 0.5 .. 2.5
        }

    } else {
        state.handDetected = false;
        // 手消失时，缓慢恢复默认
        // state.gesture = 0; // 可选：保持最后一个状态
        state.expansion = 1.0;
    }
}

function detectGesture(landmarks) {
    const wrist = landmarks[0];
    
    // 辅助函数：计算两点距离
    const dist = (p1, p2) => Math.sqrt(Math.pow(p1.x - p2.x, 2) + Math.pow(p1.y - p2.y, 2));

    // 判断手指是否伸直：指尖到手腕的距离 > 指关节(PIP)到手腕的距离
    // 这种方法对旋转比较鲁棒
    // 拇指(4) vs IP(3)
    // 食指(8) vs PIP(6)
    // 中指(12) vs PIP(10)
    // 无名(16) vs PIP(14)
    // 小指(20) vs PIP(18)
    
    // 阈值调整：指尖距离通常明显大于关节距离。
    // 为了更严格，可以要求 tipDist > pipDist * 1.1 或者加一个固定值
    
    const isExtended = (tipIdx, pipIdx) => {
        return dist(landmarks[tipIdx], wrist) > dist(landmarks[pipIdx], wrist) * 1.1; // 1.1倍安全余量
    };

    // 拇指特殊处理：
    // 拇指伸直时，Tip到MCP(2)的距离应该比较大，或者Tip到小指根部(17)的距离比较大
    // 使用 Tip(4) 到 小指根(17) vs IP(3) 到 小指根(17)
    // 这是一个经验法则，通常比较有效
    const thumbExtended = dist(landmarks[4], landmarks[17]) > dist(landmarks[3], landmarks[17]) * 1.1;

    const fingers = [
        thumbExtended,
        isExtended(8, 6),   // Index
        isExtended(12, 10), // Middle
        isExtended(16, 14), // Ring
        isExtended(20, 18)  // Pinky
    ];

    const count = fingers.filter(f => f).length;
    let detectedGesture = 0; // 默认为自由模式

    // 严格的手势定义
    // 手势 1: 只有食指伸出，或者食指+拇指
    if (fingers[1] && !fingers[2] && !fingers[3] && !fingers[4]) {
        detectedGesture = 1;
    }
    // 手势 2: 食指 + 中指，无名指和小指必须弯曲
    else if (fingers[1] && fingers[2] && !fingers[3] && !fingers[4]) {
        detectedGesture = 2;
    }
    // 手势 3: 食指 + 中指 + 无名指，小指弯曲
    else if (fingers[1] && fingers[2] && fingers[3] && !fingers[4]) {
        detectedGesture = 3;
    }
    // OK 手势 (也是 3 的一种变体): 中指+无名指+小指伸出，食指+拇指捏合(不伸出)
    else if (!fingers[0] && !fingers[1] && fingers[2] && fingers[3] && fingers[4]) {
        detectedGesture = 3;
    }

    // 宽松模式：如果严格模式没匹配上，尝试仅根据数量判断
    // 但要小心 0 (拳头) 和 5 (手掌)
    if (detectedGesture === 0) {
        if (count === 1) detectedGesture = 1;
        if (count === 2) detectedGesture = 2;
        if (count === 3) detectedGesture = 3;
        
        // 排除全张开的情况 (count >= 4) -> 自由模式
        // 排除全握拳的情况 (count === 0) -> 自由模式
        if (count >= 4 || count === 0) detectedGesture = 0;
    }
    
    return { gesture: detectedGesture, count: count, fingers: fingers };
}

// 4. 动画循环
function animate() {
    requestAnimationFrame(animate);

    const positions = particles.geometry.attributes.position.array;
    const colors = particles.geometry.attributes.color.array;
    const time = Date.now() * 0.001;

    // 颜色渐变
    const currentColor = new THREE.Color().fromArray([colors[0], colors[1], colors[2]]);
    currentColor.lerp(state.targetColor, 0.05);

    for (let i = 0; i < CONFIG.particleCount; i++) {
        const px = positions[i * 3];
        const py = positions[i * 3 + 1];
        const pz = positions[i * 3 + 2];

        // 目标位置
        const tx = targetPositions[i].x;
        const ty = targetPositions[i].y;
        const tz = targetPositions[i].z;

        // 物理模拟：向目标移动
        let lerpFactor = 0.05;
        let noiseScale = 0.05;

        // 如果是文字模式，加快汇聚，减少噪声
        if (state.gesture !== 0) {
            lerpFactor = 0.15; // 更快汇聚
            noiseScale = 0.005; // 极小噪声，保证文字锐利
        }

        // 增加一点噪声，让它看起来像粒子
        const noiseX = Math.sin(time + i) * noiseScale;
        const noiseY = Math.cos(time + i * 0.5) * noiseScale;
        
        // 文字模式下 Z 轴噪声也应该减小
        const noiseZ = (state.gesture !== 0) ? 0 : Math.sin(time + i * 0.3) * noiseScale;

        // 计算目标引力
        let targetX = tx;
        let targetY = ty;
        let targetZ = tz;

        // 应用扩散/收缩 (基于中心点)
        if (state.gesture !== 0) { // 如果是文字模式
             // 文字模式下，expansion 已经被锁定为 1.0，但这里保留逻辑以防万一
             targetX *= state.expansion;
             targetY *= state.expansion;
             targetZ *= state.expansion;
        } else {
            // 自由模式，expansion 控制云的大小
             targetX *= state.expansion;
             targetY *= state.expansion;
             targetZ *= state.expansion;
        }

        // 简单的 Lerp 动画
        positions[i * 3] += (targetX - px) * lerpFactor + noiseX;
        positions[i * 3 + 1] += (targetY - py) * lerpFactor + noiseY;
        positions[i * 3 + 2] += (targetZ - pz) * lerpFactor + noiseZ;

        // 更新颜色
        colors[i * 3] = currentColor.r;
        colors[i * 3 + 1] = currentColor.g;
        colors[i * 3 + 2] = currentColor.b;
    }

    particles.geometry.attributes.position.needsUpdate = true;
    particles.geometry.attributes.color.needsUpdate = true;

    // 缓慢旋转场景
    particles.rotation.y += 0.001;

    renderer.render(scene, camera);
}

function onWindowResize() {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
}

// 启动
initScene();
initMediaPipe();
