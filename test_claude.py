import ctypes
import cv2
import numpy as np
import threading
import time
from ultralytics import YOLO
import mvsdk
import queue
from flask import Flask, Response, render_template_string, jsonify, request
import json

class CameraYOLODetector:
    def __init__(self, model_path="best.engine"):
        self.model = YOLO(model_path, task='detect')
        self.confidence = 0.5

        # FPS计算
        self.fps = 0.0
        self.frame_count = 0
        self.start_time = time.time()

        self.camera_handle = None
        self.is_running = False
        self.current_frame = None
        self.detection_result = None
        self.result_lock = threading.Lock()
        
        self.frame_queue = queue.Queue(maxsize=5)
        self.detection_thread = None
        self.camera_thread = None
        self.p_frame_buffer = None
        mvsdk.CameraSdkInit(1)

    def initialize_camera(self):
        try:
            DevList = mvsdk.CameraEnumerateDevice()
            if not DevList:
                return False, "未找到相机设备"
            self.camera_handle = mvsdk.CameraInit(DevList[0], -1, -1)
            cap = mvsdk.CameraGetCapability(self.camera_handle)
            mvsdk.CameraSetIspOutFormat(self.camera_handle, mvsdk.CAMERA_MEDIA_TYPE_BGR8)
            frame_buffer_size = cap.sResolutionRange.iWidthMax * cap.sResolutionRange.iHeightMax * 3
            self.p_frame_buffer = mvsdk.CameraAlignMalloc(frame_buffer_size, 16)
            mvsdk.CameraPlay(self.camera_handle)
            return True, "相机初始化成功"
        except mvsdk.CameraException as e:
            return False, f"相机初始化失败: {e.message}"
        except Exception as e:
            return False, f"相机初始化失败: {str(e)}"

    def release_camera(self):
        if self.camera_handle is not None:
            mvsdk.CameraStop(self.camera_handle)
            mvsdk.CameraUnInit(self.camera_handle)
            self.camera_handle = None
        if self.p_frame_buffer is not None:
            mvsdk.CameraAlignFree(self.p_frame_buffer)
            self.p_frame_buffer = None

    def capture_frame(self):
        if self.camera_handle is None or self.p_frame_buffer is None:
            return None
        try:
            pRawData, FrameHead = mvsdk.CameraGetImageBuffer(self.camera_handle, 1000)
            mvsdk.CameraImageProcess(self.camera_handle, pRawData, self.p_frame_buffer, FrameHead)
            mvsdk.CameraReleaseImageBuffer(self.camera_handle, pRawData)
            frame_data = (ctypes.c_ubyte * FrameHead.uBytes).from_address(self.p_frame_buffer)
            frame = np.frombuffer(frame_data, dtype=np.uint8)
            frame = frame.reshape((FrameHead.iHeight, FrameHead.iWidth, 3))
            return frame
        except mvsdk.CameraException as e:
            if e.error_code != mvsdk.CAMERA_STATUS_TIME_OUT:
                print(f"捕获帧时发生相机错误: {e.message}")
            return None
        except Exception as e:
            print(f"捕获帧时发生未知错误: {e}")
            return None

    def camera_loop(self):
        while self.is_running:
            frame = self.capture_frame()
            if frame is not None:
                if self.frame_queue.full():
                    try:
                        self.frame_queue.get_nowait()
                    except queue.Empty:
                        pass
                self.frame_queue.put(frame)
            time.sleep(0.001)

    def detection_loop(self):
        class_names = {0: 'diesi', 1: 'quesi', 2: 'sansi'}

        while self.is_running:
            try:
                frame = self.frame_queue.get(timeout=1.0)
                
                results = self.model(frame, conf=self.confidence, verbose=False)
                
                # 计算FPS
                self.frame_count += 1
                if self.frame_count >= 10:
                    end_time = time.time()
                    elapsed_time = end_time - self.start_time
                    self.fps = self.frame_count / elapsed_time
                    self.frame_count = 0
                    self.start_time = time.time()

                results[0].names = class_names
                annotated_frame = results[0].plot()
                
                display_width = 640
                h, w, _ = annotated_frame.shape
                display_height = int(h * (display_width / w))
                display_frame = cv2.resize(annotated_frame, (display_width, display_height))

                with self.result_lock:
                    self.current_frame = frame
                    self.detection_result = display_frame

            except queue.Empty:
                continue
            except Exception as e:
                print(f"检测错误: {e}")
                continue

    def start_detection(self):
        if self.is_running:
            return False, "检测已在运行中"
        
        self.frame_count = 0
        self.start_time = time.time()
        self.fps = 0.0

        success, message = self.initialize_camera()
        if not success:
            return False, message
        self.is_running = True
        self.camera_thread = threading.Thread(target=self.camera_loop, daemon=True)
        self.detection_thread = threading.Thread(target=self.detection_loop, daemon=True)
        self.camera_thread.start()
        self.detection_thread.start()
        return True, "检测已启动"

    def stop_detection(self):
        if not self.is_running:
            return False, "检测未运行"
        self.is_running = False
        if self.camera_thread: self.camera_thread.join(timeout=2)
        if self.detection_thread: self.detection_thread.join(timeout=2)
        
        self.fps = 0.0
        self.release_camera()
        self.current_frame = None
        self.detection_result = None
        with self.frame_queue.mutex:
            self.frame_queue.queue.clear()
        return True, "检测已停止"

    def get_frame_jpeg(self):
        """获取JPEG编码的帧"""
        with self.result_lock:
            if self.detection_result is not None:
                frame = self.detection_result.copy()
            else:
                frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # 编码为JPEG
        ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return buffer.tobytes()

    def get_status(self):
        """获取系统状态"""
        return {
            'is_running': self.is_running,
            'fps': round(self.fps, 2),
            'confidence': self.confidence
        }


# Flask应用
app = Flask(__name__)
detector = CameraYOLODetector(model_path="best.engine")

# HTML模板
HTML_TEMPLATE = '''
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>工业相机YOLO检测系统</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }
        
        .container {
            max-width: 1400px;
            margin: 0 auto;
            background: white;
            border-radius: 20px;
            box-shadow: 0 20px 60px rgba(0,0,0,0.3);
            overflow: hidden;
        }
        
        .header {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 30px;
            text-align: center;
        }
        
        .header h1 {
            font-size: 2.5em;
            margin-bottom: 10px;
        }
        
        .header p {
            font-size: 1.1em;
            opacity: 0.9;
        }
        
        .main-content {
            display: flex;
            gap: 30px;
            padding: 30px;
        }
        
        .video-section {
            flex: 2;
        }
        
        .video-container {
            position: relative;
            background: #000;
            border-radius: 15px;
            overflow: hidden;
            box-shadow: 0 10px 30px rgba(0,0,0,0.2);
        }
        
        #videoStream {
            width: 100%;
            height: auto;
            display: block;
        }
        
        .fps-overlay {
            position: absolute;
            top: 20px;
            right: 20px;
            background: rgba(0,0,0,0.7);
            color: #00ff00;
            padding: 10px 20px;
            border-radius: 10px;
            font-size: 1.2em;
            font-weight: bold;
            font-family: 'Courier New', monospace;
        }
        
        .control-panel {
            flex: 1;
            display: flex;
            flex-direction: column;
            gap: 20px;
        }
        
        .panel-section {
            background: #f8f9fa;
            padding: 20px;
            border-radius: 15px;
            box-shadow: 0 5px 15px rgba(0,0,0,0.1);
        }
        
        .panel-section h2 {
            color: #667eea;
            margin-bottom: 15px;
            font-size: 1.3em;
        }
        
        .status-item {
            display: flex;
            justify-content: space-between;
            padding: 10px 0;
            border-bottom: 1px solid #e0e0e0;
        }
        
        .status-item:last-child {
            border-bottom: none;
        }
        
        .status-label {
            font-weight: 600;
            color: #555;
        }
        
        .status-value {
            color: #667eea;
            font-weight: bold;
        }
        
        .status-running {
            color: #00c851;
        }
        
        .status-stopped {
            color: #ff4444;
        }
        
        .button-group {
            display: flex;
            gap: 10px;
        }
        
        button {
            flex: 1;
            padding: 15px;
            border: none;
            border-radius: 10px;
            font-size: 1.1em;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.3s ease;
        }
        
        button:hover {
            transform: translateY(-2px);
            box-shadow: 0 5px 15px rgba(0,0,0,0.2);
        }
        
        .btn-start {
            background: linear-gradient(135deg, #00c851 0%, #007e33 100%);
            color: white;
        }
        
        .btn-start:disabled {
            background: #ccc;
            cursor: not-allowed;
            transform: none;
        }
        
        .btn-stop {
            background: linear-gradient(135deg, #ff4444 0%, #cc0000 100%);
            color: white;
        }
        
        .btn-stop:disabled {
            background: #ccc;
            cursor: not-allowed;
            transform: none;
        }
        
        .slider-container {
            margin-top: 15px;
        }
        
        .slider-label {
            display: flex;
            justify-content: space-between;
            margin-bottom: 10px;
            font-weight: 600;
            color: #555;
        }
        
        input[type="range"] {
            width: 100%;
            height: 8px;
            border-radius: 5px;
            background: #ddd;
            outline: none;
            -webkit-appearance: none;
        }
        
        input[type="range"]::-webkit-slider-thumb {
            -webkit-appearance: none;
            appearance: none;
            width: 20px;
            height: 20px;
            border-radius: 50%;
            background: #667eea;
            cursor: pointer;
        }
        
        input[type="range"]::-moz-range-thumb {
            width: 20px;
            height: 20px;
            border-radius: 50%;
            background: #667eea;
            cursor: pointer;
            border: none;
        }
        
        .message {
            padding: 15px;
            border-radius: 10px;
            margin-top: 15px;
            font-weight: 500;
        }
        
        .message-success {
            background: #d4edda;
            color: #155724;
            border: 1px solid #c3e6cb;
        }
        
        .message-error {
            background: #f8d7da;
            color: #721c24;
            border: 1px solid #f5c6cb;
        }
        
        @media (max-width: 1024px) {
            .main-content {
                flex-direction: column;
            }
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🎯 工业相机YOLO检测系统</h1>
            <p>Jetson Orin Nano | TensorRT加速 | 实时目标检测</p>
        </div>
        
        <div class="main-content">
            <div class="video-section">
                <div class="video-container">
                    <img id="videoStream" src="/video_feed" alt="视频流">
                    <div class="fps-overlay">
                        <span id="fpsDisplay">FPS: 0.00</span>
                    </div>
                </div>
            </div>
            
            <div class="control-panel">
                <div class="panel-section">
                    <h2>📊 系统状态</h2>
                    <div class="status-item">
                        <span class="status-label">运行状态:</span>
                        <span class="status-value" id="runningStatus">已停止</span>
                    </div>
                    <div class="status-item">
                        <span class="status-label">检测FPS:</span>
                        <span class="status-value" id="detectionFps">0.00</span>
                    </div>
                    <div class="status-item">
                        <span class="status-label">置信度阈值:</span>
                        <span class="status-value" id="confidenceValue">0.50</span>
                    </div>
                </div>
                
                <div class="panel-section">
                    <h2>🎮 控制面板</h2>
                    <div class="button-group">
                        <button class="btn-start" id="startBtn" onclick="startDetection()">▶ 开始检测</button>
                        <button class="btn-stop" id="stopBtn" onclick="stopDetection()" disabled>⏹ 停止检测</button>
                    </div>
                    <div id="messageBox"></div>
                </div>
                
                <div class="panel-section">
                    <h2>⚙️ 检测参数</h2>
                    <div class="slider-container">
                        <div class="slider-label">
                            <span>置信度阈值</span>
                            <span id="sliderValue">0.50</span>
                        </div>
                        <input type="range" id="confidenceSlider" min="0.1" max="1.0" step="0.05" value="0.5" oninput="updateConfidence(this.value)">
                    </div>
                </div>
            </div>
        </div>
    </div>
    
    <script>
        let statusInterval = null;
        
        function updateConfidence(value) {
            document.getElementById('sliderValue').textContent = parseFloat(value).toFixed(2);
            document.getElementById('confidenceValue').textContent = parseFloat(value).toFixed(2);
            
            fetch('/set_confidence', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({confidence: parseFloat(value)})
            });
        }
        
        function showMessage(message, isError = false) {
            const messageBox = document.getElementById('messageBox');
            messageBox.innerHTML = `<div class="message ${isError ? 'message-error' : 'message-success'}">${message}</div>`;
            setTimeout(() => {
                messageBox.innerHTML = '';
            }, 3000);
        }
        
        function startDetection() {
            fetch('/start', {method: 'POST'})
                .then(response => response.json())
                .then(data => {
                    if (data.success) {
                        document.getElementById('startBtn').disabled = true;
                        document.getElementById('stopBtn').disabled = false;
                        showMessage(data.message);
                        startStatusUpdate();
                    } else {
                        showMessage(data.message, true);
                    }
                })
                .catch(error => {
                    showMessage('启动失败: ' + error, true);
                });
        }
        
        function stopDetection() {
            fetch('/stop', {method: 'POST'})
                .then(response => response.json())
                .then(data => {
                    if (data.success) {
                        document.getElementById('startBtn').disabled = false;
                        document.getElementById('stopBtn').disabled = true;
                        showMessage(data.message);
                        stopStatusUpdate();
                    } else {
                        showMessage(data.message, true);
                    }
                })
                .catch(error => {
                    showMessage('停止失败: ' + error, true);
                });
        }
        
        function updateStatus() {
            fetch('/status')
                .then(response => response.json())
                .then(data => {
                    document.getElementById('fpsDisplay').textContent = `FPS: ${data.fps}`;
                    document.getElementById('detectionFps').textContent = data.fps;
                    document.getElementById('confidenceValue').textContent = data.confidence.toFixed(2);
                    
                    const statusElement = document.getElementById('runningStatus');
                    if (data.is_running) {
                        statusElement.textContent = '运行中';
                        statusElement.className = 'status-value status-running';
                    } else {
                        statusElement.textContent = '已停止';
                        statusElement.className = 'status-value status-stopped';
                    }
                });
        }
        
        function startStatusUpdate() {
            if (statusInterval) clearInterval(statusInterval);
            statusInterval = setInterval(updateStatus, 200);
        }
        
        function stopStatusUpdate() {
            if (statusInterval) {
                clearInterval(statusInterval);
                statusInterval = null;
            }
            updateStatus();
        }
        
        // 页面加载时更新一次状态
        window.onload = function() {
            updateStatus();
        };
    </script>
</body>
</html>
'''

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route('/video_feed')
def video_feed():
    def generate():
        while True:
            frame = detector.get_frame_jpeg()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
            time.sleep(0.033)  # 约30fps
    
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/start', methods=['POST'])
def start():
    success, message = detector.start_detection()
    return jsonify({'success': success, 'message': message})

@app.route('/stop', methods=['POST'])
def stop():
    success, message = detector.stop_detection()
    return jsonify({'success': success, 'message': message})

@app.route('/status')
def status():
    return jsonify(detector.get_status())

@app.route('/set_confidence', methods=['POST'])
def set_confidence():
    data = request.get_json()
    confidence = float(data.get('confidence', 0.5))
    detector.confidence = max(0.1, min(1.0, confidence))
    return jsonify({'success': True, 'confidence': detector.confidence})

if __name__ == "__main__":
    try:
        print("=" * 60)
        print("工业相机YOLO检测系统启动中...")
        print("访问地址: http://127.0.0.1:5000")
        print("=" * 60)
        app.run(host='127.0.0.1', port=5000, debug=False, threaded=True)
    except KeyboardInterrupt:
        print("\n正在关闭系统...")
        detector.stop_detection()
        print("系统已关闭")