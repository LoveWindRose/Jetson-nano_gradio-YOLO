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
from datetime import datetime
import os
import csv
import shutil

class CameraYOLODetector:
    def __init__(self, model_path="best.engine", save_path="./detections"):
        self.model = YOLO(model_path, task='detect')
        self.confidence = 0.5
        
        # 存储路径设置
        self.save_path = save_path
        self.video_path = os.path.join(save_path, "videos")
        self.csv_path = os.path.join(save_path, "results")
        os.makedirs(self.video_path, exist_ok=True)
        os.makedirs(self.csv_path, exist_ok=True)
        
        # 录像设置
        self.enable_recording = False  # 是否启用录像
        self.recording_mode = "continuous"  # continuous: 连续录制, trigger: 检测到目标时录制
        self.video_writer = None
        self.current_video_file = None
        self.video_segment_duration = 3600  # 每小时分割一次视频(秒)
        self.video_start_time = None
        
        # CSV记录
        self.csv_file = None
        self.csv_writer = None
        self.detection_stats = {'diesi': 0, 'quesi': 0, 'sansi': 0}
        
        # 存储管理
        self.max_storage_days = 14  # 保留14天
        self.storage_check_interval = 3600  # 每小时检查一次存储
        self.last_storage_check = time.time()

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
        self.storage_thread = None
        self.p_frame_buffer = None
        mvsdk.CameraSdkInit(1)
        
        # 初始化CSV
        self.init_csv()

    def init_csv(self):
        """初始化CSV文件"""
        date_str = datetime.now().strftime("%Y%m%d")
        csv_filename = os.path.join(self.csv_path, f"detections_{date_str}.csv")
        
        file_exists = os.path.exists(csv_filename)
        self.csv_file = open(csv_filename, 'a', newline='', encoding='utf-8')
        self.csv_writer = csv.writer(self.csv_file)
        
        if not file_exists:
            # 写入表头
            self.csv_writer.writerow([
                'Timestamp', 'Date', 'Time', 
                'Diesi_Count', 'Quesi_Count', 'Sansi_Count', 
                'Total_Defects', 'FPS', 'Confidence'
            ])
            self.csv_file.flush()

    def start_video_recording(self):
        """开始录像"""
        if not self.enable_recording:
            return
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        video_filename = os.path.join(self.video_path, f"video_{timestamp}.mp4")
        
        # 使用H.264编码，调整码率以节省空间
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self.video_writer = cv2.VideoWriter(
            video_filename, 
            fourcc, 
            30.0,  # FPS
            (640, 480)  # 分辨率
        )
        self.current_video_file = video_filename
        self.video_start_time = time.time()
        print(f"开始录像: {video_filename}")

    def stop_video_recording(self):
        """停止录像"""
        if self.video_writer is not None:
            self.video_writer.release()
            self.video_writer = None
            print(f"录像已保存: {self.current_video_file}")
            self.current_video_file = None
            self.video_start_time = None

    def check_video_segment(self):
        """检查是否需要分割视频"""
        if self.video_writer is not None and self.video_start_time is not None:
            if time.time() - self.video_start_time >= self.video_segment_duration:
                self.stop_video_recording()
                self.start_video_recording()

    def write_detection_to_csv(self, detections):
        """将检测结果写入CSV"""
        now = datetime.now()
        timestamp = now.strftime("%Y-%m-%d %H:%M:%S")
        date_str = now.strftime("%Y-%m-%d")
        time_str = now.strftime("%H:%M:%S")
        
        # 统计各类别数量
        class_counts = {'diesi': 0, 'quesi': 0, 'sansi': 0}
        for det in detections:
            class_id = int(det[5])
            class_name = {0: 'diesi', 1: 'quesi', 2: 'sansi'}.get(class_id, 'unknown')
            if class_name in class_counts:
                class_counts[class_name] += 1
                self.detection_stats[class_name] += 1
        
        total_defects = sum(class_counts.values())
        
        if total_defects > 0:  # 只记录有检测结果的
            self.csv_writer.writerow([
                timestamp, date_str, time_str,
                class_counts['diesi'], class_counts['quesi'], class_counts['sansi'],
                total_defects, round(self.fps, 2), self.confidence
            ])
            self.csv_file.flush()

    def clean_old_files(self):
        """清理超过保留期限的文件"""
        current_time = time.time()
        max_age = self.max_storage_days * 24 * 3600
        
        # 清理旧视频
        for filename in os.listdir(self.video_path):
            filepath = os.path.join(self.video_path, filename)
            if os.path.isfile(filepath):
                if current_time - os.path.getmtime(filepath) > max_age:
                    os.remove(filepath)
                    print(f"已删除旧视频: {filename}")
        
        # 清理旧CSV
        for filename in os.listdir(self.csv_path):
            filepath = os.path.join(self.csv_path, filename)
            if os.path.isfile(filepath):
                if current_time - os.path.getmtime(filepath) > max_age:
                    os.remove(filepath)
                    print(f"已删除旧CSV: {filename}")

    def get_storage_info(self):
        """获取存储信息"""
        total, used, free = shutil.disk_usage(self.save_path)
        
        # 计算检测文件夹大小
        detection_size = 0
        for dirpath, dirnames, filenames in os.walk(self.save_path):
            for filename in filenames:
                filepath = os.path.join(dirpath, filename)
                detection_size += os.path.getsize(filepath)
        
        return {
            'total_gb': round(total / (1024**3), 2),
            'used_gb': round(used / (1024**3), 2),
            'free_gb': round(free / (1024**3), 2),
            'detection_size_gb': round(detection_size / (1024**3), 2),
            'video_count': len(os.listdir(self.video_path)),
            'csv_count': len(os.listdir(self.csv_path))
        }

    def storage_management_loop(self):
        """存储管理循环"""
        while self.is_running:
            current_time = time.time()
            if current_time - self.last_storage_check >= self.storage_check_interval:
                self.clean_old_files()
                self.last_storage_check = current_time
            time.sleep(60)  # 每分钟检查一次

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
                
                # 获取检测框
                detections = results[0].boxes.data.cpu().numpy() if len(results[0].boxes) > 0 else []
                
                # 写入CSV
                if len(detections) > 0:
                    self.write_detection_to_csv(detections)
                
                # 录像处理
                if self.enable_recording:
                    if self.recording_mode == "continuous":
                        if self.video_writer is None:
                            self.start_video_recording()
                        # 调整大小到640x480
                        record_frame = cv2.resize(frame, (640, 480))
                        self.video_writer.write(record_frame)
                        self.check_video_segment()
                    elif self.recording_mode == "trigger" and len(detections) > 0:
                        if self.video_writer is None:
                            self.start_video_recording()
                        record_frame = cv2.resize(frame, (640, 480))
                        self.video_writer.write(record_frame)
                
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
        self.storage_thread = threading.Thread(target=self.storage_management_loop, daemon=True)
        
        self.camera_thread.start()
        self.detection_thread.start()
        self.storage_thread.start()
        
        return True, "检测已启动"

    def stop_detection(self):
        if not self.is_running:
            return False, "检测未运行"
        
        self.is_running = False
        
        if self.camera_thread: self.camera_thread.join(timeout=2)
        if self.detection_thread: self.detection_thread.join(timeout=2)
        if self.storage_thread: self.storage_thread.join(timeout=2)
        
        self.stop_video_recording()
        self.fps = 0.0
        self.release_camera()
        self.current_frame = None
        self.detection_result = None
        
        with self.frame_queue.mutex:
            self.frame_queue.queue.clear()
        
        return True, "检测已停止"

    def get_frame_jpeg(self):
        with self.result_lock:
            if self.detection_result is not None:
                frame = self.detection_result.copy()
            else:
                frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return buffer.tobytes()

    def get_status(self):
        storage_info = self.get_storage_info()
        return {
            'is_running': self.is_running,
            'fps': round(self.fps, 2),
            'confidence': self.confidence,
            'recording_enabled': self.enable_recording,
            'recording_mode': self.recording_mode,
            'is_recording': self.video_writer is not None,
            'detection_stats': self.detection_stats.copy(),
            'storage': storage_info
        }

    def __del__(self):
        if self.csv_file:
            self.csv_file.close()


# Flask应用
app = Flask(__name__)
detector = CameraYOLODetector(model_path="best.engine")

# HTML模板 (在原模板基础上添加录像和存储控制)
HTML_TEMPLATE = '''
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>工业相机YOLO检测系统 - 增强版</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }
        .container {
            max-width: 1600px;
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
        .header h1 { font-size: 2.5em; margin-bottom: 10px; }
        .main-content { display: flex; gap: 20px; padding: 20px; }
        .video-section { flex: 2; }
        .video-container {
            position: relative;
            background: #000;
            border-radius: 15px;
            overflow: hidden;
            box-shadow: 0 10px 30px rgba(0,0,0,0.2);
        }
        #videoStream { width: 100%; height: auto; display: block; }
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
        }
        .control-panel { flex: 1; display: flex; flex-direction: column; gap: 15px; }
        .panel-section {
            background: #f8f9fa;
            padding: 15px;
            border-radius: 15px;
            box-shadow: 0 5px 15px rgba(0,0,0,0.1);
        }
        .panel-section h2 { color: #667eea; margin-bottom: 10px; font-size: 1.2em; }
        .status-item {
            display: flex;
            justify-content: space-between;
            padding: 8px 0;
            border-bottom: 1px solid #e0e0e0;
        }
        .status-item:last-child { border-bottom: none; }
        .status-label { font-weight: 600; color: #555; }
        .status-value { color: #667eea; font-weight: bold; }
        .button-group { display: flex; gap: 10px; margin-top: 10px; }
        button {
            flex: 1;
            padding: 12px;
            border: none;
            border-radius: 10px;
            font-size: 1em;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.3s ease;
        }
        button:hover { transform: translateY(-2px); box-shadow: 0 5px 15px rgba(0,0,0,0.2); }
        .btn-start { background: linear-gradient(135deg, #00c851 0%, #007e33 100%); color: white; }
        .btn-stop { background: linear-gradient(135deg, #ff4444 0%, #cc0000 100%); color: white; }
        button:disabled { background: #ccc; cursor: not-allowed; transform: none; }
        .record-status { 
            display: inline-block;
            width: 10px;
            height: 10px;
            border-radius: 50%;
            background: #ccc;
            margin-left: 5px;
        }
        .record-status.active {
            background: #ff0000;
            animation: blink 1s infinite;
        }
        @keyframes blink { 50% { opacity: 0.3; } }
        select, input[type="range"] { width: 100%; padding: 8px; border-radius: 5px; }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🎯 工业相机YOLO检测系统 - 增强版</h1>
            <p>Jetson Orin Nano | 视频录制 | 数据统计</p>
        </div>
        
        <div class="main-content">
            <div class="video-section">
                <div class="video-container">
                    <img id="videoStream" src="/video_feed" alt="视频流">
                    <div class="fps-overlay">
                        <span id="fpsDisplay">FPS: 0.00</span>
                        <span class="record-status" id="recordStatus"></span>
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
                        <span class="status-label">录像状态:</span>
                        <span class="status-value" id="recordingStatus">未录像</span>
                    </div>
                </div>
                
                <div class="panel-section">
                    <h2>🎮 控制面板</h2>
                    <div class="button-group">
                        <button class="btn-start" id="startBtn" onclick="startDetection()">▶ 开始</button>
                        <button class="btn-stop" id="stopBtn" onclick="stopDetection()" disabled>⏹ 停止</button>
                    </div>
                </div>
                
                <div class="panel-section">
                    <h2>📹 录像设置</h2>
                    <div class="status-item">
                        <span class="status-label">启用录像:</span>
                        <input type="checkbox" id="enableRecording" onchange="updateRecordingSetting()">
                    </div>
                    <div class="status-item">
                        <span class="status-label">录像模式:</span>
                        <select id="recordingMode" onchange="updateRecordingSetting()">
                            <option value="continuous">连续录制</option>
                            <option value="trigger">检测触发</option>
                        </select>
                    </div>
                </div>
                
                <div class="panel-section">
                    <h2>📈 检测统计</h2>
                    <div class="status-item">
                        <span class="status-label">瑕疵1 (Diesi):</span>
                        <span class="status-value" id="diesiCount">0</span>
                    </div>
                    <div class="status-item">
                        <span class="status-label">瑕疵2 (Quesi):</span>
                        <span class="status-value" id="quesiCount">0</span>
                    </div>
                    <div class="status-item">
                        <span class="status-label">瑕疵3 (Sansi):</span>
                        <span class="status-value" id="sansiCount">0</span>
                    </div>
                </div>
                
                <div class="panel-section">
                    <h2>💾 存储信息</h2>
                    <div class="status-item">
                        <span class="status-label">磁盘剩余:</span>
                        <span class="status-value" id="freeSpace">0 GB</span>
                    </div>
                    <div class="status-item">
                        <span class="status-label">检测数据:</span>
                        <span class="status-value" id="detectionSize">0 GB</span>
                    </div>
                    <div class="status-item">
                        <span class="status-label">视频数量:</span>
                        <span class="status-value" id="videoCount">0</span>
                    </div>
                </div>
            </div>
        </div>
    </div>
    
    <script>
        let statusInterval = null;
        
        function updateRecordingSetting() {
            const enabled = document.getElementById('enableRecording').checked;
            const mode = document.getElementById('recordingMode').value;
            
            fetch('/set_recording', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({enable: enabled, mode: mode})
            });
        }
        
        function startDetection() {
            fetch('/start', {method: 'POST'})
                .then(response => response.json())
                .then(data => {
                    if (data.success) {
                        document.getElementById('startBtn').disabled = true;
                        document.getElementById('stopBtn').disabled = false;
                        startStatusUpdate();
                    }
                });
        }
        
        function stopDetection() {
            fetch('/stop', {method: 'POST'})
                .then(response => response.json())
                .then(data => {
                    if (data.success) {
                        document.getElementById('startBtn').disabled = false;
                        document.getElementById('stopBtn').disabled = true;
                        stopStatusUpdate();
                    }
                });
        }
        
        function updateStatus() {
            fetch('/status')
                .then(response => response.json())
                .then(data => {
                    document.getElementById('fpsDisplay').textContent = `FPS: ${data.fps}`;
                    document.getElementById('detectionFps').textContent = data.fps;
                    document.getElementById('runningStatus').textContent = data.is_running ? '运行中' : '已停止';
                    document.getElementById('recordingStatus').textContent = data.is_recording ? '录像中' : '未录像';
                    
                    const recordStatus = document.getElementById('recordStatus');
                    if (data.is_recording) {
                        recordStatus.classList.add('active');
                    } else {
                        recordStatus.classList.remove('active');
                    }
                    
                    document.getElementById('diesiCount').textContent = data.detection_stats.diesi;
                    document.getElementById('quesiCount').textContent = data.detection_stats.quesi;
                    document.getElementById('sansiCount').textContent = data.detection_stats.sansi;
                    
                    document.getElementById('freeSpace').textContent = data.storage.free_gb + ' GB';
                    document.getElementById('detectionSize').textContent = data.storage.detection_size_gb + ' GB';
                    document.getElementById('videoCount').textContent = data.storage.video_count;
                });
        }
        
        function startStatusUpdate() {
            if (statusInterval) clearInterval(statusInterval);
            statusInterval = setInterval(updateStatus, 500);
        }
        
        function stopStatusUpdate() {
            if (statusInterval) {
                clearInterval(statusInterval);
                statusInterval = null;
            }
            updateStatus();
        }
        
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
            time.sleep(0.033)
    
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

@app.route('/set_recording', methods=['POST'])
def set_recording():
    data = request.get_json()
    detector.enable_recording = data.get('enable', False)
    detector.recording_mode = data.get('mode', 'continuous')
    return jsonify({'success': True})

if __name__ == "__main__":
    try:
        print("=" * 60)
        print("工业相机YOLO检测系统启动中...")
        print("访问地址: http://127.0.0.1:5000")
        print("存储路径: ./detections")
        print("=" * 60)
        app.run(host='127.0.0.1', port=5000, debug=False, threaded=True)
    except KeyboardInterrupt:
        print("\n正在关闭系统...")
        detector.stop_detection()
        print("系统已关闭")