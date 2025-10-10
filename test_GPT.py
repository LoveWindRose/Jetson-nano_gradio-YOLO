# flask_mjpeg_stream.py
import threading
import time
import ctypes
import queue
import cv2
import numpy as np
from PIL import Image
from io import BytesIO
from flask import Flask, Response, render_template_string
from ultralytics import YOLO
import mvsdk

# --------- 重要：根据你的原始类做小改造，增加 get_jpeg() 方法并使用 queue size 1 ----------
class CameraYOLODetector:
    def __init__(self, model_path="best.engine", display_width=640, confidence=0.5):
        self.model = YOLO(model_path, task='detect')
        self.confidence = float(confidence)
        self.display_width = int(display_width)

        self.fps = 0.0
        self.frame_count = 0
        self.start_time = time.time()

        self.camera_handle = None
        self.p_frame_buffer = None
        self.is_running = False

        # 最重要：队列仅保留 1 帧，避免堆积导致高延迟
        self.frame_queue = queue.Queue(maxsize=1)
        self.detection_result = None
        self.camera_thread = None
        self.detection_thread = None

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
        except Exception as e:
            return False, f"相机初始化失败: {e}"

    def release_camera(self):
        try:
            if self.camera_handle is not None:
                mvsdk.CameraStop(self.camera_handle)
                mvsdk.CameraUnInit(self.camera_handle)
                self.camera_handle = None
            if self.p_frame_buffer is not None:
                mvsdk.CameraAlignFree(self.p_frame_buffer)
                self.p_frame_buffer = None
        except Exception as e:
            print("release_camera error:", e)

    def capture_frame(self):
        if self.camera_handle is None or self.p_frame_buffer is None:
            return None
        try:
            pRawData, FrameHead = mvsdk.CameraGetImageBuffer(self.camera_handle, 1000)
            mvsdk.CameraImageProcess(self.camera_handle, pRawData, self.p_frame_buffer, FrameHead)
            mvsdk.CameraReleaseImageBuffer(self.camera_handle, pRawData)
            buf = (ctypes.c_ubyte * FrameHead.uBytes).from_address(self.p_frame_buffer)
            arr = np.frombuffer(buf, dtype=np.uint8)
            frame = arr.reshape((FrameHead.iHeight, FrameHead.iWidth, 3))
            return frame
        except mvsdk.CameraException as e:
            if e.error_code != mvsdk.CAMERA_STATUS_TIME_OUT:
                print("CameraException:", e)
            return None
        except Exception as e:
            print("capture_frame unknown error:", e)
            return None

    def camera_loop(self):
        while self.is_running:
            frame = self.capture_frame()
            if frame is None:
                time.sleep(0.01)
                continue
            # 若队列已满，丢弃旧帧并放入新帧（保持最新）
            try:
                if self.frame_queue.full():
                    try:
                        self.frame_queue.get_nowait()
                    except queue.Empty:
                        pass
                self.frame_queue.put_nowait(frame)
            except queue.Full:
                pass
            # 控制抓帧速率（可根据需要减小）
            time.sleep(0.005)

    def detection_loop(self):
        class_names = {0: 'diesi', 1: 'quesi', 2: 'sansi'}
        while self.is_running:
            try:
                frame = self.frame_queue.get(timeout=1.0)
            except queue.Empty:
                continue

            # 执行推理，传入置信度
            try:
                results = self.model(frame, conf=self.confidence, verbose=False)
            except Exception as e:
                print("model inference error:", e)
                continue

            # FPS 统计（每 N 帧更新一次）
            self.frame_count += 1
            if self.frame_count >= 10:
                end_time = time.time()
                elapsed = end_time - self.start_time
                if elapsed > 0:
                    self.fps = self.frame_count / elapsed
                self.frame_count = 0
                self.start_time = time.time()

            results[0].names = class_names
            annotated = results[0].plot()  # numpy array BGR

            # 缩放到目标显示宽度以减小传输流量
            h, w, _ = annotated.shape
            if w != self.display_width:
                new_h = int(h * (self.display_width / w))
                annotated = cv2.resize(annotated, (self.display_width, new_h), interpolation=cv2.INTER_LINEAR)

            self.detection_result = annotated

    def start_detection(self):
        if self.is_running:
            return False, "Already running"
        ok, msg = self.initialize_camera()
        if not ok:
            return False, msg
        self.is_running = True
        self.camera_thread = threading.Thread(target=self.camera_loop, daemon=True)
        self.detection_thread = threading.Thread(target=self.detection_loop, daemon=True)
        self.camera_thread.start()
        self.detection_thread.start()
        return True, "Started"

    def stop_detection(self):
        if not self.is_running:
            return "Not running"
        self.is_running = False
        # 线程为 daemon，程序退出会自动结束；这里尝试释放资源
        self.release_camera()
        with self.frame_queue.mutex:
            self.frame_queue.queue.clear()
        self.detection_result = None
        self.fps = 0.0
        return "Stopped"

    def get_jpeg_bytes(self, jpeg_quality=70):
        """
        返回当前标注后的 JPEG bytes（BGR -> JPEG）
        """
        if self.detection_result is None:
            # 返回黑帧
            blank = np.zeros((480, self.display_width, 3), dtype=np.uint8)
            _, buf = cv2.imencode('.jpg', blank, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
            return buf.tobytes()
        # 直接 encode，减少颜色转换成本（model.plot() 已是 BGR）
        _, buf = cv2.imencode('.jpg', self.detection_result, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
        return buf.tobytes()


# ---------- Flask server 部分 ----------
app = Flask(__name__)
detector = CameraYOLODetector(model_path="best.engine", display_width=640, confidence=0.5)

HTML_PAGE = """
<!doctype html>
<html>
  <head>
    <meta charset="utf-8">
    <title>工业相机 YOLO 实时监视</title>
    <style>
      body { font-family: Arial, sans-serif; background:#111; color:#eee; text-align:center; }
      #stream { border: 3px solid #333; max-width: 100%; margin-top: 10px; }
      .controls { margin-top: 12px; }
      .btn { padding:6px 12px; margin:0 6px; cursor:pointer; }
    </style>
  </head>
  <body>
    <h2>工业相机 YOLO 实时监视（MJPEG）</h2>
    <div>
      <img id="stream" src="/video_feed" alt="Video stream">
    </div>
    <div class="controls">
      <button class="btn" onclick="fetch('/start')">开始检测</button>
      <button class="btn" onclick="fetch('/stop')">停止检测</button>
      <span id="fps">FPS: --</span>
    </div>
    <script>
      // 每 1 秒轮询一次 FPS 接口（轻量）
      setInterval(async () => {
        try {
          const r = await fetch('/status');
          const j = await r.json();
          document.getElementById('fps').innerText = 'FPS: ' + (j.fps !== null ? j.fps.toFixed(2) : '--');
        } catch (e) { /* ignore */ }
      }, 1000);
    </script>
  </body>
</html>
"""

@app.route('/')
def index():
    return render_template_string(HTML_PAGE)

@app.route('/start')
def start():
    ok, msg = detector.start_detection()
    return {"ok": ok, "msg": msg}

@app.route('/stop')
def stop():
    msg = detector.stop_detection()
    return {"msg": msg}

@app.route('/status')
def status():
    return {"running": detector.is_running, "fps": detector.fps}

def mjpeg_generator():
    """
    返回 multipart/x-mixed-replace 流，客户端 <img src="/video_feed"> 将会持续渲染最新帧
    """
    boundary = "--frame"
    while True:
        if not detector.is_running:
            # 当未运行时发送低频黑帧以避免浏览器断开
            blank = np.zeros((480, detector.display_width, 3), dtype=np.uint8)
            ret, buf = cv2.imencode('.jpg', blank, [int(cv2.IMWRITE_JPEG_QUALITY), 60])
            b = buf.tobytes()
            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" + b + b"\r\n")
            time.sleep(0.2)
            continue

        # 获取 JPEG bytes（压缩等级可调）
        jpeg = detector.get_jpeg_bytes(jpeg_quality=60)
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n")
        # 控制流速：大多数场景 15~25 fps 足够，若网络或CPU受限可降低
        time.sleep(0.03)

@app.route('/video_feed')
def video_feed():
    return Response(mjpeg_generator(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    print("Starting Flask MJPEG server on http://127.0.0.1:5000")
    app.run(host='0.0.0.0', port=5000, threaded=True)
