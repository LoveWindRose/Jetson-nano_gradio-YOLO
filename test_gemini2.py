import ctypes
import gradio as gr
import cv2
import numpy as np
import threading
import time
from ultralytics import YOLO
import mvsdk
from PIL import Image
import queue


class CameraYOLODetector:
    def __init__(self, model_path="best.engine"):
        self.model = YOLO(model_path, task='detect')
        self.confidence = 0.5
        self.fps = 0.0
        self.frame_count = 0
        self.start_time = time.time()
        self.camera_handle = None
        self.is_running = False
        self.p_frame_buffer = None

        # 【优化】使用两个独立的队列
        # 1. frame_queue: 从相机线程传递原始帧到检测线程
        self.frame_queue = queue.Queue(maxsize=2)
        # 2. result_queue: 从检测线程传递处理后的结果（图像+FPS）到Gradio更新线程
        self.result_queue = queue.Queue(maxsize=2) # 关键改动：新增结果队列

        self.detection_thread = None
        self.camera_thread = None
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
                # 使用非阻塞方式放入，如果队列满了就丢弃旧帧，保证检测线程拿到的是最新鲜的图像
                if self.frame_queue.full():
                    try:
                        self.frame_queue.get_nowait()
                    except queue.Empty:
                        pass
                self.frame_queue.put(frame)
            time.sleep(0.005) # 稍微降低CPU占用

    def detection_loop(self):
        class_names = {0: 'diesi', 1: 'quesi', 2: 'sansi'}

        while self.is_running:
            try:
                # 从原始帧队列中获取图像
                frame = self.frame_queue.get(timeout=1.0)
                
                results = self.model(frame, conf=self.confidence, verbose=False)
                
                self.frame_count += 1
                if time.time() - self.start_time >= 1.0: # 每秒更新一次FPS
                    self.fps = self.frame_count / (time.time() - self.start_time)
                    self.frame_count = 0
                    self.start_time = time.time()

                results[0].names = class_names
                annotated_frame = results[0].plot()
                
                # 调整显示尺寸
                display_width = 640
                h, w, _ = annotated_frame.shape
                display_height = int(h * (display_width / w))
                display_frame = cv2.resize(annotated_frame, (display_width, display_height))

                # 【关键改动】将处理好的帧转换为PIL Image并放入结果队列
                result_img = Image.fromarray(cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB))
                
                # 将结果（图像和FPS）打包放入结果队列
                if self.result_queue.full():
                    try:
                        self.result_queue.get_nowait() # 丢弃旧的结果
                    except queue.Empty:
                        pass
                self.result_queue.put((result_img, self.fps))

            except queue.Empty:
                # 如果长时间没有新帧，则继续等待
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
        self.camera_thread = threading.Thread(target=self.camera_loop)
        self.detection_thread = threading.Thread(target=self.detection_loop)
        self.camera_thread.start()
        self.detection_thread.start()
        return True, "检测已启动"

    def stop_detection(self):
        if not self.is_running:
            return "检测未运行"
        self.is_running = False
        
        # 等待线程结束
        if self.camera_thread: self.camera_thread.join(timeout=2)
        if self.detection_thread: self.detection_thread.join(timeout=2)
        
        self.fps = 0.0
        self.release_camera()
        
        # 【关键改动】清空所有队列
        with self.frame_queue.mutex:
            self.frame_queue.queue.clear()
        with self.result_queue.mutex:
            self.result_queue.queue.clear()
            
        return "检测已停止"


detector = CameraYOLODetector(model_path="best.engine")

def create_interface():
    with gr.Blocks(title="工业相机YOLO检测系统") as demo:
        gr.Markdown("# 工业相机YOLO检测系统 (Jetson Orin Nano)")
        gr.Markdown("使用工业相机和TensorRT引擎进行实时YOLO目标检测")

        with gr.Row():
            with gr.Column(scale=2):
                result_image = gr.Image(label="检测结果", type="pil", interactive=False)
            with gr.Column(scale=1):
                gr.Markdown("## 控制面板")
                fps_display = gr.Textbox(label="Detection FPS", value="0.00", interactive=False)
                model_path_input = gr.Textbox(label="模型路径 (.engine)", value="best.engine", placeholder="输入TensorRT引擎路径")
                update_model_btn = gr.Button("更新模型", variant="secondary")
                model_status = gr.Textbox(label="模型状态", interactive=False)
                gr.Markdown("---")
                start_btn = gr.Button("开始检测", variant="primary")
                stop_btn = gr.Button("停止检测", variant="stop")
                status_text = gr.Textbox(label="系统状态", value="系统就绪", interactive=False)
                
                gr.Markdown("---")
                gr.Markdown("## 检测参数")
                confidence_slider = gr.Slider(minimum=0.1, maximum=1.0, value=0.5, step=0.05, label="置信度阈值")

                def update_confidence(conf):
                    detector.confidence = conf
                    return f"置信度已更新为: {conf}"

                confidence_slider.change(fn=update_confidence, inputs=confidence_slider, outputs=status_text)

                # 【关键改动】Gradio 流式更新逻辑重写
                def run_detection_and_update_stream():
                    start_success, start_message = detector.start_detection()
                    if not start_success:
                        blank_img = Image.new('RGB', (640, 480))
                        yield start_message, blank_img, "0.00"
                        return

                    # 初始状态
                    yield start_message, Image.new('RGB', (640, 480)), "0.00"

                    # 循环从结果队列中获取数据来更新前端
                    while detector.is_running:
                        try:
                            # 阻塞式获取最新结果，timeout防止永久阻塞
                            result_img, fps_val = detector.result_queue.get(timeout=1.0)
                            fps_str = f"{fps_val:.2f}"
                            yield start_message, result_img, fps_str
                        except queue.Empty:
                            # 如果超时未获取到新结果，说明检测线程可能卡住或已停止
                            # 检查is_running标志，如果已停止则跳出循环
                            if not detector.is_running:
                                break
                            else:
                                continue

                    # 结束后返回空白画面和状态
                    blank_img = Image.new('RGB', (640, 480))
                    yield "检测已停止", blank_img, "0.00"

                start_btn.click(fn=run_detection_and_update_stream, outputs=[status_text, result_image, fps_display])

                def stop_stream():
                    return detector.stop_detection()

                stop_btn.click(fn=stop_stream, outputs=status_text)
                
                def update_model_path(path):
                    # 这里的逻辑需要您自己实现，例如重新加载模型
                    # 注意：在检测运行时更新模型可能会导致问题，最好先停止再更新
                    return "模型更新逻辑未实现"
                update_model_btn.click(fn=update_model_path, inputs=model_path_input, outputs=model_status)

    return demo


if __name__ == "__main__":
    demo = create_interface()
    try:
        # 在局域网内访问，请将 server_name 设置为 '0.0.0.0'
        demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
    except Exception as e:
        print(f"启动Gradio失败: {e}")
    finally:
        print("\n正在关闭系统...")
        detector.stop_detection()
        print("系统已关闭")