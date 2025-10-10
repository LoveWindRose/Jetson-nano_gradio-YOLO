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

        # 【置信度功能新增】初始化置信度阈值
        self.confidence = 0.5

        # 初始化用于计算FPS的变量
        self.fps = 0.0
        self.frame_count = 0
        self.start_time = time.time()

        self.camera_handle = None
        self.is_running = False
        self.current_frame = None
        self.detection_result = None
        self.frame_queue = queue.Queue(maxsize=2)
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
                if not self.frame_queue.full():
                    self.frame_queue.put(frame)
            time.sleep(0.01)

    def detection_loop(self):
        class_names = {0: 'diesi', 1: 'quesi', 2: 'sansi'}

        while self.is_running:
            try:
                frame = self.frame_queue.get(timeout=1.0)
                
                # 【置信度功能修改】在推理时传入置信度参数
                results = self.model(frame, conf=self.confidence, verbose=False)
                
                # 在这里计算FPSy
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
        self.camera_thread = threading.Thread(target=self.camera_loop)
        self.detection_thread = threading.Thread(target=self.detection_loop)
        self.camera_thread.start()
        self.detection_thread.start()
        return True, "检测已启动"

    def stop_detection(self):
        if not self.is_running:
            return "检测未运行"
        self.is_running = False
        if self.camera_thread: self.camera_thread.join()
        if self.detection_thread: self.detection_thread.join()
        
        self.fps = 0.0

        self.release_camera()
        self.current_frame = None
        self.detection_result = None
        with self.frame_queue.mutex:
            self.frame_queue.queue.clear()
        return "检测已停止"

    def get_current_result(self):
        if self.detection_result is not None:
            return Image.fromarray(cv2.cvtColor(self.detection_result, cv2.COLOR_BGR2RGB))
        else:
            blank = np.zeros((480, 640, 3), dtype=np.uint8)
            return Image.fromarray(blank)


detector = CameraYOLODetector(model_path="best.engine")

def create_interface():
    with gr.Blocks(title="工业相机YOLO检测系统") as demo:
        gr.Markdown("# 工业相机YOLO检测系统 (Jetson Orin Nano)")
        gr.Markdown("使用工业相机和TensorRT引擎进行实时YOLO目标检测")

        with gr.Row():
            with gr.Column(scale=2):
                result_image = gr.Image(
                    label="检测结果", type="pil", interactive=False,
                )
            with gr.Column(scale=1):
                gr.Markdown("## 控制面板")
                fps_display = gr.Textbox(label="Detection FPS", value="0.00", interactive=False)
                model_path_input = gr.Textbox(
                    label="模型路径 (.engine)", value="best.engine", placeholder="输入TensorRT引擎路径"
                )
                update_model_btn = gr.Button("更新模型", variant="secondary")
                model_status = gr.Textbox(label="模型状态", interactive=False)
                gr.Markdown("---")
                start_btn = gr.Button("开始检测", variant="primary")
                stop_btn = gr.Button("停止检测", variant="stop")
                status_text = gr.Textbox(
                    label="系统状态", value="系统就绪", interactive=False
                )
                
                # 【置信度功能新增】在这里把滑块和相关逻辑加回来
                gr.Markdown("---")
                gr.Markdown("## 检测参数")
                confidence_slider = gr.Slider(
                    minimum=0.1, maximum=1.0, value=0.5, step=0.05, label="置信度阈值"
                )

                def update_confidence(conf):
                    detector.confidence = conf
                    return f"置信度已更新为: {conf}"

                confidence_slider.change(
                    fn=update_confidence,
                    inputs=confidence_slider,
                    outputs=status_text  # 更新状态栏以提供反馈
                )

                # Gradio 流式更新逻辑
                def run_detection_and_update_stream():
                    start_success, start_message = detector.start_detection()
                    if not start_success:
                        blank_img = Image.new('RGB', (640, 480))
                        yield start_message, blank_img, "0.00"
                        return

                    yield start_message, detector.get_current_result(), f"{detector.fps:.2f}"

                    while detector.is_running:
                        result_img = detector.get_current_result()
                        fps_str = f"{detector.fps:.2f}"
                        yield start_message, result_img, fps_str
                        time.sleep(0.05)

                    blank_img = Image.new('RGB', (640, 480))
                    yield "检测已停止", blank_img, "0.00"

                start_btn.click(
                    fn=run_detection_and_update_stream,
                    outputs=[status_text, result_image, fps_display]
                )

                def stop_stream():
                    return detector.stop_detection()

                stop_btn.click(
                    fn=stop_stream,
                    outputs=status_text
                )
                
                # (更新模型的逻辑可以保持不变)
                def update_model_path(path):
                    # ...
                    pass
                update_model_btn.click(fn=update_model_path, inputs=model_path_input, outputs=model_status)


    return demo


if __name__ == "__main__":
    demo = create_interface()
    try:
        demo.launch(
            server_name="127.0.0.1",
            server_port=7860,
            share=False
        )
    except KeyboardInterrupt:
        print("\n正在关闭系统...")
        detector.stop_detection()
        print("系统已关闭")