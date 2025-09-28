#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基于Gradio的相机检测Web界面
适用于Jetson Orin Nano + 迈德威视相机SDK + TensorRT推理引擎
"""

import gradio as gr
import cv2
import numpy as np
import threading
import time
import queue
from pathlib import Path
import logging
from typing import Optional, Tuple, Any
import traceback

# 导入相机SDK
try:
    import mvsdk
except ImportError as e:
    print(f"相机SDK导入失败: {e}")
    mvsdk = None

# TensorRT推理相关导入
try:
    import tensorrt as trt
    import pycuda.driver as cuda
    import pycuda.autoinit
except ImportError as e:
    print(f"TensorRT相关库导入失败: {e}")
    trt = None

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TensorRTInference:
    """TensorRT推理引擎包装类"""

    def __init__(self, engine_path: str):
        self.engine_path = engine_path
        self.engine = None
        self.context = None
        self.inputs = []
        self.outputs = []
        self.bindings = []
        self.stream = None

        self.load_engine()

    def load_engine(self):
        """加载TensorRT引擎"""
        if not trt:
            raise RuntimeError("TensorRT未正确安装")

        try:
            # 创建TensorRT运行时
            TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
            runtime = trt.Runtime(TRT_LOGGER)

            # 读取引擎文件
            with open(self.engine_path, 'rb') as f:
                engine_data = f.read()

            # 反序列化引擎
            self.engine = runtime.deserialize_cuda_engine(engine_data)
            self.context = self.engine.create_execution_context()

            # 创建CUDA流
            self.stream = cuda.Stream()

            # 分配内存
            self._allocate_buffers()

            logger.info(f"TensorRT引擎加载成功: {self.engine_path}")

        except Exception as e:
            logger.error(f"TensorRT引擎加载失败: {e}")
            raise

    def _allocate_buffers(self):
        """分配输入输出内存"""
        for binding in self.engine:
            binding_idx = self.engine.get_binding_index(binding)
            size = trt.volume(self.engine.get_binding_shape(binding_idx))
            dtype = trt.nptype(self.engine.get_binding_dtype(binding_idx))

            # 分配主机和设备内存
            host_mem = cuda.pagelocked_empty(size, dtype)
            device_mem = cuda.mem_alloc(host_mem.nbytes)

            self.bindings.append(int(device_mem))

            if self.engine.binding_is_input(binding):
                self.inputs.append({'host': host_mem, 'device': device_mem})
            else:
                self.outputs.append({'host': host_mem, 'device': device_mem})

    def infer(self, input_data: np.ndarray) -> np.ndarray:
        """执行推理"""
        try:
            # 复制输入数据到主机内存
            np.copyto(self.inputs[0]['host'], input_data.ravel())

            # 复制输入数据到设备
            cuda.memcpy_htod_async(self.inputs[0]['device'], self.inputs[0]['host'], self.stream)

            # 执行推理
            self.context.execute_async_v2(bindings=self.bindings, stream_handle=self.stream.handle)

            # 复制输出数据到主机
            cuda.memcpy_dtoh_async(self.outputs[0]['host'], self.outputs[0]['device'], self.stream)

            # 同步流
            self.stream.synchronize()

            return self.outputs[0]['host'].copy()

        except Exception as e:
            logger.error(f"推理执行失败: {e}")
            raise


class CameraManager:
    """相机管理类"""

    def __init__(self):
        self.camera_handle = None
        self.is_capturing = False
        self.frame_queue = queue.Queue(maxsize=5)
        self.capture_thread = None

    def initialize_camera(self) -> bool:
        """初始化相机"""
        if not mvsdk:
            logger.error("相机SDK未可用")
            return False

        try:
            # 初始化SDK
            mvsdk.CameraSdkInit(1)

            # 枚举相机设备
            camera_list = mvsdk.CameraEnumerateDevice()
            if not camera_list:
                logger.error("未发现相机设备")
                return False

            # 初始化第一个相机
            self.camera_handle = mvsdk.CameraInit(camera_list[0], -1, -1)

            # 获取相机能力描述
            cap = mvsdk.CameraGetCapability(self.camera_handle)

            # 设置相机参数
            monoCamera = (cap.sIspCapacity.bMonoSensor != 0)

            if monoCamera:
                mvsdk.CameraSetIspOutFormat(self.camera_handle, mvsdk.CAMERA_MEDIA_TYPE_MONO8)
            else:
                mvsdk.CameraSetIspOutFormat(self.camera_handle, mvsdk.CAMERA_MEDIA_TYPE_RGB8)

            # 开始采集
            mvsdk.CameraPlay(self.camera_handle)

            logger.info("相机初始化成功")
            return True

        except Exception as e:
            logger.error(f"相机初始化失败: {e}")
            return False

    def start_capture(self):
        """开始图像采集"""
        if not self.camera_handle:
            return False

        self.is_capturing = True
        self.capture_thread = threading.Thread(target=self._capture_loop)
        self.capture_thread.daemon = True
        self.capture_thread.start()
        return True

    def stop_capture(self):
        """停止图像采集"""
        self.is_capturing = False
        if self.capture_thread:
            self.capture_thread.join(timeout=1.0)

    def _capture_loop(self):
        """图像采集循环"""
        while self.is_capturing and self.camera_handle:
            try:
                # 获取一帧图像
                pRawData, FrameHead = mvsdk.CameraGetImageBuffer(self.camera_handle, 200)

                # 计算RGB缓冲区大小
                if FrameHead.uiMediaType == mvsdk.CAMERA_MEDIA_TYPE_MONO8:
                    channels = 1
                else:
                    channels = 3

                # 分配RGB缓冲区
                rgb_size = FrameHead.iWidth * FrameHead.iHeight * channels
                rgb_buffer = mvsdk.CameraAlignMalloc(rgb_size, 16)

                # 图像处理
                mvsdk.CameraImageProcess(self.camera_handle, pRawData, rgb_buffer, FrameHead)

                # 转换为numpy数组
                frame_data = (mvsdk.c_ubyte * rgb_size).from_address(rgb_buffer)
                frame = np.frombuffer(frame_data, dtype=np.uint8)

                if channels == 1:
                    frame = frame.reshape((FrameHead.iHeight, FrameHead.iWidth))
                    frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
                else:
                    frame = frame.reshape((FrameHead.iHeight, FrameHead.iWidth, 3))

                # 将帧添加到队列
                if not self.frame_queue.full():
                    self.frame_queue.put(frame.copy())

                # 释放缓冲区
                mvsdk.CameraReleaseImageBuffer(self.camera_handle, pRawData)
                mvsdk.CameraAlignFree(rgb_buffer)

            except Exception as e:
                logger.error(f"图像采集错误: {e}")
                time.sleep(0.01)

    def get_frame(self) -> Optional[np.ndarray]:
        """获取最新帧"""
        try:
            return self.frame_queue.get_nowait()
        except queue.Empty:
            return None

    def cleanup(self):
        """清理资源"""
        self.stop_capture()
        if self.camera_handle:
            mvsdk.CameraUnInit(self.camera_handle)
            self.camera_handle = None


class DetectionApp:
    """检测应用主类"""

    def __init__(self, engine_path: str):
        self.camera_manager = CameraManager()
        self.inference_engine = None
        self.is_running = False

        # 初始化推理引擎
        if Path(engine_path).exists():
            try:
                self.inference_engine = TensorRTInference(engine_path)
                logger.info("推理引擎初始化成功")
            except Exception as e:
                logger.error(f"推理引擎初始化失败: {e}")
        else:
            logger.warning(f"推理引擎文件不存在: {engine_path}")

    def start_camera(self) -> Tuple[bool, str]:
        """启动相机"""
        try:
            if self.camera_manager.initialize_camera():
                if self.camera_manager.start_capture():
                    self.is_running = True
                    return True, "相机启动成功"
                else:
                    return False, "相机采集启动失败"
            else:
                return False, "相机初始化失败"
        except Exception as e:
            return False, f"启动相机时出错: {str(e)}"

    def stop_camera(self) -> str:
        """停止相机"""
        try:
            self.is_running = False
            self.camera_manager.cleanup()
            return "相机已停止"
        except Exception as e:
            return f"停止相机时出错: {str(e)}"

    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """图像预处理"""
        # 根据你的模型需求调整预处理步骤
        # 这里是一个通用的例子

        # 调整大小（假设模型输入是640x640）
        input_size = (640, 640)
        image_resized = cv2.resize(image, input_size)

        # 归一化
        image_normalized = image_resized.astype(np.float32) / 255.0

        # 转换为CHW格式
        image_chw = np.transpose(image_normalized, (2, 0, 1))

        # 添加batch维度
        image_batch = np.expand_dims(image_chw, axis=0)

        return image_batch

    def postprocess_results(self, output: np.ndarray, original_image: np.ndarray) -> np.ndarray:
        """后处理推理结果"""
        # 根据你的模型输出格式调整后处理步骤
        # 这里是一个通用的目标检测后处理例子

        result_image = original_image.copy()

        # 假设输出格式为 [batch, num_detections, 6] (x1, y1, x2, y2, conf, class)
        # 你需要根据实际的模型输出格式调整这部分代码

        if output.ndim >= 2 and output.shape[-1] >= 6:
            detections = output.reshape(-1, output.shape[-1])

            h, w = original_image.shape[:2]

            for detection in detections:
                conf = detection[4]
                if conf > 0.5:  # 置信度阈值
                    x1, y1, x2, y2 = detection[:4]
                    # 坐标转换到原图尺寸
                    x1 = int(x1 * w / 640)
                    y1 = int(y1 * h / 640)
                    x2 = int(x2 * w / 640)
                    y2 = int(y2 * h / 640)

                    # 绘制边界框
                    cv2.rectangle(result_image, (x1, y1), (x2, y2), (0, 255, 0), 2)

                    # 绘制置信度
                    cv2.putText(result_image, f'{conf:.2f}', (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        return result_image

    def process_frame(self) -> Tuple[Optional[np.ndarray], str]:
        """处理单帧图像"""
        if not self.is_running:
            return None, "相机未启动"

        try:
            # 获取最新帧
            frame = self.camera_manager.get_frame()
            if frame is None:
                return None, "无可用帧"

            # 如果有推理引擎，进行检测
            if self.inference_engine:
                # 预处理
                input_data = self.preprocess_image(frame)

                # 推理
                output = self.inference_engine.infer(input_data)

                # 后处理
                result_frame = self.postprocess_results(output, frame)

                return result_frame, "检测完成"
            else:
                return frame, "仅显示相机画面（推理引擎未加载）"

        except Exception as e:
            error_msg = f"处理帧时出错: {str(e)}"
            logger.error(error_msg)
            return None, error_msg


# 全局应用实例
app = None


def initialize_app():
    """初始化应用"""
    global app
    engine_path = "best.engine"  # 你的engine文件路径
    app = DetectionApp(engine_path)


def start_camera():
    """启动相机的Gradio回调函数"""
    if app is None:
        return "应用未初始化", gr.update()

    success, message = app.start_camera()
    if success:
        return message, gr.update(interactive=True)
    else:
        return message, gr.update()


def stop_camera():
    """停止相机的Gradio回调函数"""
    if app is None:
        return "应用未初始化", gr.update()

    message = app.stop_camera()
    return message, gr.update(interactive=False)


def get_video_frame():
    """获取视频帧的Gradio回调函数"""
    if app is None:
        return None

    frame, message = app.process_frame()
    return frame


def create_interface():
    """创建Gradio界面"""

    with gr.Blocks(title="相机检测系统", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# �� 相机实时检测系统")
        gr.Markdown("基于迈德威视相机SDK和TensorRT推理引擎的实时检测系统")

        with gr.Row():
            with gr.Column(scale=3):
                # 视频显示区域
                video_output = gr.Image(
                    label="实时画面",
                    type="numpy",
                    streaming=True,
                    show_download_button=True,
                    height=480
                )

                # 控制按钮
                with gr.Row():
                    start_btn = gr.Button("�� 启动相机", variant="primary", size="lg")
                    stop_btn = gr.Button("⏹️ 停止相机", variant="secondary", size="lg")

                # 状态显示
                status_text = gr.Textbox(
                    label="系统状态",
                    value="系统就绪",
                    interactive=False,
                    lines=2
                )

            with gr.Column(scale=1):
                gr.Markdown("### �� 系统信息")

                with gr.Group():
                    gr.Markdown("#### 相机状态")
                    camera_status = gr.HTML("❌ 未连接")

                    gr.Markdown("#### 推理引擎")
                    engine_status = gr.HTML("❌ 未加载" if app is None or app.inference_engine is None else "✅ 已加载")

                with gr.Group():
                    gr.Markdown("#### 检测参数")
                    confidence_threshold = gr.Slider(
                        minimum=0.1,
                        maximum=1.0,
                        value=0.5,
                        step=0.05,
                        label="置信度阈值"
                    )

                with gr.Group():
                    gr.Markdown("#### 系统说明")
                    gr.Markdown("""
                    - 点击"启动相机"开始实时检测
                    - 系统将自动处理每一帧图像
                    - 检测结果会实时显示在左侧画面中
                    - 可以调整置信度阈值过滤检测结果
                    """)

        # 事件绑定
        start_btn.click(
            fn=start_camera,
            outputs=[status_text, video_output]
        )

        stop_btn.click(
            fn=stop_camera,
            outputs=[status_text, video_output]
        )

        # 实时视频流
        demo.load(
            fn=get_video_frame,
            outputs=video_output,
            every=0.1,  # 100ms更新一次，相当于10FPS
            show_progress=False
        )

    return demo


def main():
    """主函数"""
    # 初始化应用
    initialize_app()

    # 创建界面
    demo = create_interface()

    # 启动服务
    try:
        demo.launch(
            server_name="0.0.0.0",  # 允许外部访问
            server_port=7860,  # 端口号
            share=False,  # 不创建公共链接
            show_error=True,  # 显示错误信息
            quiet=False  # 显示启动信息
        )
    except KeyboardInterrupt:
        print("\n正在关闭服务...")
    finally:
        # 清理资源
        if app:
            app.stop_camera()


if __name__ == "__main__":
    main()