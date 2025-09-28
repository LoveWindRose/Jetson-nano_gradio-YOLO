import cv2
import numpy as np
from flask import Flask, render_template, Response
from ctypes import c_ubyte, cast, POINTER

# 导入你的相机SDK
import mvsdk

app = Flask(__name__)

# 全局变量来持有相机句柄和帧信息
h_camera = None
p_frame_buffer = None


def init_camera():
    """
    初始化相机并开始拉流
    """
    global h_camera, p_frame_buffer  # <--- 在这里添加 p_frame_buffer
    try:
        # 枚举设备
        dev_list = mvsdk.CameraEnumerateDevice()
        if len(dev_list) < 1:
            print("错误: 未找到相机设备。")
            return False

        # 默认打开第一个设备
        dev_info = dev_list[0]
        print(f"打开相机: {dev_info.GetFriendlyName()}")

        # 初始化相机
        h_camera = mvsdk.CameraInit(dev_info)

        # 获取相机能力描述
        cap = mvsdk.CameraGetCapability(h_camera)

        # 设置ISP输出为BGR24格式
        mvsdk.CameraSetIspOutFormat(h_camera, mvsdk.CAMERA_MEDIA_TYPE_BGR8)

        # 设置相机为连续采集模式
        mvsdk.CameraSetTriggerMode(h_camera, 0)

        # 让SDK开始工作
        mvsdk.CameraPlay(h_camera)

        # 计算buffer大小
        frame_buffer_size = cap.sResolutionRange.iWidthMax * cap.sResolutionRange.iHeightMax * 3

        # 分配一块内存buffer
        p_frame_buffer = mvsdk.CameraAlignMalloc(frame_buffer_size, 16)

        print("相机初始化成功。")
        return True

    except mvsdk.CameraException as e:
        print(f"相机错误: {e.message}")
        return False
    except Exception as ex:
        print(f"发生未知错误: {ex}")
        return False


def generate_frames():
    """
    一个生成器函数，用于从相机捕获帧并以JPEG格式yield出去
    """
    global h_camera, p_frame_buffer

    while True:
        try:
            # 从SDK获取一帧图像
            p_raw_data, frame_head = mvsdk.CameraGetImageBuffer(h_camera, 200)  # 超时200ms

            # 将获取到的原始数据（pRawData）拷贝到我们自己分配的内存中
            # 这样可以调用 CameraReleaseImageBuffer 尽快释放SDK内部的buffer，提高效率
            mvsdk.CameraImageProcess(h_camera, p_raw_data, p_frame_buffer, frame_head)
            mvsdk.CameraReleaseImageBuffer(h_camera, p_raw_data)

            # 将c_void_p(pFrameBuffer)转换为numpy数组
            # 图像格式是 BGR8，所以是 3 通道
            frame_data = (c_ubyte * frame_head.uBytes).from_address(p_frame_buffer)

            # 转换为 OpenCV 的图像格式
            # 注意：数据已经是BGR格式，所以不需要颜色空间转换
            frame = np.frombuffer(frame_data, dtype=np.uint8)
            frame = frame.reshape((frame_head.iHeight, frame_head.iWidth, 3))

            # 将图像编码为JPEG格式
            (flag, encoded_image) = cv2.imencode(".jpg", frame)
            if not flag:
                continue

            # 以M-JPEG格式 yield 帧
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + bytearray(encoded_image) + b'\r\n')

        except mvsdk.CameraException as e:
            # 如果超时，说明暂时没有新图像，继续等待即可
            if e.error_code == mvsdk.CAMERA_STATUS_TIME_OUT:
                # print("获取图像超时...")
                continue
            else:
                print(f"推流时发生相机错误: {e.message}")
                break
        except Exception as ex:
            print(f"推流时发生未知错误: {ex}")
            break


@app.route('/')
def index():
    """网页主页"""
    return render_template('index.html')


@app.route('/video_feed')
def video_feed():
    """视频流路由"""
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


if __name__ == '__main__':
    if init_camera():
        # 启动Flask应用
        # host='0.0.0.0' 让局域网内的其他设备也可以访问
        app.run(host='0.0.0.0', port=5000, debug=False)
    else:
        print("程序启动失败，请检查相机连接或驱动。")

    # 清理资源
    if h_camera:
        mvsdk.CameraUnInit(h_camera)
    if p_frame_buffer:
        mvsdk.CameraAlignFree(p_frame_buffer)