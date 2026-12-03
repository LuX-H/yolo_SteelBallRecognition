# Made by YinShuang Huang 2026.8

from maix import camera, image, nn, app, time, network, http, err, uart
import _thread

from ball_position import (
    AdaptiveAlphaBetaFilter,
    axis_point,
    position_from_pixel,
    validate_calibration,
)

LOW_LATENCY_MODE = True    
LENS_CORR_STRENGTH = 0.6
DETECTION_CONFIDENCE = 0.50

AXIS_START_CM = 0
AXIS_END_CM = 23.4  
AXIS_Y_OFFSET = 18

PIPE_CENTER_CM = (AXIS_START_CM + AXIS_END_CM) / 2

MODEL_PATH = "models/yolo26_all_maixcam_yolo26_480_160/yolo26_all.mud"

ENABLE_STREAM = True
WIFI_AP_SSID = "MaixCAM_SteelBall"
WIFI_AP_PASS = "12345678"
JPEG_QUALITY = 40
STREAM_FPS = 20

SERIAL_PORT = "/dev/ttyS0"
SERIAL_BAUD = 115200

detector = nn.YOLO26(model=MODEL_PATH, dual_buff=not LOW_LATENCY_MODE)

axis_y = detector.input_height() // 2 + AXIS_Y_OFFSET
AXIS_START_PX = (56, axis_y)    
AXIS_END_PX = (405, axis_y)     

AXIS_SPAN_PX = AXIS_END_PX[0] - AXIS_START_PX[0]
AXIS_SPAN_CM = AXIS_END_CM - AXIS_START_CM

PIPE_PX = AXIS_SPAN_PX
CM_PER_PX = AXIS_SPAN_CM / AXIS_SPAN_PX

CROP_X = 20        
CROP_Y = 6      
CROP_W = 440       
CROP_H = 147     

SCALE_X = CROP_W / detector.input_width()
SCALE_Y = CROP_H / detector.input_height()

cam = camera.Camera(detector.input_width(), detector.input_height(), detector.input_format())

validate_calibration(
    AXIS_START_PX, AXIS_END_PX,
    AXIS_START_CM, AXIS_END_CM,
    detector.input_width(), detector.input_height(),
)


ser = uart.UART(SERIAL_PORT, SERIAL_BAUD)
print(f"[UART] 打开 {SERIAL_PORT} {SERIAL_BAUD}")

position_filter = AdaptiveAlphaBetaFilter(reset_ms=2000)

stream_lock = _thread.allocate_lock()
shared_jpg = None

GREEN = image.Color.from_rgb(0, 255, 0)
BLUE = image.Color.from_rgb(0, 0, 255)
RED = image.Color.from_rgb(255, 0, 0)
YELLOW = image.Color.from_rgb(255, 255, 0)  

def stream_thread():
    print("[WiFi] 启动热点 ...")
    w = network.wifi.Wifi()
    w.start_ap(WIFI_AP_SSID, WIFI_AP_PASS)
    ip = w.get_ip()
    print(f"[Stream] http://{ip}:8000/")

    stream = http.JpegStreamer(port=8000)
    stream.set_html("""<!DOCTYPE html>
<html><head>
<style>*{margin:0;padding:0;overflow:hidden;background:#000}
img{width:100vw;height:100vh;object-fit:contain}
</style></head>
<body><img src="/stream"></body></html>""")
    stream.start()

    frame_ms = 1000 // STREAM_FPS
    while not app.need_exit():
        t = time.ticks_ms()
        with stream_lock:
            jpg = shared_jpg
        if jpg is not None:
            stream.write(jpg)
        elapsed = time.ticks_ms() - t
        sleep = frame_ms - elapsed
        if sleep > 0:
            time.sleep_ms(int(sleep))

if ENABLE_STREAM:
    _thread.start_new_thread(stream_thread, ())

DETECT_EVERY_N = 1        
SERIAL_INTERVAL_MS = 50  

last_ms = time.ticks_ms()
loop_ms = 1000
frame_idx = 0
last_send_ms = time.ticks_ms() 
last_box = None           
last_offset = 0.0       
last_velocity = 0.0       
last_had_ball = False
fps_count = 0          
fps_last_ms = time.ticks_ms()
fps_display = 0.0

while not app.need_exit():
    frame_idx += 1
    loop_ms = time.ticks_ms() - last_ms
    last_ms = time.ticks_ms()

    fps_count += 1
    now_fps = time.ticks_ms()
    if now_fps - fps_last_ms >= 500:
        fps_display = fps_count * 1000.0 / (now_fps - fps_last_ms)
        fps_count = 0
        fps_last_ms = now_fps

    img = cam.read()
    if LENS_CORR_ENABLE:
        img = img.lens_corr(strength=LENS_CORR_STRENGTH)
    now_ms = time.ticks_ms()

    if DETECT_EVERY_N == 1 or frame_idx % DETECT_EVERY_N == 1:
        img_detect = img.crop(CROP_X, CROP_Y, CROP_W, CROP_H)
        img_detect = img_detect.resize(detector.input_width(), detector.input_height())

        objs = detector.detect(img_detect, conf_th=DETECTION_CONFIDENCE, iou_th=0.45)
        ball = max(objs, key=lambda obj: obj.score) if objs else None
        if ball is not None:
            bx = CROP_X + ball.x * SCALE_X
            by = CROP_Y + ball.y * SCALE_Y
            bw = ball.w * SCALE_X
            bh = ball.h * SCALE_Y
            filtered_x, filtered_y = position_filter.update(
                bx + bw * 0.5, by + bh * 0.5, now_ms)
            position_cm, _, _ = position_from_pixel(
                (filtered_x, filtered_y),
                AXIS_START_PX, AXIS_END_PX,
                AXIS_START_CM, AXIS_END_CM,
            )
            last_offset = position_cm - PIPE_CENTER_CM
            last_velocity = position_filter.vx * CM_PER_PX 
            last_box = (bx, by, bw, bh)
            last_had_ball = True
        else:
            position_filter.mark_missing(now_ms)
            last_had_ball = last_box is not None

    if last_had_ball:

        img.draw_rect(int(last_box[0]), int(last_box[1]),
                      int(last_box[2]), int(last_box[3]), GREEN, 2)


    img.draw_line(AXIS_START_PX[0], AXIS_START_PX[1],
                  AXIS_END_PX[0], AXIS_END_PX[1], BLUE, 2)
    for ex, ey in (AXIS_START_PX, AXIS_END_PX):
        img.draw_line(ex - 5, ey, ex + 5, ey, RED, 2) 
        img.draw_line(ex, ey - 5, ex, ey + 5, RED, 2)   

    img.draw_string(5, 3, f"FPS:{fps_display:.0f}", YELLOW, 1.2, 2)
    jpg = img.compress(quality=JPEG_QUALITY)
    with stream_lock:
        shared_jpg = jpg

    if now_ms - last_send_ms >= SERIAL_INTERVAL_MS:
        last_send_ms = now_ms
        if last_had_ball:
            ser.write_str(f"{last_offset:.2f},{last_velocity:.2f}*\n")
        else:
            ser.write_str("0.00,0.00*\n")
