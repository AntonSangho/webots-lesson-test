"""빨간 공을 카메라로 찾아서 로봇이 공 쪽으로 몸을 돌리는 컨트롤러.

학생이 고치는 파일입니다. 아래 'TODO' 표시된 값을 바꿔 가며 결과를 비교해 보세요.
"""

import cv2
import numpy as np
from controller import Robot

# 비례 제어 상수: 클수록 빨리 돌지만 너무 크면 흔들립니다.
P_COEFFICIENT = 0.03  # TODO: 0.01 ~ 0.08 사이에서 바꿔 보세요.

# 공을 찾지 못했을 때 제자리에서 도는 속도 (rad/s)
SEARCH_SPEED = 2.0

MAX_SPEED = 6.28  # e-puck 바퀴 최대 속도 (rad/s)

robot = Robot()
timestep = int(robot.getBasicTimeStep())

camera = robot.getDevice("camera")
camera.enable(timestep)

left_motor = robot.getDevice("left wheel motor")
right_motor = robot.getDevice("right wheel motor")
for motor in (left_motor, right_motor):
    motor.setPosition(float("inf"))  # 속도 제어 모드
    motor.setVelocity(0.0)

width = camera.getWidth()
height = camera.getHeight()
print(f"카메라 해상도: {width}x{height}, 시간 간격: {timestep} ms", flush=True)

last_log = -1.0  # 마지막으로 상태를 출력한 시각 (초)

# 카메라 영상과 빨간색 마스크를 보여 주는 창 (Visualization 탭에 나타납니다).
# 서비스에 한글 폰트가 없어 창 안의 글자는 영어로 씁니다.
SHOW_EVERY = 10  # 그리기는 느리므로 10스텝에 한 번만 갱신합니다.
step_count = 0
view = mask_view = None
plt = None
try:
    import matplotlib.pyplot as plt

    plt.ion()
    fig, (ax_image, ax_mask) = plt.subplots(1, 2, figsize=(8, 3.5))
    ax_image.set_title("Camera")
    ax_mask.set_title("Red mask")
    for ax in (ax_image, ax_mask):
        ax.set_xticks([])
        ax.set_yticks([])
    plt.show(block=False)
except Exception as error:  # 화면이 없으면 창 없이 계속 실행합니다.
    print(f"영상 창을 열 수 없습니다: {error}", flush=True)
    plt = None


def log(message):
    """상태를 1초에 한 번만 출력합니다. (출력이 너무 많아지지 않게)"""
    global last_log
    now = robot.getTime()
    if now - last_log >= 1.0:
        last_log = now
        print(f"[{now:5.1f}s] {message}", flush=True)


while robot.step(timestep) != -1:
    # 1) 카메라 영상을 NumPy 배열로 바꿉니다. (BGRA 순서, 4채널)
    image = np.frombuffer(camera.getImage(), dtype=np.uint8).reshape((height, width, 4))
    bgr = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)

    # 2) HSV로 바꾸고 빨간색만 골라냅니다.
    #    빨강은 색상(H)이 0 근처와 180 근처, 두 구간에 걸쳐 있습니다.
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask_low = cv2.inRange(hsv, np.array([0, 150, 50]), np.array([10, 255, 255]))
    mask_high = cv2.inRange(hsv, np.array([170, 150, 50]), np.array([179, 255, 255]))
    mask = cv2.bitwise_or(mask_low, mask_high)

    # 영상 창 갱신 (제어 계산과 무관합니다)
    step_count += 1
    if plt is not None and step_count % SHOW_EVERY == 0:
        try:
            if view is None:
                view = ax_image.imshow(bgr[:, :, ::-1])  # BGR -> RGB
                mask_view = ax_mask.imshow(mask, cmap="gray", vmin=0, vmax=255)
            else:
                view.set_data(bgr[:, :, ::-1])
                mask_view.set_data(mask)
            plt.pause(0.001)
        except Exception:
            plt = None

    # 3) 가장 큰 덩어리(공)의 중심 좌표를 구합니다.
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        moments = cv2.moments(largest)
        if moments["m00"] > 0:
            center_x = moments["m10"] / moments["m00"]

            # 4) 화면 가운데에서 얼마나 벗어났는지(오차)를 구합니다.
            error = center_x - width / 2

            # 5) 오차에 비례해서 두 바퀴 속도를 반대로 줍니다.
            turn = P_COEFFICIENT * error
            log(f"공 발견: 중심 x={center_x:.0f}, 오차={error:+.0f}픽셀, 회전 속도={turn:+.2f}")
            left_motor.setVelocity(max(-MAX_SPEED, min(MAX_SPEED, turn)))
            right_motor.setVelocity(max(-MAX_SPEED, min(MAX_SPEED, -turn)))
            continue

    # 공이 보이지 않으면 제자리에서 천천히 돌며 찾습니다.
    log("공이 보이지 않음: 제자리에서 돌며 찾는 중")
    left_motor.setVelocity(SEARCH_SPEED)
    right_motor.setVelocity(-SEARCH_SPEED)
