"""공을 로봇 주위의 원 위에서 천천히 움직이는 보조 컨트롤러입니다. (학생이 고치지 않습니다.)"""

import math

from controller import Supervisor

RADIUS = 0.5       # 원의 반지름 (m)
SPEED = 0.4        # 공이 원을 도는 각속도 (rad/s)
START_ANGLE = 1.0  # 시작 각도 (rad)
HEIGHT = 0.04      # 공 중심의 높이 (m), 공의 반지름과 같음

supervisor = Supervisor()
timestep = int(supervisor.getBasicTimeStep())
translation = supervisor.getSelf().getField("translation")

while supervisor.step(timestep) != -1:
    angle = START_ANGLE + SPEED * supervisor.getTime()
    translation.setSFVec3f([RADIUS * math.cos(angle), RADIUS * math.sin(angle), HEIGHT])
