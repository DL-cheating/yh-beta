"""2) 손목 책상 위에 없음 → 백엔드 출력 횟수, 가중치 x 2 (사전경고 했음)

방법: YOLO pose
  '손이나 손목이 책상 밑으로 간 것'만 셈. 한 손만 내려가도 됨.
  - 손목이 책상의 몸 쪽 모서리에 걸림 (책상 밑으로 내린 손을 AI 가 모서리에 찍는 경우가 많음)
  - 손목이 모서리 근처에서 사라짐 (책상 밑으로 들어가 가려짐) → 다시 보일 때까지 '책상 밑'
  그 상태가 WRIST_SEC 이상 이어지면 1회.

  세지 않는 것 (12/11): 손목이 화면 밖으로 나감, 공중에서 팔을 휘저음, 얼굴·옷 쪽으로 올라가서 가려짐,
  옷 만지기 영역 안의 손목 → 팔 휘젓기 같은 동작은 다른 팀원 담당이라 섞이지 않게 함
  12/11 오후: '책상 영역보다 아래에 보이는 손목'은 뺌. 카메라가 앞쪽 높은 곳이라
  책상 영역 아래에 보이는 손목은 책상 밑이 아니라 책상 위 카메라 쪽에 올려 둔 손이었음 (두 사람 녹화 S2 3회 오탐)
"""

from .jh_common import KP_CONF, L_WR, R_WR

NAME = "손목 책상 밖"
WRIST_SEC = 2.0
# 책상 모서리 띠 (임의값). 책상 밑으로 내린 손목이 책상의 몸 쪽 모서리 근처에 찍힘
EDGE_IN = 0.2     # 모서리에서 책상 안쪽(필기하는 쪽)으로 책상 높이의 이 비율까지
EDGE_OUT = 0.0    # 모서리에서 몸 쪽(위)으로 책상 높이의 이 비율까지 (12/11: 어깨 0.3배 → 0, 배·가슴 쪽 손까지 잡혀서)

_last = {}  # (자리, 손목) → 마지막으로 보인 곳이 '책상 모서리'였는지


def judge(person, seat):
    sid = seat["id"]
    if person is None:
        _last.pop((sid, L_WR), None)
        _last.pop((sid, R_WR), None)
        return False
    k, kc = person["kxy"], person["kc"]
    _, top, _, bottom = seat["desk"]
    h = bottom - top

    def under(j):
        if kc[j] >= KP_CONF:
            y = k[j][1]
            u = top - EDGE_OUT * h <= y <= top + EDGE_IN * h  # 옷 만지기 영역은 책상 윗면보다 위라 겹치지 않음
            _last[(sid, j)] = u
            return u
        return _last.get((sid, j), False)  # 안 보이면: 마지막에 모서리였을 때만 계속 '책상 밑'

    return under(L_WR) or under(R_WR)
