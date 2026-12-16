"""1) 자리비움 (화장실) → 백엔드 출력 0 / 1, 가중치 x 10

방법: COCO + YOLO
  자리 영역에 앉은 사람(어깨 중간점 기준)이 ABSENT_SEC 이상 없으면 자리비움 1회.
  한 번이라도 있으면 판정 1.
"""

NAME = "자리비움"
ABSENT_SEC = 3.0


def judge(person, seat):
    """자리비움 조건: 이 자리에 배정된 사람이 없음"""
    return person is None
