# 행동 기준별 정리 (3번 준혁)

병합할 때 헷갈리지 않게 행동 기준마다 문서와 코드를 나눴습니다.

| 문서 | 행동 기준 | 백엔드 출력 | 가중치 | 코드 |
|---|---|---|---|---|
| [jh_1_absent.md](jh_1_absent.md) | 자리비움 (화장실) | 0 / 1 | x 10 | `jh_rules/jh_absent.py` |
| [jh_2_wrist_off.md](jh_2_wrist_off.md) | 손목 책상 위에 없음 (책상 밑으로 손) | 횟수 | x 2 | `jh_rules/jh_wrist_off.py` |
| [jh_3_touch_clothes.md](jh_3_touch_clothes.md) | 옷(얼굴 밑) 만지기 (터치 · 만짐) | 횟수 | x 1 | `jh_rules/jh_touch_clothes.py` |
| [jh_0_common.md](jh_0_common.md) | 공통 (사람 찾기, 좌석, 시간 세기) | | | `jh_rules/jh_common.py` |

각 문서: 판정 방법 → 기준값(모두 임의값) → 바뀐 기록 → 테스트 기록 → 남은 일
