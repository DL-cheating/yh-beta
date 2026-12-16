# cj-rightear 노트 — 오른쪽 귀(안경) 만지기

## 구조
cj-leftear와 **같은 코드**에서 좌우만 바꿈 (12/10 생성). 공통 설명·설계 이유·성능 측정은 `cj-leftear/cj-model/notes.md` 참고.

```
영상 → YOLO-pose 추적(학생별 ID) → 학생마다 머리+손 영역 crop(224×224)
     → YOLO11 분류(normal / right_ear) → 학생별 횟수 집계 → 스냅샷·CSV 기록
```
- 오른쪽 = 학생 본인의 오른쪽 (카메라를 마주 보면 화면 왼쪽)

## cj-leftear와 다른 부분 (이것만 다름)
| 파일 | 변경 |
|---|---|
| common.py | `TARGET_CLASS = "right_ear"`, `TARGET_EAR, OTHER_EAR = REAR, LEAR`, `TARGET_EYE, OTHER_EYE = REYE, LEYE` |
| train.py | 결과 모델 `models/rightear_cls.pt`, 학습 기록 `runs/rightear/` |
| predict.py | 모델 경로 `models/rightear_cls.pt`, 화면 문구 |
| collect.py | `2` 키 = right_ear 녹화 |

→ 왼쪽 귀 코드를 고치면 같은 수정을 여기에도 반영할 것 (판단 규칙은 common.py)

## 순서
```
python collect.py --source tcp://10.239.48.62:8888   # 1 = normal, 2 = right_ear, 0 = 정지, q = 종료
python train.py
python predict.py --source tcp://10.239.48.62:8888
```
- 느리면 `--imgsz 640` (기본 960은 20명 교실 뒷줄 검출용)

## 데이터 수집 요령
- normal에 **왼쪽 귀 만지기**, 입·볼·턱 만지기, 머리 긁기, 필기 꼭 포함
- right_ear: 오른손/왼손(건너서), 귀/안경다리, 여러 고개 각도, 여러 자리(앞·뒤·좌·우)
- 여러 세션으로 나눠 녹화 (세션 단위로 train/val 분할)
- **왼쪽 귀 데이터와 재활용 금지 사항**: 왼쪽 귀 사진을 좌우 반전해서 오른쪽 귀 데이터로 쓰는 건 가능하지만,
  반전 이미지는 실제 카메라 각도(교실에서 학생 위치에 따른 비대칭)와 달라질 수 있으니 실제 촬영분을 우선

## 검증 (12/10)
- 왼쪽 귀 테스트 자세를 좌우 반전해서 입력 → 결과가 왼쪽 귀와 완전히 동일
  - 오른쪽 귀 4종(오른손/왼손으로 건너서/안경다리/귀 가려짐) 1.00
  - 입·볼·턱·왼쪽 귀·필기 0.00
- 사람 나오는 영상으로 predict.py 전체 실행 정상 (규칙 모드)

## 기록 파일 (12/10)
- `outputs/rightear_YYYYMMDD.csv`: 같은 날은 껐다 켜도 같은 파일에 이어서 기록, 날짜 바뀌면 새 파일
  - 열: date, session(실행 시각), no, person_id, behavior, start_time, detect_time, end_time, duration_sec, peak, snapshot
- 스냅샷: `outputs/snapshots/YYYYMMDD/`
- 엑셀로 열어 둬서 잠겨도 멈추지 않음 (보관 후 이어서 기록)

## 튜닝 기록
- (데이터 수집·학습 후 val 정확도, 실제 테스트 결과 적기)
