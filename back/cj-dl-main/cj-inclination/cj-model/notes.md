# cj-model 노트

## 1. 몸 기울기 변화 (`tilt.py`, `predict.py`)

### 전제
- 카메라: 교실 앞 벽 높은 곳(시계 위치)에서 학생들을 내려다봄 → 라즈베리파이 카메라(OV5647)로 테스트
- 평소 자세 = **고개를 숙이고 문제 푸는 자세** → 이걸 기준으로, 그보다 **더 많이 숙이면** 카운트
- 여러 학생 동시 감시: YOLO 추적(ByteTrack) ID마다 판정기 1개
- 학습 없음: 사전학습 `yolo11n-pose.pt`(COCO 17 키포인트) + 규칙 기반

### 진행 방식: 기능 하나씩 검증
- **현재: 몸 기울기(shoulder_roll)만 켜고 검증 중** (`--features` 기본값)
- bow(깊은 숙임), lateral(머리 좌우 이동)은 코드만 남기고 꺼둠 → 몸 기울기 검증 끝나면 하나씩 켜기
  - 예: `--features shoulder_roll,bow`

### 감지 항목
| 특징 | 계산 | 카운트 이름 | 세는 방향 |
|---|---|---|---|
| bow | 머리 키포인트(코·눈·귀)의 어깨 위 높이 / 어깨너비, 기준 대비 | bow_deep | 더 숙일 때만 (고개 드는 건 정상) |
| shoulder_roll | 어깨선 각도(도) | lean_left / lean_right | 양쪽 |
| lateral | 머리 좌우 위치 / 어깨너비 | shift_left / shift_right | 양쪽 |

### 위에서 내려다보는 카메라 대응
- 키포인트마다 기준값을 따로 두고 "기준 대비 변화량"을 평균 → 귀만 보이다 코가 보여도 값이 튀지 않음
- **얼굴 가림 = 깊은 숙임**: 보정 때 얼굴(코·눈)이 보였는데 지금 모두 안 보이고 어깨는 보이면 깊이 숙인 것으로 판단
  - 한계: 뒤돌아 앉아도 얼굴이 가려져 bow로 잡힐 수 있음

### 판정 로직
1. 처음 3초: 문제 푸는 자세로 기준값 보정 (`c` 키로 전체 재보정)
2. 임계값 = max(3 × 기준 std, 최소 변화량)
   - bow 0.25(어깨너비 대비), lean 10°, shift 0.25
3. 지속 시간: bow 1.5초, lean/shift 1.0초 → 필기하며 잠깐 숙이는 건 무시
4. 임계값의 70% 아래로 돌아와야 다음 카운트 (히스테리시스)
5. 정상 상태에서는 기준값을 아주 천천히 갱신 (장시간 시험 중 자세 변화 대응)

### 증거 기록 (기본 켜짐, `--no-save`로 끔) — 12/10 날짜별 파일로 변경
- `outputs/inclination_YYYYMMDD.csv`: 같은 날은 껐다 켜도 같은 파일에 이어서 기록, 날짜 바뀌면 새 파일
  - 열: date, session(실행 시각 HHMMSS), no, person_id, behavior(lean_left/lean_right), start_time, detect_time,
    end_time, duration_sec, peak_x_threshold, snapshot
  - 실행마다 학생 ID가 새로 매겨지므로 session으로 구분
- 스냅샷: `outputs/snapshots/YYYYMMDD/<세션>_<번호>_ID<n>_<행동>_<시각>.jpg` (+ `_crop.jpg`)
- CSV를 엑셀로 열어 둬서 잠기면 멈추지 않고 보관 → 닫으면 이어서 기록 (종료 때까지 잠겨 있으면 화면에 출력)
- 이전 형식(`outputs/events/<세션>/events.csv`) 폴더는 그대로 남아 있음

### 실행
```
# 라즈베리파이
while true; do rpicam-vid -t 0 -n --width 1296 --height 972 --framerate 30 --inline --listen -o tcp://0.0.0.0:8888; sleep 1; done
# 노트북
python predict.py --source tcp://10.239.48.62:8888
python predict.py --source tcp://10.239.48.62:8888 --bow-dev 0.3 --bow-dur 2   # 덜 민감하게
```

### 시뮬레이션 테스트 결과 (가짜 키포인트)
- 0.8초 짧은 숙임 → 안 셈 / 고개 들기 3초 → 안 셈
- 기준보다 0.4 더 숙임 3초 → bow_deep 1회
- 얼굴 가려질 만큼 숙임(귀만 보임) → bow_deep 1회
- 몸 15° 기울임 2초 → lean_left 1회

### 튜닝 기록
- (실제 교실 각도 테스트 후 bow-dev, bow-dur 조정 내용 적기)

## 2. 왼쪽/오른쪽 귀(안경) 만지기 — TODO
## 3. 옷(얼굴 밑) 만지기 — TODO
