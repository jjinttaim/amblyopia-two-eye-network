# Amblyopia treatment in a two-eye artificial neural network

**English summary.** A two-pathway convolutional network ("amblyopic eye" and "fellow eye") is reared with one eye blurred, which leaves an acuity deficit on a tumbling-E task. Treatment conditions (covering the fellow eye for h hours per model day, blurring it, showing it noise or an unrelated optotype) are then compared for the gain of the amblyopic eye and the loss of the fellow eye. Hypotheses, conditions, inclusion rule, tests and decision criteria were fixed in a written protocol before the confirmatory run. This repository holds the code and the two documents (in Korean). The results describe the model and are not treatment advice.

---

## 무엇을 하는 연구인가

한쪽 눈 입력을 흐리게 하여 약시를 만든 두 눈 인공신경망에서 치료의 용량(가림 시간), 방식(가림·흐림·잡음·무관한 시표), 비용(건강한 눈의 시력 손실)을 비교한다. 시력은 E 시표 4지선다 과제에서 정답률 62.5%가 되는 시표 크기로 재고, 문턱 0.1 log 단위를 시력표 한 줄로 환산한다.

이 결과는 모델에 관한 것이며 실제 치료에 대한 권고가 아니다.

## 구성

| 경로 | 내용 |
|---|---|
| `docs/amblyopia_protocol_v1.md` | 본 실험 전에 고정한 프로토콜(가설, 조건, 포함 규칙, 검정 19개, 판정 기준). 부록 A에 코드 파일의 SHA-256이 있다. |
| `docs/amblyopia_results_v1.md` | 본 실험 결과 보고서 (그림은 `docs/figures/`) |
| `exp/core.py` | 모델, 자극, 학습, 시력 측정 |
| `exp/conditions.py` | 시드 목록과 치료 조건 정의 |
| `exp/run.py` | 실행기 (키우기 → 포함 규칙 적용 → 치료) |
| `exp/analyze.py` | 사전에 고정한 통계 분석 |
| `exp/power_table.csv` | 표본 크기 결정에 쓴 검정력 표 |
| `exp/figs.py` | 기술용 그림 (확증 분석에 포함되지 않음) |
| `trace.py` | 망 하나의 치료 경과를 며칠 간격으로 다시 재는 스크립트 (예시 그림용) |
| `pilot/` | 가설을 세우기 전에 수행한 탐색 실험 코드와 조건 목록 |

`exp/core.py`, `exp/conditions.py`, `exp/run.py`, `exp/analyze.py`는 프로토콜 부록 A의 SHA-256과 일치한다(`shasum -a 256 exp/*.py`로 확인할 수 있다).

## 실행

```
cd exp
python run.py rear 16      # 모든 망을 키우고 치료 전 시력을 잰다 (16은 작업 프로세스 수)
python run.py select       # 포함 규칙 적용
python run.py treat 16     # 포함된 망마다 모든 치료 조건 실행
python analyze.py          # 검정 19개와 조건별 요약
python figs.py confirm     # 그림 3개
cd .. && python trace.py 1022 P6 10   # 망 1022, 가림 6시간, 10일 간격 측정
```

`EXP_PROFILE=validation`을 주면 본 실험과 겹치지 않는 시드로 파이프라인만 점검한다. 끝난 작업은 건너뛰므로 중단된 단계는 다시 실행하면 이어진다.

실행 환경: Python 3.11, torch 2.13.0, numpy 2.4.6, scipy 1.17.1, pandas 2.3.3, matplotlib 3.11.0, CPU만 사용. 본 실험(망 82개 키우기, 치료 조건 720개)은 18코어 컴퓨터에서 작업 프로세스 16개로 약 8시간 걸렸다.

## 결과 요약

미리 정한 검정 19개 가운데 17개가 지지되었고 2개는 판정할 수 없었으며 반박된 것은 없었다. 수치와 판정 불가 항목의 설명은 `docs/amblyopia_results_v1.md`에 있다.

## 이 저장소에 없는 것

- 결과 파일(조건별 요약, 검정표, 원자료)과 키운 망의 가중치
- 논문 원고와 그 생성 스크립트
- 프로토콜이 근거 문서로 든 주제 확정안 `amblyopia_topic_final.md` (탐색 점검 결과)
- 설명용 그림(모델 구조, 조건별 입력, 치료 경과)을 그린 코드

## 알려 둘 점

- **날짜**: 이 저장소는 본 실험이 끝난 뒤에 만들었다. 따라서 커밋 날짜는 프로토콜이 실험 전에 고정되었다는 증거가 되지 않는다. 확인할 수 있는 것은 코드가 프로토콜 부록 A의 해시와 일치한다는 점이다.
- **생성형 인공지능 사용**: 실험 설계, 코드 작성, 실행, 통계 분석은 생성형 인공지능을 사용하여 수행하였다.
- **정정**: 프로토콜 15절 표의 "Blais, Gaier, Xiao (2021), ARVO 초록"은 서지 정보가 틀렸다. 올바른 정보는 B. Blais, E. Gaier, S. Xiao, Modeling amblyopia treatment responses through principles of synaptic plasticity, Investigative Ophthalmology & Visual Science, 63(7), 1236–A0344, 2022 (학회 초록)이다. 프로토콜은 고정된 기록이므로 본문을 고치지 않고 여기에 적는다.
- **라이선스**: 정하지 않았다.
