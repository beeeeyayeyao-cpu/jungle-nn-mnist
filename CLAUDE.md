# 프로젝트 지침 — 신경망 MNIST (NumPy)

MODE: learning

@ARCHITECTURE.md
@env/ai-collab-rules/rules/ai-collab-coding-discipline.md
@env/ai-collab-rules/rules/ai-collab-change-summary.md
@env/ai-collab-rules/rules/ai-collab-quality-alarms.md
@env/ai-collab-rules/rules/ai-collab-design-briefing.md
@env/ai-collab-rules/rules/ai-collab-repo-setup.md

## 과제
- 명세: `신경망 과제 원문.md`. 이 파일과 충돌하면 명세가 우선
- 템플릿: krafton-jungle/mnist-lab-v2. 이 폴더가 팀 저장소 루트 (jungle13-mini-llm/jungle-nn-mnist)
- 진행: Day1 forward → Day2 backward + gradient check → Day3 SGD·train 연결. 1주차 월요일까지 완료, 목요일 13시 README 발표 4분
- 구조 고정: 784 → Affine(128) → ReLU → Affine(10) → SoftmaxWithLoss, SGD lr 0.1, batch 128, epoch 10

## 과제 규칙
- 허용: numpy, math, random, time, matplotlib, pytest. 금지: torch, tensorflow, jax, sklearn, 자동미분
- `# TODO` 본문은 AI가 작성한다 (사용자 결정)
- 작성 후 그 함수의 수식 · shape · 호출 위치를 흐름 지도 화살표 기준으로 설명한다. 목표는 원문 7절 완료 기준 "코드 없이 수식과 shape 설명"을 사용자가 할 수 있게 하는 것
- 제공 코드는 다시 구현하지 않는다. 호출 위치만 설명한다
- 테스트는 현재 Day 것부터: `pytest tests/<파일> -v -k Forward|Backward`, `python tools/selfcheck.py --day N`
- 세션 끝에 REPORT.md 6절(질문, 먼저 시도한 것, 직접 검증한 방법) 재료를 3줄로 요약한다. AI가 작성한 함수 목록을 포함한다
- data/, token, 개인 환경 파일은 commit하지 않는다

## 세션 시작
- `docs/explain-log.md`의 대기 수를 한 줄로 알린다. 0건이면 생략
- 대기가 한도(기본 1건)를 넘었으면 새 구현 전에 그 건부터 예측 질문으로 낸다
- 커밋 훅: 이 저장소 `.git/hooks/`에 `env/ai-collab-rules/hooks/pre-commit`, `quality_check.py`를 설치한다 (`env/ai-collab-rules/README.md` 4절 5번). 없으면 한 줄로 알린다

## 설계
- 순서 · 결정 등급 · 결정 카드: `ai-collab-design-briefing.md`
- 개발 범위를 시작할 때 흐름 지도부터 낸다
- 사람이 읽는 문서: 흐름 지도 `docs/flow-map.md`, 질문 지도 `docs/question-maps/QN-범위.md`
- 기록용: 설계 메모 `docs/design-memos/DN-제목.md`, 결정 기록 `docs/adr/`
- 학습 가이드는 만들지 않는다

## 문서
- README · 발표 · 회고는 쓰기 전에 독자 · 한 줄 결론 · 순서를 닫는다 (`ai-collab-design-briefing.md` "문서를 쓸 때")
