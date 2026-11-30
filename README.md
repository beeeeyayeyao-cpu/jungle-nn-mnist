# MNIST 2층 신경망 해부도

> **한 줄 결론** 학습 한 걸음은 **점수 만들기 → 책임 나누기 → 제자리에서 고치기** 세 동작이고, 그중 한 줄만 틀려도 에러 없이 학습이 조용히 멈춘다.

NumPy만으로 `784 → Affine(128) → ReLU → Affine(10) → SoftmaxWithLoss`를 구현했습니다. baseline 설정은 batch 128, SGD lr 0.1, 10 epoch입니다.
🟣 Forward · 🟤 Backward · 🔵 Update · ┄ params와 같은 배열 공유 · 📌 forward 때 저장해 backward에서 쓰는 캐시

```mermaid
flowchart LR
  X["입력 x<br/>(128, 784)"]
  A1["Affine 1<br/>(128, 128)<br/>📌 self.x"]
  R["ReLU<br/>(128, 128)<br/>📌 mask"]
  A2["Affine 2<br/>(128, 10)<br/>📌 self.x"]
  SM["Softmax + CE<br/>p (128, 10)<br/>📌 y_prob, y_true"]
  L(("loss L<br/>scalar"))
  P1[("W1 · b1<br/>784×128 + 128")]
  P2[("W2 · b2<br/>128×10 + 10")]
  OPT["🔵 SGD.update<br/>params −= lr × grads"]

  X --> A1 --> R --> A2 --> SM --> L
  L -.->|시작| SM
  SM -.->|dlogits| A2
  A2 -.->|da| R
  R -.->|dh| A1
  A1 -.->|"dx (안 씀)"| X
  P1 -.- A1
  P2 -.- A2
  OPT ==> P1
  OPT ==> P2

  linkStyle 0,1,2,3,4 stroke:#d6127e,stroke-width:3px
  linkStyle 5,6,7,8,9 stroke:#a8551b,stroke-width:2.5px
  linkStyle 10,11 stroke:#13242e,stroke-width:1.5px,stroke-dasharray:4 3
  linkStyle 12,13 stroke:#1f7aa0,stroke-width:3px
  classDef lay fill:#ffffff,stroke:#13242e,stroke-width:1.5px,color:#13242e
  classDef param fill:#fbfbf2,stroke:#13242e,stroke-dasharray:4 3,color:#13242e
  classDef upd fill:#ffffff,stroke:#1f7aa0,stroke-width:2.5px,color:#13242e
  class X,A1,R,A2,SM,L lay
  class P1,P2 param
  class OPT upd
```

## 1. 한 걸음 = 세 동작

| 동작 | 핵심 식 | 무엇을 하나 | 캐시 |
| --- | --- | --- | --- |
| 🟣 **점수 만들기** | `h = x@W1+b1` → `a = ReLU(h)` → `z = a@W2+b2` → `L = CE(softmax(z), y)` | 그림 128장 (128, 784)을 숫자 10개의 점수 (128, 10)로 바꾸고, 벌점 하나로 줄인다 | `self.x`, `mask`, `y_prob` |
| 🟤 **책임 나누기** | `dz = (p − onehot) / B` → `dW = xᵀ@dout`, `dx = dout@Wᵀ`, `dh[mask] = 0` | 정답 칸은 올리고 오답 칸은 내리라는 신호를 거꾸로 내려보내, 가중치마다 같은 shape의 gradient를 만든다 | 위 캐시를 읽음 |
| 🔵 **제자리에서 고치기** | `params[k] -= lr * grads[k]` | 레이어와 공유하는 배열 **내용**을 바꾼다 | — |

**손 계산으로 확인** 그림 2장, 픽셀 4개짜리 예시에서 backward 값과 수치 미분 값이 소수 여섯째 자리까지 같았고(`W2[0,0]`: −0.207565), 한 걸음 만에 loss가 **0.8465 → 0.8054**로 내려갔습니다.

## 2. 한 줄을 틀리면: 고장 실험실

같은 구조를 나선형 점 300개에 학습시키며 한 줄씩 일부러 틀렸습니다(은닉 32, B 32, lr 0.5, 150 epoch).

![고장별 loss 곡선과 결정 경계](docs/failure-lab.png)

| 고장 | 결과 | 이유 |
| --- | --- | --- |
| 정상 | loss 0.07, 정확도 **98%** | 기준선 |
| `/B` 누락 | loss 2.5~6 사이에서 튐, 33% | gradient가 B배 → 실효 lr 0.5가 16 |
| 새 배열 대입 (`=`) | loss 1.17에서 평평, 29% | dict만 새 배열을 가리키고 레이어는 옛 W를 씀 |
| ReLU 제거 | loss 0.77에서 멈춤, 53% | 두 층이 한 층 선형으로 접혀 직선 경계뿐 |
| W를 0으로 초기화 | ln 3 = 1.099에 고정, 33% | ReLU가 전부 꺼져 gradient가 흐르지 않음 |
| lr 0.02 | 아직 내려가는 중, 78% | 고장이 아니라 느림 |

**어느 경우에도 에러 메시지는 없습니다.** 그래서 단위 테스트와 gradient check가 필요합니다.

## 3. 숫자 두 개

| **32.9%** | **약 6.8만 배** |
| :-: | :-: |
| 한 걸음 행렬곱 중 첫 층 `dx`(픽셀 gradient) 몫.<br/>계산되지만 아무도 안 씀. PyTorch는 건너뜀 | 수치 미분으로 gradient 101,770개를 다 구할 때의 비용(역전파 대비).<br/>그래서 gradient check는 파라미터마다 8곳만 검사 |

## 4. 다음 주 mini GPT로

네 단계(Forward → Loss → Backward → Update)와 `SoftmaxWithLoss`는 그대로입니다. 출력이 10개에서 vocab 크기로, 행이 B에서 B×T로 바뀌고, backward는 autograd가 대신합니다. 이번 주에 손으로 한 "캐시를 꺼내 chain rule로 같은 shape의 gradient를 만든다"가 그 안에서 그대로 일어납니다.

## 더 보기

- [상세판](docs/deep-dive.md): 10걸음별 식·손 계산 값, 연산량 막대, 부품별 "왜/깨지는 지점", PyTorch 비교, 팀 토론 질문 8개
- [발표 대본](docs/presentation-script.md): 4분 발표 대사와 화면 순서
- 고장 실험실 재현: `python docs/failure_lab.py docs/failure-lab.png`

## 실행 방법

```bash
conda create -n mnist-nn python=3.12 -y && conda activate mnist-nn
pip install -r requirements.txt
python download_mnist.py
pytest tests/ -v
python tools/selfcheck.py --day 1      # 완료 확인: --all
```

모든 명령은 프로젝트 루트에서 실행합니다. Windows는 Anaconda Prompt, Colab은 `mnist_lab.ipynb` 첫 셀을 씁니다. `data/mnist.npz`는 commit하지 않습니다. Day별 구현 범위와 완료 기준은 `신경망 과제 원문.md`를 따릅니다.
