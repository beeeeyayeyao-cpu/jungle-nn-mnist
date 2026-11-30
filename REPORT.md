# REPORT - NumPy 신경망으로 손글씨 숫자 인식

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성하세요.

<!-- [초안 상태] 2026-11-30 기준. 구현·테스트·MNIST baseline 1회 실행 완료. 남은 [TODO]: 0절 팀 정보, 6절 AI 사용 기록 일부, 7절 회고 -->

> **한 줄 요약** 학습 한 걸음은 **점수 만들기(Forward + Loss) → 책임 나누기(Backward) → 제자리에서 고치기(Update)** 세 동작이고, 그중 한 줄만 틀려도 에러 없이 학습이 조용히 멈춘다. 그래서 각 단계를 shape, 작은 배열의 실제 값, 일부러 망가뜨린 실험으로 확인했다.

## 0. 팀 정보

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
| --- | --- | --- | --- |
| [TODO] | [TODO] | [TODO] | 핵심 함수는 각자 구현 → 코어타임 리뷰 → 테스트 통과분만 main 병합 |

| 이 보고서를 읽는 순서 | 내용 |
| --- | --- |
| 1절 | 미니배치 하나가 지나가는 길: 지도, 세 동작, shape, 손 계산 |
| 2절 | 부품별로 왜 이 식인지, 어디서 깨지는지, 일부러 망가뜨린 결과 |
| 3~4절 | 테스트·gradient check·Smoke, MNIST baseline 실제 결과 |

## 1. 전체 학습 흐름

MNIST baseline 실행 기준 (B = 128, H = 128, SGD lr 0.1, 10 epoch). 60,000장을 128장씩 자르므로 epoch마다 469번 반복하고, 마지막 batch만 96장이다.

🟣 Forward · 🟤 Backward · 🔵 Update · ┄ params dict와 같은 배열 공유 · 📌 forward 때 저장해 backward에서 쓰는 값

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

### 1.1 한 걸음 = 세 동작

| 동작 | 핵심 식 | 무엇을 하나 | 저장·사용하는 값 |
| --- | --- | --- | --- |
| 🟣 **점수 만들기**<br/>Forward + Loss | `h = x@W1 + b1` → `a = ReLU(h)` → `z = a@W2 + b2` → `L = CE(softmax(z), y)` | 그림 128장 (128, 784)을 숫자 10개의 점수 (128, 10)로 바꾸고, 벌점 하나(scalar)로 줄인다 | Affine `self.x`, ReLU `mask`, Softmax `y_prob`·`y_true`를 **저장** |
| 🟤 **책임 나누기**<br/>Backward | `dz = (p − onehot) / B` → `dW = xᵀ@dout`, `dx = dout@Wᵀ`, `dh[mask] = 0` | 정답 칸은 올리고 오답 칸은 내리라는 신호를 거꾸로 내려보내, 가중치마다 같은 shape의 gradient를 만든다 | 위에서 저장한 값을 **읽음** |
| 🔵 **제자리에서 고치기**<br/>Update | `params[k] -= lr * grads[k]` | 레이어와 공유하는 배열의 **내용**을 바꾼다 | 없음. 다음 batch forward가 저장값을 덮어씀 |

### 1.2 shape 흐름

```text
x_batch                       (128, 784)
-> Affine 1                   (128, 128)
-> ReLU                       (128, 128)
-> Affine 2 / logits          (128, 10)
-> SoftmaxWithLoss            scalar

loss
-> dlogits                    (128, 10)
-> Affine 2 backward          dW2 (128, 10) / db2 (10,) / dx (128, 128)
-> ReLU backward              (128, 128)
-> Affine 1 backward          dW1 (784, 128) / db1 (128,) / dx (128, 784)
-> optimizer update           W1, b1, W2, b2 (파라미터 101,770개)
```

모든 gradient는 자기 파라미터와 shape이 같다(`dW1.shape == W1.shape`). shape이 다르면 그 자리에서 식이 틀린 것이다.

### 1.3 순서가 이래야 하는 이유

- **Forward → Loss:** loss는 logits가 있어야 계산할 수 있다.
- **Loss → Backward:** backward의 출발점인 `dlogits = (p − onehot) / B`는 loss를 계산할 때 저장한 확률 p와 정답이 있어야 만들 수 있다.
- **Backward는 Forward 직후:** 각 층은 forward 때 저장한 값(Affine의 x, ReLU의 mask)으로 gradient를 계산한다. 사이에 다른 batch로 forward를 하면 저장값이 덮어써져서 엉뚱한 gradient가 나온다.
- **Update는 Backward 다음:** gradient가 다 채워진 뒤에 W와 b를 바꾼다. backward 중간에 W를 바꾸면, 아래층으로 보내는 `dx = dout @ W.T`가 forward 때와 다른 W로 계산된다. Backward와 Update 순서를 통째로 바꾸면 에러 없이 "직전 batch의 gradient로 갱신하는" 한 걸음 늦은 SGD가 되어, loss가 대체로 내려가서 버그가 숨는다.
- **Affine 1의 dx:** (128, 784)로 계산은 되지만 입력 픽셀은 학습 대상이 아니라서 쓰이지 않는다.

### 1.4 손 계산으로 한 걸음 따라가기

그림 2장, 픽셀 4개, 은닉 3개, 클래스 3개짜리 축소판으로 한 걸음을 직접 계산했다(정답은 0번, 1번 클래스, lr 0.1). 값은 NumPy로 다시 계산해 맞췄다.

```text
x  = [[0.9 0.0 0.6 0.2]        h = x@W1+b1 = [[ 0.77 -0.52  0.12]     mask = [[F T F]
      [0.1 0.8 0.0 0.7]]                      [-0.16  0.55 -0.80]]            [T F T]]

p  = softmax(z) = [[0.461 0.228 0.311]       L = 0.8465   (모든 점수가 같으면 ln 3 = 1.0986)
                   [0.243 0.399 0.358]]

dz = (p − onehot)/2 = [[-0.270  0.114  0.156]     각 행의 합 = 0
                       [ 0.122 -0.300  0.179]]

dh = da, mask 칸은 0 = [[-0.165  0.000 -0.120]    꺼진 칸으로는 책임이 내려가지 않음
                        [ 0.000 -0.145  0.000]]
```

| 확인 | 결과 |
| --- | --- |
| `dW2[0,0]` backward vs 수치 미분 | −0.207565 vs −0.207565 |
| `dW1[0,0]` backward vs 수치 미분 | −0.148280 vs −0.148280 |
| 같은 batch로 update 후 다시 forward | L 0.8465 → **0.8054** |

### 1.5 숫자로 본 한 걸음

| 항목 | 값 | 의미 |
| --- | --- | --- |
| 파라미터 | 101,770개 | W1이 98.6%(100,352개). 픽셀 784개 × 은닉 128개 |
| 한 걸음 행렬곱 | 약 39.0M MAC | forward 13.0M + backward 26.0M |
| 그중 Affine 1 `dx` | **32.9%** | 계산되지만 아무도 안 씀. 레이어가 자기가 첫 층인지 모르는 설계의 비용 (PyTorch는 입력이 `requires_grad=False`면 건너뜀) |
| 수치 미분으로 gradient 전체 계산 | 역전파의 **약 6.8만 배** | 파라미터마다 forward 2번. 그래서 gradient check는 파라미터마다 몇 곳만 뽑아 검사 |

MAC(곱셈-덧셈) 수만 셌고 ReLU·softmax 같은 원소별 연산은 뺐다. 실제 시간 비율은 BLAS와 메모리 상황에 따라 다르다.

## 2. 핵심 구현

각 부품마다 식, 왜 그 식인지, 어디서 깨지는지를 적었다. "깨지는 지점"의 결과는 2.5절 고장 실험실에서 실제로 망가뜨려 확인한 것이다.

### 2.1 Affine (`src/layers.py`)

```text
forward:   self.x = x;  out = x @ W + b
backward:  dW = x.T @ dout    db = dout.sum(axis=0)    dx = dout @ W.T
```

- **`x @ W + b`의 shape:** x (B, in) @ W (in, out) = (B, out). 여기에 b (out,)가 broadcasting으로 B개 행에 똑같이 더해진다. W의 열 하나가 뉴런 하나의 가중치다.
- **`dW = x.T @ dout`이 되는 이유:**
  - 가중치 `W[i, j]`를 조금 바꾸면 출력은 그 가중치에 곱해졌던 입력 `x[n, i]`배만큼 변한다. 그래서 가중치 하나의 gradient는 `dout[n, j] × x[n, i]`다.
  - 같은 W를 batch의 모든 그림이 공유하므로, 그림 n 전체에 대해 합산한다.
  - 행렬곱은 가운데 축을 합산하므로, x를 전치해 그림 축(B)을 가운데에 두면 `(in, B) @ (B, out)`이 이 합산을 한 번에 한다.
  - 한 규칙으로 정리하면 "forward에서 무엇에 곱해졌나"다. W는 x에 곱해졌으니 dW에 x가, x는 W에 곱해졌으니 dx에 W가 들어간다. 전치는 shape을 맞추면 따라온다.
- **`db`를 batch 방향으로 합산하는 이유:** forward에서 b가 모든 그림에 똑같이 더해졌다(복사). 따라서 b를 바꾸면 모든 그림의 출력이 같이 변하고, loss 변화는 그림별 변화의 합이다. 그래서 `dout.sum(axis=0)`이다.
- **forward 입력을 저장해야 하는 이유:** backward는 dout만 인자로 받는다. 그런데 dW를 계산하려면 forward 때의 입력 x가 필요하다. 함수가 끝나면 지역변수는 사라지므로 `self.x`에 저장해 둔다. Affine 1은 픽셀을, Affine 2는 ReLU 출력을 각자 저장한다.
- **깨지는 지점:** baseline은 B와 은닉이 둘 다 128이라, 축을 바꿔 쓴 실수(예: `sum(axis=1)`)가 shape 검사를 통과할 수 있다. 단위 테스트가 B, 입력, 은닉, 출력을 모두 다른 숫자로 잡는 이유다. 실제로 겪은 `self.w`/`self.dw` 오타는 5절에 적었다.

### 2.2 ReLU (`src/activations.py`)

```text
forward:   self.mask = (x <= 0);  out = x.copy();  out[mask] = 0
backward:  dx = dout.copy();  dx[mask] = 0
```

- **forward에서 저장한 mask:** `x <= 0`인 칸이 True인 bool 배열이다. x와 shape가 같다. "forward에서 0으로 지운 칸"의 기록이다.
- **backward에서 gradient가 0이 되는 위치와 이유:**
  - mask가 True인 칸, 즉 forward 때 입력이 0 이하였던 칸이다.
  - 그 칸은 입력을 조금 바꿔도 출력이 0으로 고정돼 loss가 변하지 않으므로 gradient가 0이다.
  - 켜졌던 칸은 출력 = 입력이라 기울기가 1이고, dout이 그대로 통과한다.
  - 같은 입력에서 계속 꺼진 뉴런은 gradient가 계속 0이라 가중치가 고쳐지지 않는다. 이것이 죽은 ReLU다.
- **copy하는 이유:** 입력 배열을 제자리에서 고치면, 같은 배열을 저장해 둔 다른 층(Affine의 `self.x`)의 값까지 바뀐다.
- **ReLU가 필요한 이유:** 층 사이에 휘는 함수가 없으면 `x@W1@W2 = x@(W1W2)`라 두 층이 한 층으로 접힌다. 784 → 128 → 10 모델(101,770개)이 784×10 + 10 = 7,850개짜리 한 층과 표현력이 같아진다.
- **깨지는 지점:** ReLU를 빼면 에러 없이 학습은 되지만 직선 경계밖에 못 그린다(2.5절, 정확도 53%).

### 2.3 SoftmaxWithLoss (`src/losses.py`)

```text
forward:   z = logits − max(행)    p = exp(z) / Σexp(z)    L = −mean(log(clip(p[정답], 1e-7, 1)))
backward:  dx = (p − onehot) / batch_size
```

- **logits와 확률의 차이:** logits는 마지막 Affine이 낸 점수로, 범위 제한이 없다. 확률은 Softmax를 거친 값으로, 0~1이고 행 합이 1이다. Softmax는 순서를 바꾸지 않으므로 예측(argmax)은 logits만으로 할 수 있다.
- **max-shift를 적용한 이유:** float64에서 exp(710) 근처부터 inf가 되어 inf/inf = nan이 나온다. `exp(z − c) = exp(z) / exp(c)`라 분자와 분모의 exp(c)가 약분되므로, 행 최댓값을 빼도 확률은 같고 overflow만 막는다.
- **`clip`을 쓴 이유:** `log(p + 1e-7)`처럼 더하면 forward 값이 backward 식과 미세하게 어긋나 gradient check(허용 1e-6)가 1e-5 수준으로 실패할 수 있다.
- **모든 logits가 같을 때 loss가 `ln(10)`인 이유:** 확률이 전부 1/10이 되어 −ln(1/10) = ln 10 ≈ 2.3026이다. 학습 전 모델의 기준점으로 쓴다.
- **gradient가 `(확률 − 정답 one-hot) / batch_size`가 되는 의미:**
  - `L = −z_정답 + log Σ exp(z_j)`를 `z_k`로 미분하면 `p_k − [k = 정답]`. 둘을 묶으면 샘플마다 10×10 Jacobian을 곱하는 대신 이 한 줄이 된다.
  - 정답 칸은 p − 1 < 0이고, update에서 부호가 뒤집히므로 그 점수를 올린다.
  - 오답 칸은 +p이므로 내린다. 가장 헷갈리게 한 오답(p가 큰 칸)일수록 더 세게 내린다.
  - `/ batch_size`는 loss를 batch 평균으로 정의했기 때문이다.
  - 확신하고 틀려도(p_정답 → 0) 정답 칸 gradient는 −1/B를 넘지 않는다. loss는 커져도 미는 힘은 유계라 학습이 안정적이다.
  - 구현 후 확인: MNIST 128장에서 dlogits (128, 10)의 행 합 절댓값이 최대 2.6e-18로 사실상 0이다. 한 행에서 확률 합도 1이고 one-hot 합도 1이라서 빼면 0이 된다. 즉 정답 점수를 올리는 양과 오답 점수들을 내리는 양이 항상 같다.
- **깨지는 지점:** `/ batch_size`를 빠뜨리면 gradient가 B배가 되어 lr 0.1이 실제로는 12.8처럼 작동한다. 2.5절에서는 loss가 2.5~6 사이를 튀며 내려오지 못했다.

### 2.4 SGD와 학습 루프 (`src/optimizers.py`, `src/training.py`)

```text
SGD.update:   for key in params:  params[key] -= lr * grads[key]
train():      logits = model.forward(x_batch, train=True)
              loss   = criterion.forward(logits, y_batch)
              model.backward(criterion.backward())
              optimizer.update(model.params, model.grads)
```

- **gradient 반대 방향으로 이동하는 이유:** gradient는 loss가 커지는 방향이다. `W ← W − lr × dW`로 반대 방향으로 한 걸음 가면 loss가 줄어든다. 실제 보폭은 `lr × (1/B) × 샘플별 gradient의 합`이라, lr과 `/B`는 곱해져서 한 보폭이 된다.
- **파라미터를 제자리에서 갱신해야 하는 이유:**
  - Affine 레이어의 `self.W`와 `model.params["W1"]`은 같은 배열 객체를 가리키는 두 참조다.
  - `params[key] = params[key] − lr × grad`처럼 쓰면 새 배열이 만들어지고, dict만 새 배열을 가리킨다. 레이어는 옛 배열을 계속 쓰므로 학습이 되지 않는다.
  - `-=`는 같은 배열의 내용을 바꾸므로 양쪽 모두에 반영된다.
  - 2.5절에서 일부러 `=`로 바꿔 보니 에러 없이 loss가 처음 값(1.17) 근처에서 평평했다.
- **한 미니배치에서 실행한 네 단계:**
  1. Forward: `model.forward(x_batch, train=True)`. (B, 784) 그림이 logits (B, 10)이 된다. 이때 각 층이 x와 mask를 저장한다.
  2. Loss: `criterion.forward(logits, y_batch)`. scalar loss를 계산하고, backward에 쓸 확률 p를 저장한다.
  3. Backward: `criterion.backward()`로 dlogits (B, 10)를 만들어 `model.backward()`에 넘긴다. 층을 역순으로 지나며 `model.grads`에 W1·b1·W2·b2의 gradient가 채워진다.
  4. Update: `optimizer.update(model.params, model.grads)`. `params[key] -= lr * grads[key]`로 제자리에서 갱신하므로 레이어가 쓰는 W도 같이 바뀐다.
- **zero_grad가 없는 이유:** `Affine.backward`가 `self.dW`를 `+=`가 아니라 `=`로 덮어쓰므로 매 걸음 새 gradient가 된다. PyTorch는 gradient를 누적하므로 매 걸음 `optimizer.zero_grad()`가 필요하다.

### 2.5 고장 실험실: 한 줄을 틀리면

같은 2층 구조를 나선형 점 3종류(300개)에 학습시키며, 2.1~2.4의 코드를 한 줄씩 일부러 틀렸다. 설정은 개념 확인용(은닉 32, B 32, lr 0.5, 150 epoch)이라 MNIST baseline과 다르다. 재현: `python docs/failure_lab.py docs/failure-lab.png`

![고장별 loss 곡선과 결정 경계](docs/failure-lab.png)

| 고장 | 바꾼 코드 | epoch 1 → 150 loss | 정확도 | 이유 | 관련 절 |
| --- | --- | --- | :-: | --- | :-: |
| 정상 | 구현 그대로 | 0.913 → **0.069** | **98%** | 기준선 | — |
| `/B` 누락 | `losses.py` backward의 `/ batch_size` 삭제 | 6.10 → 5.09 (2.5~6 사이에서 튐) | 33% | gradient가 32배 → 실효 lr 0.5가 16 | 2.3 |
| 새 배열 대입 | `params[key] = params[key] − lr*grad` | 1.18 → 1.17 (평평) | 29% | dict만 새 배열을 가리키고 레이어는 옛 W를 씀 | 2.4 |
| ReLU 제거 | `network.py` layers에서 `ReLU()` 삭제 | 0.897 → 0.774 (일찍 멈춤) | 53% | 두 층이 한 층 선형으로 접혀 직선 경계뿐 | 2.2 |
| W를 0으로 초기화 | `W1`, `W2`를 `np.zeros`로 | 1.102 → 1.102 (ln 3에 고정) | 33% | h가 전부 0이라 ReLU가 다 꺼져 W1로 gradient가 안 가고, a도 0이라 dW2도 0 | 2.2 |
| lr 0.02 | `SGD(lr=0.02)` | 1.155 → 0.535 (아직 내려가는 중) | 78% | 고장이 아니라 느림. 보폭이 25분의 1 | 2.4 |

**어느 경우에도 에러 메시지는 없었다.** 그래서 3절의 단위 테스트와 gradient check로 한 줄씩 확인했다.

## 3. 검증 결과

| 검증 | 실행 조건 | 결과 | 무엇을 확인했는가 |
| --- | --- | --- | --- |
| 작은 배열 단위 테스트 | 각 함수 | Affine 8/8, ReLU 5/5, SoftmaxWithLoss 11/11, SGD 4/4 통과 | 값과 shape |
| 초기 loss | 학습 전 모델, MNIST 128장 | 2.4359 (`ln(10)` = 2.3026, 정상 범위 2.0~2.8 안) | 출력층 forward |
| gradient check | hidden 16, 8장, 파라미터별 6곳, 허용 1e-6 | 통과. 최대 상대 오차 0.00e+00 | backward 수학적 일치 |
| 학습 Smoke | 인공 데이터 1,000장, Adam lr 0.001, 5 epoch | loss 1.650 -> 0.007, 파라미터 4개 모두 변함 | 네 단계 연결과 parameter 변화 |
| 전체 테스트 | `pytest tests/ -v` | 36/36 통과 (gradient check 2, Smoke 6 포함) | 전체 불변조건 |

gradient check 오차 0.00e+00은 차이가 정확히 0이라는 뜻이 아니다. 두 gradient 차이가 `atol` 1e-8 이하면 상대 오차를 0으로 기록하는 제공 코드 규칙 때문에, 검사한 모든 위치의 차이가 1e-8 이하였다는 의미다.

인공 데이터 정확도 검사는 학습 연결을 확인하는 테스트일 뿐 MNIST 성능 목표가 아닙니다.

## 4. MNIST 실행 관찰

| 항목 | 값 |
| --- | --- |
| hidden size | 128 |
| optimizer / learning rate | SGD / 0.1 |
| epochs / batch size | 10 / 128 |
| 파라미터 수 | 101,770 (W1 100,352 + b1 128 + W2 1,280 + b2 10) |
| 첫 epoch loss | 0.4561 |
| 마지막 epoch loss | 0.0903 (10 epoch 동안 매번 감소) |
| 관찰한 정확도 | 테스트 97.05% (학습 전 9.87%), 학습 데이터 97.72% |
| 실행 시간 | 211.2초, epoch당 약 21초 (로컬 CPU) |

정확도는 실행 상태를 관찰하기 위한 값이며 제출 통과 기준이 아닙니다. 학습 전후 예측이 어떻게 달라졌는지 한두 문장으로 적으세요.

```text
정답    : 7 2 1 0 4 1 4 9 5 9
학습 전 : 3 2 2 3 2 2 2 2 1 0
학습 후 : 7 2 1 0 4 1 4 9 6 9
```

학습 전에는 무작위 초기 가중치 때문에 대부분 2로 예측했고, 정확도 9.87%는 10개 중 하나를 찍는 수준이다. 학습 후에는 테스트 앞 10장 중 9장을 맞혔고, 5를 6으로 틀렸다. loss는 1→2 epoch에서 가장 크게 줄고 뒤로 갈수록 덜 준다. 맞히는 그림이 늘수록 `p − onehot`이 작아져 gradient도 작아지기 때문이다. 학습 데이터와 테스트 정확도 차이가 0.7%p라 과적합은 거의 없다.

## 5. 오류와 해결 과정

| 증상 | 처음 세운 가설 | 확인한 최소 입력 | 실제 원인 | 수정 후 검증 |
| --- | --- | --- | --- | --- |
| Affine forward 테스트 4개 실패, `AttributeError: 'Affine' object has no attribute 'w'` | 식이 틀림 | `test_affine.py -k Forward` | `self.W`를 `self.w`로 씀. Python은 대소문자를 구분한다 | 4/4 통과 |
| Affine backward의 dW 검사 실패. 에러 없이 dW가 전부 0 | dW 식이 틀림 | `test_affine.py -k Backward`, `[0,0]: 0.0 (ACTUAL), 7.0 (DESIRED)` | `self.dw`(소문자)에 대입함. Python은 새 필드를 조용히 만들고, 진짜 `self.dW`는 초기값 0으로 남음 | 8/8 통과 |
| ReLU backward `TypeError: 'builtin_function_or_method' object does not support item assignment` | mask 인덱싱 문제 | `test_relu.py` | `dout.copy`에 괄호가 빠져 복사본이 아니라 copy 함수 자체가 대입됨 | 5/5 통과 |

## 6. 참고와 AI 사용 기록

| 출처 | 질문·참고 내용 | 내가 먼저 시도한 것 | 직접 검증한 방법 |
| --- | --- | --- | --- |
| AI (Claude) | 신경망 전체 구조, forward·backward 개념, Affine backward 식의 유도(숫자 예시, for문과 행렬곱 비교) | Affine forward·backward는 설명을 듣고 직접 작성 | 단위 테스트, for문 버전과 `x.T @ dout` 결과 비교 |
| AI (Claude) | ReLU forward·backward 코드를 AI가 제시 | mask 개념을 먼저 학습한 뒤 코드를 받아 입력 | `test_relu.py` 5/5, 2×2 배열로 mask 동작 확인 |
| [TODO] | | | |

## 7. 회고

- 이제 코드와 shape으로 설명할 수 있는 개념: [TODO]
- 아직 설명하기 어려운 개념: [TODO]
- 다시 구현한다면 먼저 확인할 것: [TODO]
