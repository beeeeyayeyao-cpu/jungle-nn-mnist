# MNIST 2층 신경망 해부도 · 상세판

> 발표용 요약은 [README](../README.md), 발표 대본은 [presentation-script.md](presentation-script.md)에 있습니다.

딥러닝 프레임워크 없이 NumPy로 만든 `784 → Affine(128) → ReLU → Affine(10) → SoftmaxWithLoss` 신경망을, 미니배치 하나가 지나가는 **10걸음**으로 쪼개 읽는 문서입니다. 분홍 길로 내려가며 점수를 만들고, 갈색 길로 거슬러 오르며 책임(gradient)을 나눈 뒤, 파랑 화살표로 가중치를 고칩니다.

| 표시 | 뜻 |
| --- | --- |
| 🟣 **Forward** | 입력 → logits → loss |
| 🟤 **Backward** | loss → 각 파라미터의 gradient |
| 🔵 **Update** | `params -= lr * grads` |
| ┄ 점선 | `params` dict와 레이어가 **같은 배열**을 공유 |
| 📌 캐시 | forward 때 저장해 backward에서 다시 쓰는 값 |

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

**목차** · [학습 한 걸음](#학습-한-걸음-미니배치-하나가-지나가는-10걸음) · [숫자판](#숫자판-매-걸음-행렬곱의-3분의-1은-아무도-쓰지-않는-dx를-만든다) · [고장 실험실](#고장-실험실-한-줄을-틀리면-loss-곡선이-이렇게-갈린다) · [부품별 깊게 파기](#부품별로-깊게-왜-이-식인가-어디서-깨지나) · [바깥 지도](#바깥-지도-같은-일을-다르게-하면-한-곳을-바꾸면) · [팀 토론 질문](#팀-토론-질문-먼저-각자-답하고-펼쳐-보기)

---

## 학습 한 걸음: 미니배치 하나가 지나가는 10걸음

baseline 설정은 batch 128, 은닉 128, SGD lr 0.1, 10 epoch입니다. 아래 표는 MNIST 크기 shape, 각 걸음을 펼치면 **손 계산 크기**(그림 2장, 픽셀 4개, 은닉 3개, 클래스 3개)의 실제 숫자가 나옵니다. 손 계산 값은 모두 NumPy로 다시 계산해 확인했습니다.

| # | 단계 | 식 | MNIST shape | 캐시 | 코드 |
| :-: | --- | --- | --- | --- | --- |
| 0 | 🟣 입력 | `x = img.reshape(-1, 784) / 255` | x (128, 784), y (128,) | — | `data.py`, `training.py` |
| 1 | 🟣 Affine 1 | `h = x @ W1 + b1` | W1 (784, 128) → h (128, 128) | `self.x = x` | `layers.py` |
| 2 | 🟣 ReLU | `mask = h <= 0; a[mask] = 0` | a (128, 128) | `self.mask` | `activations.py` |
| 3 | 🟣 Affine 2 | `z = a @ W2 + b2` | W2 (128, 10) → z (128, 10) | `self.x = a` | `layers.py` |
| 4 | 🟣 Softmax + CE | `L = −mean(log p[정답])` | p (128, 10), L scalar | `y_prob`, `y_true` | `losses.py` |
| 5 | 🟤 출력층 backward | `dz = (p − onehot) / B` | dz (128, 10) | 읽음 | `losses.py` |
| 6 | 🟤 Affine 2 backward | `dW2 = aᵀ@dz`, `da = dz@W2ᵀ` | dW2 (128, 10), da (128, 128) | 읽음 | `layers.py` |
| 7 | 🟤 ReLU backward | `dh = da; dh[mask] = 0` | dh (128, 128) | 읽음 | `activations.py` |
| 8 | 🟤 Affine 1 backward | `dW1 = xᵀ@dh`, `dx = dh@W1ᵀ` | dW1 (784, 128), dx (128, 784) | 읽음 | `layers.py` |
| 9 | 🔵 SGD update | `params[k] -= lr * grads[k]` | 101,770개 갱신 | — | `optimizers.py` |

<details>
<summary><b>0 · 🟣 입력 x: 그림 B장을 한 행씩</b></summary>

```text
x = 이미지.reshape(-1, 784) / 255        x (128, 784)  0~1 실수,  y (128,)  정답 0~9
```

**왜** 28×28 그림 한 장이 784개 숫자 한 줄로 펴집니다. 행은 그림, 열은 픽셀. 이 "한 행 = 한 샘플" 약속이 끝까지 유지되므로 배치 축은 언제나 `axis=0`입니다.

**깨지는 지점** `/255`를 빼면 입력이 255배가 되고 `dW1 = xᵀ @ dh`도 255배가 됩니다. lr은 0.1 그대로인데 실제 보폭은 훨씬 커집니다.

**손 계산 값** (그림 2장, 픽셀 4개, 정답은 0번·1번 클래스)

```text
x = [[0.9  0.0  0.6  0.2]      y = [0, 1]
     [0.1  0.8  0.0  0.7]]
```
</details>

<details>
<summary><b>1 · 🟣 Affine 1: 픽셀 784개 → 은닉 점수 128개</b></summary>

```text
h = x @ W1 + b1          (128,784) @ (784,128) + (128,) → (128,128)
```

**왜** W1의 열 하나가 뉴런 하나입니다. 그 열은 "픽셀마다 얼마의 무게를 줄까"를 담고 있고, x의 한 행과 내적하면 그 그림에 대한 뉴런의 반응이 나옵니다. `b1 (128,)`은 broadcasting으로 모든 행에 같은 값이 더해집니다.

**캐시** `self.x = x` (나중에 dW1 계산에 필요) · **코드** `src/layers.py Affine.forward`

**깨지는 지점** baseline은 B와 은닉이 둘 다 128이라, 축을 바꿔 쓴 실수(`x.T`를 써야 할 곳에 `x`)가 shape 검사를 그냥 통과할 수 있습니다. 테스트가 B ≠ 은닉인 작은 배열을 쓰는 이유입니다.

**손 계산 값**

```text
W1 = [[ 0.5 -0.4  0.2]    b1 = [0.1 -0.1  0.0]     h = x@W1+b1 = [[ 0.77 -0.52  0.12]
      [-0.3  0.6 -0.5]                                            [-0.16  0.55 -0.80]]
      [ 0.4 -0.2  0.1]
      [-0.1  0.3 -0.6]]
```
</details>

<details>
<summary><b>2 · 🟣 ReLU: 음수는 끄고, 어디를 껐는지 적어 둔다</b></summary>

```text
mask = (h <= 0)
a = h.copy(); a[mask] = 0
```

**왜** 층 사이에 휘는 함수가 없으면 `x@W1@W2 = x@(W1·W2)`라 두 층이 한 층으로 접힙니다. ReLU는 가장 단순한 휨이고, 양수 쪽 기울기가 1이라 층을 지나도 gradient가 줄지 않습니다.

**캐시** `self.mask` (h와 같은 shape의 bool) · **코드** `src/activations.py ReLU.forward`

**깨지는 지점** `h == 0`인 칸도 꺼진 것으로 봅니다(`<=`). 0에서는 미분이 정의되지 않아 0 쪽을 고른 것입니다. 입력을 제자리에서 고치지 않고 copy하는 이유는, 다른 층이 같은 배열을 캐시로 들고 있으면 그 캐시가 오염되기 때문입니다.

**손 계산 값**

```text
mask = [[F T F]      a = ReLU(h) = [[0.77 0.00 0.12]
        [T F T]]                    [0.00 0.55 0.00]]
```
</details>

<details>
<summary><b>3 · 🟣 Affine 2: 은닉 128개 → 숫자 10개의 점수(logits)</b></summary>

```text
z = a @ W2 + b2          (128,128) @ (128,10) + (10,) → (128,10)
```

**왜** 은닉 뉴런들이 찾은 특징("이 자리에 획이 있다")을 섞어서 숫자별 점수를 냅니다. 이 출력은 확률이 아니라 범위 제한이 없는 점수이고, `TwoLayerNet.forward`의 반환값은 여기까지입니다.

**캐시** `self.x = a` (dW2 계산에 필요) · **코드** `src/layers.py Affine.forward`, `src/network.py forward`

**깨지는 지점** 모델이 여기서 softmax까지 해서 돌려주면 `SoftmaxWithLoss`가 확률에 softmax를 한 번 더 겁니다. 확률이 균등 쪽으로 뭉개지고 gradient 식도 맞지 않습니다.

**손 계산 값**

```text
W2 = [[ 0.6 -0.3  0.2]     z = logits = [[ 0.486 -0.219  0.094]
      [-0.4  0.5  0.3]                   [-0.220  0.275  0.165]]
      [ 0.2  0.1 -0.5]]    (b2 = 0)
```
</details>

<details>
<summary><b>4 · 🟣 Softmax + Cross Entropy: 점수 → 확률 → 벌점 하나</b></summary>

```text
p = exp(z − max) / Σ exp(z − max)
L = −mean( log( clip(p[정답], 1e-7, 1) ) )
```

**왜** 각 행에서 최댓값 c를 빼도 `exp(z−c) = exp(z)/exp(c)`라 분자·분모에서 약분되어 확률은 그대로입니다. overflow만 막아 줍니다. 벌점은 정답 확률의 −log라, 확신하고 틀릴수록 커집니다.

**캐시** `self.y_prob = p`, `self.y_true = y` · **코드** `src/losses.py SoftmaxWithLoss.forward`

**깨지는 지점** max를 빼지 않으면 z가 710을 넘을 때 exp가 `inf`, `inf/inf = nan`이 됩니다. `log(p + 1e-7)`처럼 더하면 forward 값이 backward 식과 미세하게 어긋나 gradient check(허용 1e-6)가 1e-5 수준으로 실패할 수 있습니다.

**손 계산 값**

```text
p = softmax(z) = [[0.461 0.228 0.311]      L = 0.8465
                  [0.243 0.399 0.358]]
```
> 비교 기준: 점수가 모두 같으면 L = ln 3 = 1.0986 (MNIST는 ln 10 = 2.3026). 학습 시작 직후 loss가 이 근처인지 보면 초기화가 정상인지 알 수 있습니다.
</details>

<details>
<summary><b>5 · 🟤 출력층 backward: 책임의 출발점</b></summary>

```text
dz = (p − onehot) / B           (128,10), 각 행의 합 = 0
```

**왜** `L = −z_정답 + log Σ exp(z_j)`를 `z_k`로 미분하면 `p_k − [k = 정답]`. softmax와 CE를 묶으면 복잡한 Jacobian이 이 한 줄로 줄어듭니다. 정답 칸은 음수(점수를 올려라), 오답 칸은 +p(헷갈리게 한 만큼 내려라). B로 나누는 건 L이 배치 평균이었기 때문입니다.

**캐시** forward의 `y_prob`, `y_true`를 읽음 (인자 없음) · **코드** `src/losses.py SoftmaxWithLoss.backward`

**깨지는 지점** `/B`를 빼면 gradient가 B배가 되어, lr 0.1이 실제로는 0.1 × 128 = 12.8처럼 작동합니다. [고장 실험실](#고장-실험실-한-줄을-틀리면-loss-곡선이-이렇게-갈린다)의 "/B 누락" 곡선이 이것입니다.

**손 계산 값**

```text
onehot = [[1 0 0]     dz = (p − onehot)/2 = [[-0.270  0.114  0.156]
          [0 1 0]]                           [ 0.122 -0.300  0.179]]
```
> 각 행의 합은 정확히 0입니다. Σp = 1, Σonehot = 1이기 때문입니다.
</details>

<details>
<summary><b>6 · 🟤 Affine 2 backward: W2의 책임과 아래로 보낼 책임</b></summary>

```text
dW2 = aᵀ @ dz         (128,128)ᵀ @ (128,10) → (128,10)   = W2 shape
db2 = dz.sum(axis=0)                           → (10,)    = b2 shape
da  = dz @ W2ᵀ        (128,10) @ (10,128)    → (128,128) → ReLU로 전달
```

**왜** `W2[i, j]`는 그림 n마다 `a[n, i]`에 곱해졌으므로 기울기는 `Σₙ a[n, i]·dz[n, j]`. 행렬곱이 가운데 축(배치)을 합산하는 성질 그대로입니다. b2는 모든 그림에 똑같이 더해졌으니 배치 방향으로 합칩니다.

**캐시** `self.x (= a)`를 읽음 · **코드** `src/layers.py Affine.backward`

**깨지는 지점** `dout.T @ x`로 쓰면 shape이 (10, 128)로 뒤집혀 바로 드러납니다. 반면 `db2`를 `axis=1`로 합치면 (B,)가 되는데, 우연히 B = 10이면 통과해 버립니다.

**손 계산 값**

```text
dW2 = aᵀ@dz = [[-0.208  0.088  0.120]    db2 = [-0.148 -0.187  0.334]
               [ 0.067 -0.165  0.098]
               [-0.032  0.014  0.019]]   da = dz@W2ᵀ = [[-0.165  0.211 -0.120]
                                                         [ 0.199 -0.145 -0.095]]
```
> 수치 미분 확인 `W2[0,0]`: backward −0.207565, 수치 −0.207565
</details>

<details>
<summary><b>7 · 🟤 ReLU backward: 꺼졌던 칸은 책임도 0</b></summary>

```text
dh = da.copy(); dh[mask] = 0
```

**왜** forward 때 꺼진 칸은 입력을 살짝 바꿔도 출력이 0으로 고정이라 loss가 변하지 않습니다. 켜진 칸은 출력 = 입력이라 기울기 1, 그대로 통과합니다. mask를 새로 계산하지 않고 forward 것을 재사용하는 이유는, 꺼짐 여부가 "그때의 입력"으로 정해지기 때문입니다.

**캐시** `self.mask`를 읽음 · **코드** `src/activations.py ReLU.backward`

**깨지는 지점** 어떤 입력에서도 꺼지는 뉴런은 gradient가 늘 0이라 영영 고쳐지지 않습니다(죽은 ReLU).

**손 계산 값** — 첫 그림의 은닉 1번, 둘째 그림의 0·2번 칸이 꺼져서 그 칸으로는 책임이 내려가지 않습니다.

```text
mask = [[F T F]      dh = [[-0.165  0.000 -0.120]
        [T F T]]           [ 0.000 -0.145  0.000]]
```
</details>

<details>
<summary><b>8 · 🟤 Affine 1 backward: W1의 책임, 그리고 버려지는 dx</b></summary>

```text
dW1 = xᵀ @ dh         (784,128)
db1 = dh.sum(axis=0)  (128,)
dx  = dh @ W1ᵀ        (128,784)   ← 계산되지만 아무도 안 씀
```

**왜** 식은 Affine 2와 같은 함수, 캐시만 다릅니다(이번엔 픽셀 x). 픽셀이 0인 자리는 dW1의 그 행에 기여하지 않습니다. 모든 학습 그림에서 늘 0인 테두리 픽셀이 있다면 그 W1 행은 초기값 그대로 남습니다 (`(x_train.max(axis=0) == 0).sum()`으로 세어 볼 수 있습니다).

**캐시** `self.x (= 픽셀)`을 읽음 · **코드** `src/layers.py Affine.backward`, `src/network.py backward`

**깨지는 지점** gradient check가 W1·b1에서만 실패하면 ReLU backward와 Affine 1을 먼저 봅니다. 코드가 맞아도 h가 0에 아주 가까운 칸은 ±eps가 ReLU 꺾임을 넘어가 수치 미분이 틀릴 수 있습니다.

**손 계산 값**

```text
dW1 = xᵀ@dh = [[-0.148 -0.015 -0.108]    db1 = [-0.165 -0.145 -0.120]
               [ 0.000 -0.116  0.000]
               [-0.099  0.000 -0.072]    dx (안 씀) = [[-0.106  0.110 -0.078  0.089]
               [-0.033 -0.102 -0.024]]                 [ 0.058 -0.087  0.029 -0.044]]
```
> 수치 미분 확인 `W1[0,0]`: backward −0.148280, 수치 −0.148280
</details>

<details>
<summary><b>9 · 🔵 SGD update: 제자리에서 한 걸음</b></summary>

```text
for key in params:
    params[key] -= lr * grads[key]
```

**왜** gradient는 loss가 커지는 방향이라 반대로 lr만큼 이동합니다. `Affine.W`와 `params["W1"]`은 같은 배열을 가리키는 두 이름이라, `-=`로 내용을 바꾸면 레이어도 바뀐 W를 봅니다.

**캐시** 없음. 다음 배치의 forward가 캐시를 덮어씁니다 · **코드** `src/optimizers.py SGD.update`, `src/training.py train`

**깨지는 지점** `params[key] = params[key] − lr*grad`는 새 배열을 만들어 dict만 바꿉니다. 레이어는 옛 W를 계속 써서 loss가 그대로입니다. 고장 실험실의 "새 배열 대입" 곡선이 이것입니다.

**손 계산 값** (lr 0.1)

```text
ΔW2 = −lr·dW2 = [[ 0.021 -0.009 -0.012]     W2 (갱신 후) = [[ 0.621 -0.309  0.188]
                 [-0.007  0.017 -0.010]                     [-0.407  0.517  0.290]
                 [ 0.003 -0.001 -0.002]]                    [ 0.203  0.099 -0.502]]
```
> 같은 배치로 다시 forward하면 L 0.8465 → **0.8054**. 한 걸음 만에 loss가 내려갑니다.
</details>

---

## 숫자판: 매 걸음 행렬곱의 3분의 1은 아무도 쓰지 않는 dx를 만든다

baseline 기준 B 128, 입력 784, 은닉 128, 출력 10. 곱셈-덧셈(MAC) 수만 셌고 ReLU·softmax 같은 원소별 연산은 뺐습니다.

| **101,770** | **469** | **32.9%** | **약 6.8만 배** |
| :-: | :-: | :-: | :-: |
| 학습되는 파라미터 수<br/>(W1이 98.6%) | epoch당 update 횟수<br/>(10 epoch = 4,690번) | 한 걸음 MAC 중<br/>버려지는 dx 몫 | 수치 미분으로 gradient를<br/>다 구할 때의 비용 (역전파 대비) |

```text
Affine 1 forward   x@W1            ██████████████████████████████  12.85M
Affine 2 forward   a@W2            ▍                                0.16M
Affine 2 backward  dW2             ▍                                0.16M
Affine 2 backward  da              ▍                                0.16M
Affine 1 backward  dW1             ██████████████████████████████  12.85M
Affine 1 backward  dx (버려짐)     ██████████████████████████████  12.85M  ← 🟤
                                                          한 걸음 합계 39.0M MAC
```

- 한 걸음 합계 39.0M MAC, 그중 forward는 13.0M입니다.
- 수치 미분은 파라미터마다 forward를 2번 해야 하므로 101,770 × 2 × 13.0M ≈ **2.65조 MAC**. `gradient_check`가 파라미터마다 8개 위치만 뽑아 보는 이유입니다.
- Affine 1의 dx는 입력 픽셀에 대한 gradient라 학습에 쓰이지 않지만, `Affine.backward`는 자기가 첫 층인지 모르니 항상 계산합니다. PyTorch는 입력이 `requires_grad=False`면 이 계산을 건너뜁니다.
- 실제 시간 비율은 BLAS 구현과 캐시 상황에 따라 다르니 `time.perf_counter()`로 직접 재 봐야 합니다.

---

## 고장 실험실: 한 줄을 틀리면 loss 곡선이 이렇게 갈린다

같은 2층 구조를 나선형 점 3종류(300개)에 학습시키고, 코드 한 줄씩 일부러 틀려 봤습니다. 설정은 장난감용(은닉 32, B 32, lr 0.5, 150 epoch)이라 MNIST baseline과 다릅니다. 재현: `python docs/failure_lab.py docs/failure-lab.png`

![고장별 loss 곡선과 결정 경계](failure-lab.png)

| 고장 | 바꾼 코드 | epoch 1 → 150 loss | 정확도 | 증상 | 이유 |
| --- | --- | --- | :-: | --- | --- |
| **정상** | 구현 그대로 | 0.913 → **0.069** | **98%** | 꾸준히 내려가고 나선 세 갈래를 휘어진 경계로 가름 | Forward → Loss → Backward → Update가 맞게 연결된 기준선 |
| **ReLU 제거** | `network.py` layers에서 `ReLU()` 빼기 | 0.897 → 0.774 | 53% | 일찍 멈추고 경계가 직선 세 개뿐 | `x@W1@W2 = x@(W1W2)`. 은닉 32개를 둬도 한 층 선형 분류기와 표현력이 같음 |
| **/B 누락** | `losses.py` backward의 `/ batch_size` 빼기 | 6.10 → 5.09 (2.5~6 사이에서 튐) | 33% | 튀어 오르고 내려오지 못함 | gradient가 32배라 실효 lr이 0.5 → 16. 골짜기를 건너뛰며 튕김 |
| **새 배열 대입** | `params[key] = params[key] − lr*grad` | 1.18 → 1.17 | 29% | 처음 값 근처에서 평평 | dict만 새 배열을 가리키고 레이어는 옛 W를 계속 씀. 학습이 한 번도 반영되지 않음 |
| **W를 0으로 초기화** | `W1`, `W2`를 `np.zeros`로 | 1.102 → 1.102 | 33% | ln 3 = 1.099에 붙어 있음 | h가 전부 0이라 ReLU가 다 꺼져 W1로 gradient가 안 가고, a도 0이라 dW2도 0. b2만 배우는데 세 클래스 수가 같아 균등 확률에 머묾 |
| **lr 0.02** | `SGD(lr=0.02)` | 1.155 → 0.535 | 78% | 방향은 맞지만 150 epoch 안에 다 못 내려옴 | 보폭이 25분의 1. 고장이 아니라 느림. 같은 걸음 수에서 어디까지 가는지 비교 |

---

## 부품별로 깊게: 왜 이 식인가, 어디서 깨지나

각 부품 아래 **질문**은 코어타임 리뷰에서 한 사람씩 코드 없이 답해 볼 용도입니다.

### Affine · `layers.py`

```text
y  = x @ W + b
dW = xᵀ @ dout
db = dout.sum(axis=0)
dx = dout @ Wᵀ
```

- **왜** 세 gradient는 한 규칙에서 나옵니다: "forward에서 무엇에 곱해졌나". W는 x에 곱해졌으니 dW에 x가, x는 W에 곱해졌으니 dx에 W가 들어갑니다. 전치는 shape을 맞추다 보면 따라오는 결과라 외울 필요가 없습니다.
- **깨지는 지점** Affine 1의 dx는 매번 계산되지만 버려집니다([숫자판](#숫자판-매-걸음-행렬곱의-3분의-1은-아무도-쓰지-않는-dx를-만든다)). 레이어가 "내가 첫 층인지" 모르는 설계의 비용입니다.
- **질문** dW1의 한 열(뉴런 하나)이 통째로 0이 되는 조건은? → 그 뉴런이 배치 전체에서 꺼져 있으면 됩니다. 그 배치에서는 학습을 쉰 셈입니다.

### ReLU · `activations.py`

```text
a  = max(0, h)
dh = da · [h > 0]
```

- **왜** backward는 "통과/차단" 게이트입니다. 곱할 값이 0 아니면 1이라 계산이 거의 없습니다. Sigmoid는 기울기가 최대 0.25라 층을 지날 때마다 gradient가 줄어듭니다.
- **깨지는 지점** mask는 forward 입력으로 정해집니다. forward와 backward 사이에 다른 배치의 forward가 끼면 mask가 바뀌어 엉뚱한 칸을 막습니다.
- **질문** 학습 중 한 배치에서 `mask.mean()`을 찍으면 무엇을 알 수 있나? → 은닉 뉴런이 얼마나 꺼져 있는지, 죽은 뉴런이 늘어나는지.

### SoftmaxWithLoss · `losses.py`

```text
L = −z_y + log Σⱼ exp(zⱼ)
∂L/∂z_k = p_k − [k = y]
배치 평균이라 마지막에 /B
```

- **왜** 둘을 묶는 이유가 이 두 줄입니다. 따로 미분하면 softmax의 10×10 Jacobian을 샘플마다 곱해야 합니다. 또 logits 전체에 같은 상수를 더해도 L이 변하지 않으므로 gradient의 행 합이 0이어야 합니다(max를 빼도 되는 것과 같은 성질).
- **깨지는 지점** 확신하고 틀려도(p_정답 → 0) 정답 칸 gradient는 −1/B를 넘지 않습니다. loss는 폭발해도 미는 힘은 유계라 학습이 안정적입니다. MSE + sigmoid였다면 이 구간에서 gradient가 오히려 사라집니다.
- **질문** Σ dz = 0이면 db2의 원소 합도 매 걸음 0입니다. 그럼 SGD로 학습한 뒤 b2 원소의 합은? `np.sum(model.params["b2"])`로 확인해 보세요.

### SGD와 제자리 갱신 · `optimizers.py`

```text
params[key] -= lr * grads[key]
```

- **왜** 실제 보폭은 `lr × (1/B) × Σ 샘플별 gradient`입니다. lr과 /B는 곱해져서 한 보폭이 됩니다. 그래서 B를 바꾸면 같은 lr이라도 걸음 수와 걸음의 흔들림이 함께 바뀝니다.
- **깨지는 지점** `=`로 새 배열을 대입하면 레이어와 dict의 공유가 끊깁니다. 에러 없이 loss만 안 내려가서 찾기 어렵습니다.
- **질문** B를 128 → 256으로 늘리고 lr은 그대로 두면 epoch당 걸음 수와 epoch당 이동 거리는 어떻게 되나?

### 학습 루프 순서 · `training.py`

```text
logits = model.forward(x, train=True)
loss   = criterion.forward(logits, y)
model.backward(criterion.backward())
optimizer.update(model.params, model.grads)
```

- **왜** 캐시가 유효한 구간은 "이번 forward ~ 이번 backward"입니다. `Affine.backward`가 `self.dW`를 `+=`가 아니라 `=`로 덮어쓰도록 구현하면 우리 코드에는 zero_grad가 필요 없습니다. PyTorch는 gradient를 누적하므로 매 걸음 `optimizer.zero_grad()`를 부릅니다.
- **깨지는 지점** Backward와 Update 순서를 바꾸면 첫 걸음은 0 gradient로 아무 일도 안 하고, 이후는 직전 배치의 gradient로 갱신합니다. 에러 없이 학습이 되는 듯 보여 더 위험합니다.
- **질문** `model.grads["W1"]`은 매 backward마다 새 배열인가, 같은 배열인가? (`Affine.backward`의 대입과 `network.py backward`를 같이 보세요.)

### gradient check · `training.py`

```text
numeric  = (L(θ+ε) − L(θ−ε)) / 2ε
상대오차 = |n − a| / (|n| + |a|)  ≤ 1e-6
```

- **왜** 중앙 차분은 오차가 ε²에 비례해 한쪽 차분(ε에 비례)보다 정확합니다. `data.py`는 x를 float32로 주지만 W가 float64라 계산은 float64로 올라갑니다. float32였다면 ε = 1e-5의 loss 차이가 반올림 오차에 묻힙니다.
- **깨지는 지점** ReLU 꺾임: h가 ε보다 0에 가까운 칸은 θ±ε가 꺾임을 넘어 수치 미분이 틀립니다. 코드는 맞는데 W1에서만 가끔 실패하면 이것을 의심합니다.
- **질문** 왜 상대오차를 쓸까? gradient가 1e-8 크기인 칸과 1 크기인 칸에서 절대오차 1e-7의 의미가 어떻게 다른지 생각해 보세요.

### He 초기화 · `network.py`

```text
W ~ N(0, 1) × √(2 / fan_in)
```

- **왜** ReLU는 입력의 절반가량을 0으로 만들어 출력 분산을 반으로 줄입니다. √2를 곱해 그만큼 보상하면 층을 지나도 값의 크기가 유지됩니다. fan_in으로 나누는 건 784개 항을 더하면 분산이 784배로 커지기 때문입니다.
- **깨지는 지점** 0으로 초기화하면 모든 은닉 뉴런이 같은 값, 같은 gradient를 받아 영원히 똑같이 움직입니다(대칭). 이번 구조는 h가 전부 0이라 ReLU가 다 꺼져 아예 안 움직입니다(고장 실험실 "W를 0으로").
- **질문** W1의 표준편차는 √(2/784) ≈ 0.051, W2는 √(2/128) = 0.125입니다. 이 차이가 왜 필요한지 784와 128로 설명해 보세요.

---

## 바깥 지도: 같은 일을 다르게 하면, 한 곳을 바꾸면

### 실제 프레임워크에서는 어떻게 하나 (PyTorch)

| 우리 코드 | PyTorch | 차이가 주는 것 |
| --- | --- | --- |
| `Affine` | `nn.Linear` | 가중치를 (out, in)으로 저장해 `x @ W.T + b`로 계산. 같은 수식, 다른 저장 순서 |
| `SoftmaxWithLoss` | `nn.CrossEntropyLoss` | 이것도 logits를 받음. 모델 끝에 softmax를 두지 않는 설계가 같음 |
| 손으로 쓴 backward | `loss.backward()` (autograd) | forward 중 계산 그래프와 캐시를 자동 기록하고, 역순으로 같은 chain rule을 실행 |
| `self.dW = ...` (덮어쓰기) | `.grad += ...` (누적) | 매 걸음 `optimizer.zero_grad()` 필요. 대신 여러 배치 gradient를 모으기 쉬움 |
| dx를 늘 계산 | `requires_grad=False`면 건너뜀 | 입력 픽셀 gradient 같은 불필요한 계산을 안 함 |
| NumPy (CPU, BLAS) | CPU/GPU 텐서 | 행렬곱은 둘 다 BLAS 계열이 담당. 우리 크기에선 CPU로 충분 |

### 한 곳을 바꾸면 어디까지 번지나

| 바꾼 것 | 고칠 곳 | 그대로인 것 |
| --- | --- | --- |
| 은닉 128 → 256 | `network.py` 인자 하나 | layers, losses, optimizers, train 전부. 파라미터는 203,530개 |
| 3층으로 (Affine-ReLU 한 쌍 추가) | `network.py`의 params, layers, grads 매핑 | 레이어 클래스와 학습 루프. 레이어 단위로 나눈 이득 |
| SGD → Adam | `train()` 호출부 한 줄 | `update(params, grads)` 인터페이스가 같아서 나머지 그대로 |
| softmax와 CE를 분리 | `losses.py`에 두 클래스, backward 식 새로 | 모델과 학습 루프. 대신 Jacobian 계산이 늘어남 |
| MNIST → 다른 이미지 (예: 32×32 컬러) | `data.py`, 입력 크기 3072 | 은닉 이후 전부. 입력 차원은 W1 행 수에만 영향 |

### 다음 주 mini GPT로 가져가는 것

Forward → Loss → Backward → Update 네 단계와 `SoftmaxWithLoss`는 그대로입니다. 출력이 숫자 10개 대신 단어장 크기(vocab)만큼의 logits가 되고, 행 수가 B에서 B×T(문장 길이)로 늘 뿐입니다. 바뀌는 것은 가운데 층입니다: Embedding, Attention, LayerNorm(BatchNorm 대신), GELU(ReLU 대신), 잔차 연결. 그리고 backward는 PyTorch autograd가 대신합니다. 이번 주에 손으로 한 "캐시 → chain rule → 같은 shape의 grad"가 autograd 안에서 그대로 일어납니다.

---

## 팀 토론 질문: 먼저 각자 답하고 펼쳐 보기

<details>
<summary>ReLU를 빼면 784 → 128 → 10 모델(101,770개)은 파라미터 몇 개짜리 모델과 표현력이 같은가?</summary>

`x@W1@W2 + (b1@W2 + b2) = x@W + b` 꼴이라 784×10 + 10 = **7,850개**짜리 한 층 Affine과 같습니다. 파라미터를 13배 써도 표현할 수 있는 함수는 늘지 않습니다.
</details>

<details>
<summary>출력층 backward에서 /B를 빼먹으면 lr 0.1은 실제로 얼마처럼 작동하나?</summary>

gradient가 B배가 되니 0.1 × 128 = **12.8**입니다. 마지막 배치(60,000 = 128 × 468 + 96이라 96장)에서는 9.6. 고장 실험실의 "/B 누락"이 같은 현상입니다.
</details>

<details>
<summary>train()에서 Backward와 Update 순서를 바꾸면 무슨 일이 생기나? 에러가 나나?</summary>

에러는 안 납니다. 첫 update는 0으로 초기화된 grads라 아무것도 바꾸지 않고, 이후 매 걸음은 직전 배치의 gradient로 갱신합니다. 한 걸음 늦은 SGD라 loss가 대체로 내려가서 버그가 숨습니다.
</details>

<details>
<summary>dlogits 각 행의 합이 0인 이유는? 그 결과 b2에는 어떤 성질이 생기나?</summary>

Σp = 1, Σonehot = 1이라 행 합이 0. db2 = 배치 합이므로 db2 원소의 합도 0이고, SGD에서는 b2 원소의 합이 학습 내내 초기값 0으로 유지됩니다. Adam은 원소마다 보폭을 다르게 나눠서 이 성질이 깨집니다.
</details>

<details>
<summary>정답 확률이 0.001인 샘플의 loss와 dlogits 정답 칸 값은?</summary>

loss는 −ln 0.001 ≈ **6.91**로 크지만 정답 칸 gradient는 (0.001 − 1)/B ≈ −0.999/B로 −1/B를 넘지 않습니다. 벌점은 커도 미는 힘은 유계입니다.
</details>

<details>
<summary>baseline에서 B와 은닉 크기가 둘 다 128인 게 왜 위험한가?</summary>

축을 바꿔 쓴 실수가 shape 검사를 통과할 수 있습니다. 예를 들어 (128, 128) 배열에 대한 `sum(axis=1)`과 `sum(axis=0)`은 shape이 같습니다. 그래서 작은 테스트는 B, 입력, 은닉, 출력을 모두 다른 숫자로 잡아야 합니다.
</details>

<details>
<summary>gradient check가 W1에서만 가끔 1e-4 수준으로 실패한다. 코드 말고 의심할 것은?</summary>

ReLU 꺾임입니다. h가 ε(1e-5)보다 0에 가까운 칸은 θ+ε와 θ−ε에서 ReLU 상태가 달라져 수치 미분 자체가 틀립니다. 검사 위치나 seed를 바꿔 재현되는지 봅니다.
</details>

<details>
<summary>Affine 1의 dx 계산을 빼면 한 걸음이 얼마나 빨라질까? 숫자로 추정하고 측정 방법을 말해 보자.</summary>

행렬곱 MAC 기준 **약 33% 감소**합니다. 실제 시간은 BLAS와 메모리 상황에 따라 다르니, 레이어에 `need_dx` 플래그를 두고 `time.perf_counter()`로 한 epoch씩 비교합니다. 이건 추정이고 측정이 답입니다.
</details>

---

<sub>손 계산 예시의 x, W, b는 직접 따라 계산할 수 있게 정한 값이고, 그 결과와 숫자판 수치는 NumPy로 다시 계산해 확인했습니다. 고장 실험실 수치는 `docs/failure_lab.py`로 재현됩니다(실행 방법은 [README](../README.md#실행-방법)). 과제 원문: krafton-jungle/mnist-lab-v2.</sub>
