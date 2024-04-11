# **RNN**
RNN은 순환 신경망의 약자로 **연속적인 데이터(Sequence data)** 를 처리하는데 적합한 구조를 가진 신경망이다.
RNN은 **각 시점(Time step)** 의 데이터가 이전의 데이터와 독립적이지 않다는 특성을 이용해 효과적으로 작동한다.

좀 더 자세히 말해보자면 RNN은 이전에 처리한 데이터를 다음 단계에 활용하고 현재 입력 데이터와 함께 모델 내부에서 과거의 상태를 기억해 현재 상태를 예측한다.

이 신경망은 시계열 데이터, 자연어 처리, 음성 인식 및 기타 **연속 데이터(Sequence data)** 와 같은 영역에서 널리 사용된다. 이러한 데이터들은 일반적으로 길이가 가변적이며 순서에 따라 의미가 있기 때문에, 순환 신경망은 이러한 데이터를 처리하기에 적합하다.

 **연속적인 데이터의 예시**
* 주가 데이터세트
* 자연어
  > `나는 밥을 먹었다`
  > `i am hungry`
* 음성 데이터

## **RNN의 구조**

### 1. 기본구조

순환 신경망은 연속형 데이터를 순서대로 입력받아 처리하며 각 시점마다 **은닉 상태(Hidden state)** 의 형태로 저장한다. 각 시점의 데이터를 입력으로 받아 은닉 상태와 출력값을 계산하는 노드들을
 순환 신경망의 셀이라 한다.
******![](https://velog.velcdn.com/images%2Fyuns_u%2Fpost%2Fccbb28ea-fa08-4d23-804e-419e6f578e4b%2Fimage.png)******
 > 위 사진은 순환 신경망의 예시이다. 출처:[link](https://velog.io/@yuns_u/%EC%88%9C%ED%99%98-%EC%8B%A0%EA%B2%BD%EB%A7%9DRNN-Recurrent-Neural-Network)

여기서 h(t)는 이렇게 계산된다.

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/e4a1ae97-03b3-47f1-a710-672e5f269ea8)
 > 출처:자연어처리와 컴퓨터비전 심층학습-윤대희,김동화 등 page:306

O는 활성화 함수고 h(t-1)는 t-1시점의 은닉 상태, x(t)는 현시점의 입력값, W(hh)는 이전 시점의 은닉 상태 h(t-1)에 대한 가중치, W(xh)는 현재 시점 x(t)에 관한 가중치 이고 b(h)는 현재 시점의 은닉 상태 h(t)의 편향 값이다.
***


출력값은 이렇게 계산된다.

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/4605494b-628d-4425-ad4f-edfbbf501103)
 > 출처:자연어처리와 컴퓨터비전 심층학습-윤대희,김동화 등 page:307

W(hy)는 현재 시점의 은닉상태 h(t)에 대한 가중치이고 b(y)는 출력값 y(t)에 관한 편향을 의미한다.
***

### 2.일대다 구조

**일대다 구조(One-to-Many)** 는 하나의 입력 시퀀스에 대해 여러 개의 출력값을 생성하는 순환 신경망 구조다.

이미지 데이터를 입력 받으면 이미지에 대한 설명을 출력하는 이미지 캡셔닝 모델이 그 예시가 될 수 있다.

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/2a1b259e-eecd-4573-baf4-c12bfa24c149)
 > 출처:자연어처리와 컴퓨터비전 심층학습-윤대희,김동화 등 page:308
***

### 3. 다대일 구조

**다대일 구조(Many-to-One)** 는 여러개의 연속적인 입력에 대해 하나의 출력값을 생성하는 순환 신경망이다.

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/91a6de0d-6026-4093-af1b-4998e6fa1e51)
 > 출처:자연어처리와 컴퓨터비전 심층학습-윤대희,김동화 등 page:308
***

예시로 감성 분류 분야에서 다대일 구조를 사용하여 특정 문장를 입력하면 그 사람의 주된 감정 상태가 무엇인시 예측하는 모델이 있다.(이것은 snow-ball 2023 2학기 프로젝트에서 만들었다.)

### 4.다대다 구조

**다대다 구조(Many-to-Many)** 는 입력 되는 데이터 개수와 출력되는 데이터 개수의 길이가 여러 개인 경우에 사용되는 신경망 구조다.

예시로 입력 문장에 대해 번역된 출력 문장을 생성하는 번역기, 음성 인식 시스템에서 음성 신호를 입력으로 받아 문장을 출력하는 음성 인식기 등에서 사용한다.

다대다 구조에서 입력 되는 데이터 개수와 출력되는 데이터 개수가 다를 수 있다. 이 경우에는 입력되는 데이터와 출력되는 데이터 개수를 맞추기 위해 **패딩(padding,대충 빈 공간을 0으로 채움)** 을 추가하거나 잘라내는 등의 전처리 과정이 수행된다.

#### RNN에서의 패딩
 RNN에서 패딩은 각각 입력의 차원이나 시퀀스의 길이가 같지 않기 때문에 이를 맞춰주기위해 0을 넣어주는 작업이다. RNN에서 패딩은 크게 두가지 방식으로 pre와 post가 있다. pre는 0을 앞에다 채우는 것이고 post는 뒤에다 0을 채우는 것이다.

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/2e24f7ed-6f7e-4ae7-a73b-1e427b4a1c21)
> 출처:[link](https://biology-statistics-programming.tistory.com/42)

입력의 차원을 맞추는 과정에서 pre방식이나 post방식이나 큰차이는 없겠지만 시퀀스의 길이를 맞추는 경우, 다대일 구조(many to one)에서는 마지막 정보가 가장 큰 영향을 주기 때문에 post방식은 효율이 안좋을 것이다. 마찬가지로 다대다 구조(many to many)에서는 처음에 주어진 정보가 간접적으로 계속 끝 까지 영향을 주기 때문에 pre방식은 효율이 좋지 않을 것이다. 그러나 이론적으로 그렇다는 것이지 실제에서는 어느 한쪽이 무조건 좋다고 장담할 수 없다.

다대다 구조는 **시퀸스-시퀸스(Seq2Seq)** 구조로 이루어져 있다. 이 구조는 입력 시퀸스를 처리하는 **인코더(Encoder)** 와 출력 시퀸스를 생성하는 **디코더(Decoder)** 로 구성되어 있다.

인코더는 입력 데이터를 처리해 고정 크기의 벡터를 출력하고 디코더는 이 벡터를 입력 받아 출력 데이터를 생성한다.

### 5.양방향 순환 신경망
**양방향 순환 신경망(Bidirectional Recurrent Network, BiRNN)** 은 기본덕인 순환 신경망에서 시간 방향을 양방향으로 처리할 수 있도록 고안된 신경망이다.

순환 신경망은 현재시점의 입력값을 처리하기 위해 이전 시점의 은닉상태를 이용한다. 하지만 이것은 이전 시점 뿐만 아니라 이후 시점 까지의 은식 상태도 함께 이용한다. 대부분의 연속형 데이터는 이전 시점 데이터뿐만 아니라 이후 시점 데이터와도 큰 상관관계를 가지고 있다.

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/4e4d0410-6b23-4c05-a9c1-1190da3177f8)
> 출처:자연어처리와 컴퓨터비전 심층학습-윤대희,김동화 등 page:310
***

`h(->,t)(t)=O(W(->,hh)*h(t-1)+W(->,xh)*x(t)+b(->,h))`

`h(<-,t)=O(W(<-,hh)*h(t+1)+W(<-,xh)*x(t)+b(<-,h))`

`y(t)=W(hy)[h(->,t),h(<-,t)]+b(y)`

이 식들은 출력값과 은닉값을 표현한 것이다.

### 6.다중 순환 신경망

**다중 순환 신경망(Stacked Recurrent Neural Network)** 은 여러 개의 순환 신경망을 연결하여 구성한 모델로 각 순환 신경망이 서로 다른 정보를 처리하도록 설계되어 있다.

이렇게 여러 개의 층으로 구성된 RNN은 데이터의 다양한 특징을 추출할 수 있어 성능이 향상될 수 있다. 또한 복잡란 패턴을 학습할 수 있다. 그러나 층이 깊어지면 깊어질 수록 학습시간이 오래 걸리고 기울기 소실 문제가 발생할 가능성이 높아진다.

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/4654dd70-84da-4c75-965b-b8202eb94279)
> 출처:자연어처리와 컴퓨터비전 심층학습-윤대희,김동화 등 page:311
***

## 파이토치에서 신경망 클레스
```python
rnn=torch.nn.RNN(
    input_size,
    #입력특성의 크기
    hidden_size,
    #은식 상태 크기
    num_layers=1,
    #계층수
    ninlinearity="tanh",
    #활성화 함수
    bias=False,
    #편향값 사용 유무
    batch_first=True,
    #배치 우선 여부(입력 배치 크기를 첫번째 차원으로 사용할건지 결정)
    #참이라면[배치 크기,시퀀스 길이, 입력 특성 크기]로 입력해야함
    #거짓이라면 [시퀀스 길이,배치 크기, 입력 특성 크기]로 입력해야함
    dropout=0,
    #드롭 아웃 비율 설정(0.3이라면 랜덤하게 전체 30% 노드를 비활성화함)
    bidirectional,
    #양방향 순환 신경망
    
```

```python
import torch
from torch import nn


input_size = 128
ouput_size = 256
num_layers = 3
bidirectional = True

model = nn.RNN(
    input_size=input_size,
    hidden_size=ouput_size,
    num_layers=num_layers,
    nonlinearity="tanh",
    batch_first=True,
    bidirectional=bidirectional,
)

batch_size = 4
sequence_len = 6

inputs = torch.randn(batch_size, sequence_len, input_size)
h_0 = torch.rand(num_layers * (int(bidirectional) + 1), batch_size, ouput_size)

outputs, hidden = model(inputs, h_0)
print(outputs.shape)
print(hidden.shape)
```

출력값

torch.Size([4, 6, 512])

torch.Size([6, 4, 256])

***
batch_first가 True라면 입력을 
(배치 크기, 시퀀스 길이(시점 수 입니다.), 입력 특성크기)로 해야한다.

텐서가 왜 저렇게되는지 계산해 보자면 초기 은닉상태는(계층 수 * 양방향 여부+1, 배치 크기, 은닉 상태 크기)으로 계산된다. 최종 은닉상태은 초기 은닉상태랑 똑같다.

출력값의 size는 (배치크기, 시퀀스 길이, (양방향여부+1)*은닉 상태 크기)가 된다.

**참고로 hidden값의 shape는 batch_fist의 유무에 상관없이 항상(계층수(양방향 이면 두배), 배치 크기, 입력 특성 크기)이다. 따라서 헷갈리 수 있으므로 batch_first를 False로 두는 것도 나쁘지 않다.**

**참고로 "은닉층의 shape와 입력층의 shape가 다른데 어떻게 연산을 하는거냐?" 라고 묻는다면 대답해주는게  인지상정 파이토치 내에서는 가중치를 이용해 차원을 똑같이 만든 다음에 연산한다.**

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/bb1c2e8c-472f-4c09-9fa2-fe9754a92f2d)
![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/1fdc46bb-d780-4cc9-b150-735bd91f5ed2)

**이렇게 입력과 은닉값을 전치시킨다음 가중치와 곱한다. 그런다음 전치시키면 저렇게 나온다. 출력값은 저 두값을 더한다음 활성화 함수를 통과 시켜주면 된다. 나는 이해하기 쉽게 입력값 출력값 가중치값을 모두 2로 설정하고 활성화 함수로는 RELU함수를 사용했다.**

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/524bdc68-1141-4981-baf5-0c2a3250c1bd)

출처:[link](https://wikidocs.net/22886)

***
위의 사진은 "가중치를 어떠한 기준으로 어떻게 shape를 선정하는가?"에 대한 수식이다. 여기서 d는 단어벡터의 크기, D(h)은닉 상태의 크기를 말한다. 참고로 b는 편향값이다.

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/ff9acf86-d001-4c64-968e-7ae6c92493be)

이것은 양방향 RNN 출력값이다. 위 수식처럼 두개의 출력값이 벡터를 이루고 있는 모습을 볼 수 있다.

# **LSTM**
장단기 메모리(Long Short-Term Memory, LSTM)은 기존 순환 신경망이 갖고 있던 장기 의존성 문제와 기울기 소실 문제를 해결한 모델이다.

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/b37151fd-f366-4d1a-86e0-b9fee0850309)

> 출처:[link](https://dgkim5360.tistory.com/entry/understanding-long-short-term-memory-lstm-kr)

***
 RNN은 이전 값이나 이후 값을 현재 셀에 가져와 이전 정보나 이후 정보를 기억한다. 현재 셀이 바로 옆에 있는 셀들의 정보들과 관계가 많고 멀리 있는 셀들의 정보들과 관계가 많이 없다면 문제가 되지 않는다. 그러나 멀리 있는 즉, 긴 기간에 있는 셀들의 정보와 연관이 깊은 문제는 어려워한다. 이것이 장기 의존성 문제이다.

RNN이 역전파를 통해 가중치값을 업데이트할떄 활성화 함수의 기울기(미분)을 이용하게 되는데 이게 계층이 깊어질 수록  기울기가 점점 0에 가까워져 소실되게 된다. 이것이 기울시 소실 문제이다.

LSTM은 이 두 문제를 해결하기 위해 장단기 메모리를 사용한다. 장단기 메모리는 순환 신경망과 비슷한 구조를 가지지만, 메모리 셀(Memory cell)과 게이트(Gate)라는 구조를 도입해 장기 의존성 문제와 기울기 소실 문제를 해결하였다.

장단기 메모리는 셀 상태(Cell state)와 망각 게이트(Forget gate), 기억 게이트(Input gate), 출력 게이트(Output gate)로 정보의 흐름을 제어한다.

* 셀상태: 정보를 저장하고 유지하는 메모리 역할을 한다. 출력 게이트와 망각 게이트에 의해 제어된다.

* 망각 게이트: 장단기 메모리에서 이전 셀 상태에서 어떠한 정보를 삭제할지 결정하는 역할을 하며 현재 입력과 이전 셀 상태를 입력으로 받아 어떤 정보를 삭제할지 결정한다.

* 입력 게이트: 새로운 정보를 어떤 부분에서 추가할지 결정하는 역할을 하며 현재 입력과 이전 셀 상태를 입력 받아 어떤 정보를 추가할지 결정한다.

* 출력 게이트: 셀 상태 중 어떤 부분으로 출력할지 결정하는 역할을 하며 현재 입력과 이전 셍 상태, 그리고 새로 추가된 정보를 입력으로 받아 출력할 정보를 결정한다.

## LSTM의 구조
![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/95369bc6-37ec-4a66-a5c4-6d5fdd8ce099)

> 출처:자연어처리와 컴퓨터비전 심층학습-윤대희,김동화 등 page:315
***
메모리 셀은 RNN의 은닉 상태와 비슷하게 현재 시점의 입력과 이전 시점의 은닉 상태를 기반으로 정보를 계산하고 저장한다. 그러나 RNN과는 다르게 출력값을 계산하는데 직접적으로 사용되지 않는다. 대신 망각 게이트, 입력 게이트, 출력 게이트를 통해 어떤 정보를 버릴지, 어떤 정보를 기억할지, 어떤 정보를 출력할지 결정한다.

세 가지의 게이트는 모두 활성화 함수로 시그모이드 사용한다. 따라서 게이트의 출력 값은 각각 0에서 1사이이다. 이 출력값이 해당 게이트가 입력 값에 대해 얼마나 많은 정보를 통과 시킬지 결정한다. 

첫 번째 연산은 망각 게이트로 출력값이 1에 가까울 수록 이전 시점의 기억 상태가 현재 시점의 기억 상태에 완전히 반영되지만 0에 가까울 수록 이전 시점의 기억 상태는 현재 시점의 기억 상태에 완전히 반영되지 않는다.

두 번째 연산은 입력 게이트로 현재 시점의 입력과 이전 시점의 은닉 상태를 입력으로 받아 시그모이드 함수를 거친 값과 tanh 함수를 거친 값의 곱으로 새로운 기억 값을 계산한다. 여기서 시그모이드 함수는 입력값의 중요도를 결정하고 tanh 함수는 입력값을 -1과 1사이의 값으로 변환한다. 따라서 기억 게이트는 어떤 정보를 얼마나 추가할지 결정한다.

세 번째 연산은 출력 게이트로 현재 시점의 입력과 이전 시점의 은닉 상태, 새로 업데이트된 메모리 셀을 입력으로 받아 현재 시점의 출력값을 계산한다.

이러한 게이트들은 입력 값에 대한 가중치를 동적으로 조절하면서 적절한 정보만을 기억하고 유지할 수 있다는 장점을 가지고 있다.

## 게이트들의 연산 과정

### 1.망각 게이트

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/a9540134-3039-462c-a348-1ad836030472)
> 출처:자연어처리와 컴퓨터비전 심층학습-윤대희,김동화 등 page:317
***

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/54dfde2c-2c59-4e30-b304-e6ff92ab626b)
> 출처:자연어처리와 컴퓨터비전 심층학습-윤대희,김동화 등 page:317
***
![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/fc5b5e27-7c26-43a6-9ff8-bbd1ff7256a5)와
![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/3de47ed6-074e-47d9-8ccf-19d41fbaaf0e)는 입력값과 은닉상태를 위한 가중치이다 b(f)는 망각 게이트의 편향이다.

망각 게이트는 두 가중치를 통해 망각 게이트 출력 값을 최적화 한다. 이 출력값은 메모리 셀을 계산하기 위한 가중치로 사용된다.

### 2. 입력 게이트

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/4bbc5967-d93c-4570-9fc2-98d9ad99b0aa)
> 출처:자연어처리와 컴퓨터비전 심층학습-윤대희,김동화 등 page:318
***
![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/aa60dc7d-138d-4ae3-888b-557699540c00)
> 출처:자연어처리와 컴퓨터비전 심층학습-윤대희,김동화 등 page:318
***
 g(i)는 -1과 1사이의 값을 가진다. 이것 만으로는 새로운 은닉 상태를 계산하기 위해 이 은닉 상태를 얼마나 기억할지 제어하기 어렵다.

그래서 i(t)값으로 새로운 은닉 상태의 기억을 제어한다. i(t)는 0과 1사이의 값을 가지므로 현재 시점에서 얼마나 많은 정보를 기억할 것인지를 결정하는 가중치 역할을 한다.

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/7ddf1dde-170e-46df-91c9-28ad0fbc0652)
> 출처:자연어처리와 컴퓨터비전 심층학습-윤대희,김동화 등 page:318
***
이것은 메모리 셀 값이다. 망각게이트의 출력값에다 이전 시점의 메모리 셀값(c(t-1))을 아다마르 곱(행렬 곱이 아닌 그냥 원소별로 매치해서 곱한것)한 다음 입력 게이트의 값들을 아다마르 곱한 것을 더한다.

### 3.출력 게이트

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/d2def1ca-7876-479e-acae-bd33a77a0620)
> 출처:자연어처리와 컴퓨터비전 심층학습-윤대희,김동화 등 page:319
***

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/db385e09-f390-4d66-bb98-8577656738c9)
> 출처:자연어처리와 컴퓨터비전 심층학습-윤대희,김동화 등 page:320
***
![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/2d228cf3-9cfc-4987-933e-302d503dcd9c)
> 출처:[link](https://velog.io/@dkdlwlswk/%EB%94%A5%EB%9F%AC%EB%8B%9D-%EC%88%9C%ED%99%98-%EC%8B%A0%EA%B2%BD%EB%A7%9D-LSTM)

***


출력게이트도 마찬가지로 아다마르 곱을 이용해 현재 시점의 은닉상태를 계산한다.

## 장단기 메모리 클래스(pytorch)
```python
rnn=torch.nn.LSTM(
    input_size,
    #입력특성의 크기
    hidden_size,
    #은식 상태 크기
    num_layers=1,
    #계층수
    bias=False,
    #편향값 사용 유무
    batch_first=True,
    #배치 우선 여부(입력 배치 크기를 첫번째 차원으로 사용할건지 결정)
    #참이라면[배치 크기,시퀀스 길이, 입력 특성 크기]로 입력해야함
    #거짓이라면 [시퀀스 길이,배치 크기, 입력 특성 크기]로 입력해야함
    dropout=0,
    #드롭 아웃 비율 설정(0.3이라면 랜덤하게 전체 30% 노드를 비활성화함)
    bidirectional,
    #양방향 순환 신경망 설정
    proj_size=0
    #장단기 메모리 계층에 대한 선형 투사(벡터를 선형 변환하여 다른 차원의 벡터로 변환)의 크기를 결정
    
```

```python
import torch
from torch import nn


input_size = 128
ouput_size = 256
num_layers = 3
bidirectional = True
proj_size = 64

model = nn.LSTM(
    input_size=input_size,
    hidden_size=ouput_size,
    num_layers=num_layers,
    batch_first=True,
    bidirectional=bidirectional,
    proj_size=proj_size,
)

batch_size = 4
sequence_len = 6

inputs = torch.randn(batch_size, sequence_len, input_size)
h_0 = torch.rand(
    num_layers * (int(bidirectional) + 1),
    batch_size,
    proj_size if proj_size > 0 else ouput_size,
)
c_0 = torch.rand(num_layers * (int(bidirectional) + 1), batch_size, ouput_size)

outputs, (h_n, c_n) = model(inputs, (h_0, c_0))

print(outputs.shape)
print(h_n.shape)
print(c_n.shape)

```

출력값은

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/79ea791e-25c3-49c5-81d2-bbd37cff422a)
이렇게 나온다.

입력값의 차원은 [배치 크기, 시퀀스 길이, 입력 특성 크기]로 나온다.

초기 은닉 상태는 순환 신경망과 동일하지만  선형 투사를 통해 출력하는 경우 출력층의 차원을 변경할 수 있으므로 투사 크기 0보다 큰경우 출력 층의 차원을 투사 크기로 입력한다.-->[계층수*(양방향여부+1), 배치 크기, 입력 특성 크기]

초기 메모리셀은 초기 은식 상태와 동일한 상태가 된다. 

순방향 연산 결과는 기본적으로 RNN과 동일하지만 선형 투사가 적용되면 [배치 크기,  시퀀스 길이, (양방향 여부+1)*투사 크기]로 구성된다.

최종 은닉 상태와 최종 메모리 셀의 차원은 초기와 동일하다.

