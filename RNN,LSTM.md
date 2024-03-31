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

여기서 ht는 이렇게 계산된다.

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/e4a1ae97-03b3-47f1-a710-672e5f269ea8)
 출처:자연어처리와 컴퓨터비전 심층학습-윤대희,김동화 등 page:306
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

패딩과정은 아래에서 자세히 설명하겠다.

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

** 이렇게 입력과 은닉값을 전치시킨다음 가중치와 곱한다. 그런다음 전치시키면 저렇게 나온다. 출력값은 저 두값을 더한다음 활성화 함수를 통과 시켜주면 된다. 나는 이해하기 쉽게 입력값 출력값 가중치값을 모두 2로 설정하고 활성화 함수로는 RELU함수를 사용했다.**

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/524bdc68-1141-4981-baf5-0c2a3250c1bd)

출처:[link](https://wikidocs.net/22886)

***
위의 사진은 "가중치를 어떠한 기준으로 어떻게 shape를 선정하는가?"에 대한 수식이다. 여기서 d는 단어벡터의 크기, D(h)은닉 상태의 크기를 말한다. 참고로 b는 편향값이다.

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/ff9acf86-d001-4c64-968e-7ae6c92493be)

이것은 양방향 RNN 출력값이다. 위 수식처럼 두개의 출력값이 벡터를 이루고 있는 모습을 볼 수 있다.

# **LSTM**
장단기 메모리(Long Short-Term Memory, LSTM)은 기존 순환 신경망이 갖고 있던 기억력 부족과 기울기 소실 문제를 해결한 모델이다.



