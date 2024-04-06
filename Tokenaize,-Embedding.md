# 토큰화
 컴퓨터가 인간의 언어를 이해하고 해석 및 생성하기 위한 기술인 자연어처리를 하기 위해 말뭉치를 토큰으로 나눠야한다. 여기서 말뭉치는 자연어 모델을 훈련하고 평가하는데 사용되는 대규모의 자연어이다.

 토큰화는 자연어를 컴퓨터가 이해할 수 있게 나누는 과정이다. 토큰화는 컴퓨터가 텍스트를 보다 효율적으로 분석하고 처리할 수 있도록하는 중요한 단계이다. 이 토큰화를 위해 토크나이저를 사용한다. 토크나이저는 텍스트 문자열을 토큰으로 나누는 알고리즘이다.

## 1. 단어 및 글자 토큰화
### 1. 단어 토큰화
**단어 토큰화(Word Tokenization)**는 텍스트의 단위인 단어로 분리하는 작업이다. 모든 언어에 띄어쓰기가 있는건 아니지만 대부분의 언어는 띄어쓰기를 이용해 문장을 의미 있는 단위로 분리하여 표현한다. 단어 토큰화는 split()메서드를 이용하면 쉽게 토큰화 가능하다.

```python
sentence="i am a bold"
tokenized=sentence.split()
print(tokenized)
```
![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/47a24699-4366-4810-bf86-99bd896c2620)

그러나 단어 토큰화는 한국어 접사, 문장 부호, 오타 혹은 띄어쓰기 오류 등에 취약하다는 단점이 있다.

### 2. 글자 토큰화
글자 토큰화(Character Tokenization)는 띄어쓰기뿐만 아니라 글자 단위로 문장을 나누는 방식으로, 비교적 작은 단어 사전을 구축할 수 있다는 장점이 있다. 작은 단어 사전을 사용하면 학습 시 자원을 아낄 수 있으며, 전체 말뭉치를 학습할 때 각 단어를 더 자주 학습할 수 있다는 장점이 있다.

```python
sentence="i am a bold"
tokenized=list(sentence)
print(tokenized)
```
![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/82ceac24-00ab-4490-aa92-ff856ac1b3c7)
***

영어의 경우에는 알파벳 단위로 잘 나뉘지만 한국어는 한 글자가 여러 자음과 모음으로 나눠져 있기 때문에 자소 단위로 나눠줘야 한다. 파이썬에서 자모 함수를 이용하면 수행할 수 있다.

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/12129702-2834-4d50-8b96-d86706783dda)
> 출처:자연어처리와 컴퓨터비전 심층학습-윤대희,김동화 등 page:235

이렇게 글자 단위로 토큰화 하면 단어 단위로 토큰화하는 것에 비해 비교적 적은 크기의 단어 사전을 구축할 수 있다. 글자 토큰화는 단어 토큰화의 단점이 있었던 접사, 문장 부호의 의미를 학습할 수 있다. 그러나 개별 토큰은 아무런 의미가 없으므로 자연어 모델이 각 토큰의 의미를 조합해 결과를 도출해야한다. 또한 이 방식을 사용해 문장 생성이나, 개체명 인식(Name Entity Rocognition)등을 구현할 경우, 다의어나 동음이의어가 많은 영역에서 구별하는 것이 어려울 수 있다. 또한 모델 입력 시퀀스(sequence)의 길이가 길어질 수록 연산량이 증가한다.

## 2. 형태소 토큰화
형태소 토큰화란 텍스트를 형태소 단위로 나누는 토큰화 방법으로 언어의 문법과 구조를 고려해 단어를 분리하고 이를 의미 있는 단위로 분류하는 작업이다. 형태소 토큰화는 한국어 같은 교착어인 언어에서 중요하게 수행된다. 한국어는 대부분의 언어와 달리 각 단어가 띄어쓰기로 구분되지 않는다. 한국어는 어근에 다양한 접사와 조사가 조합되어 하나의 낱말을 이루므로 각 형태소를 적절히 구분해 처리해야한다.

형태소를 토큰화 하는 라이브러리는 KoNLPy,NLTK,spaCy가 있다.

### KoNLPy
KoNLPy는 한국어 자연어 처리를 위해 개발된 라이브러리로 명사 추출, 형태소 분석, 품사 태깅 등의 기능을 제공한다.

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/45d5a7ee-ac79-49f8-ae8c-269023ee531c)
![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/3a95fe5b-bcaf-4a04-bbd8-9d12bfa05b58)
> 출처:자연어처리와 컴퓨터비전 심층학습-윤대희,김동화 등 page:238~239
***

위의 사진은 KoNLPy를 통해 명사,구문,형태소를 추출하고 품사를 태깅하는 코드이다.

### NLTK
NLTK(Natural Language Toolkit)는 자연어 처리를 위해 개발된 라이브러리로 토큰화, 형태소 분석, 구문 분석, 개체명 인식 감성 분석 등과 같은 기능을 제공한다. 이 NLTK의 라이브러리로는 Punkt 모델과 Averaged Perceptron Tagger 모델이 있다.

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/5e8531f5-f30b-4a41-95ae-dff7cb51df3c)
> 출처:자연어처리와 컴퓨터비전 심층학습-윤대희,김동화 등 page:243
***

위의 사진은 punkt 모델과 averaged_perceptron_tagger 모델을 install하는 코드이다.

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/8acf6b82-4979-490c-a403-4e8e08f5723b)
> 출처:자연어처리와 컴퓨터비전 심층학습-윤대희,김동화 등 page:243
***

 위의 사진은 문장을 받아 공백을 기준으로 단어를 분리하고, 구두점 등을 처리해 각각의 단어를 추출하는 코드와 마침표, 느낌표, 물음표 등의 구두점을 기준으로 문장을 분리하는 코드이다.

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/f6c2eea3-41c0-477c-a189-4595de7f9f9e)
> 출처:자연어처리와 컴퓨터비전 심층학습-윤대희,김동화 등 page:244
***

위 사진은 NLTK를 이용해 품사 태깅하는 코드이다.

### spaCy
spaCy는 사이썬(Cython)기반으로 개발된 오픈 소스 라이브러리로서, NLTK 라이브러리와 마찬가지로 자연어 처리를 위한 기능을 제공한다. NLTK와의 차이점은 빠른 속도와 높은 정확도를 목표로하는 머신러닝 기반의 자연어 처리 라이브러리라는 것이다. spaCy는 NLTK에서 사용하는 모델보다 더 크고 복잡하며 더 큰 자원을 요구한다.

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/3330a643-3499-462d-9378-90fda7ec1ffb)
> 출처:자연어처리와 컴퓨터비전 심층학습-윤대희,김동화 등 page:246
***

위 사진은 spaCy를 이용해 품사 태깅을 하는 코드이다.

이런 토큰화 과정은 컴퓨터가 자연어를 이해할 수 있게해주므로 자연어 처리에서 매우 중요한 전처리 작업이다. 띄어쓰기와 맞춤법이 잘 지켜지지 않는 경우나 신조어나 외래어, 특정 도메인에서 사용되는 축약어 등에는 완벽하게 대응하기 어렵다. 그럼에도 형태소 분석과 품사 태깅은 자연어 처리에서 필수적인 작업으로, 이를 통해 단어의 의미를 파악하고 문장의 구조를 이해할 수 있다.

# 임베딩(embedding)
컴퓨터는 텍스트 자체를 이해할 수 있다. 따라서 텍스트를 숫자로 변환하는 텍스트 **벡터화(Text vectorization)** 과정이 필요하다. 이것이 임베딩이다.

기초적인 텍스트 벡터화로는 **원-핫 인코딩(One-Hot Encoding), 빈도 벡터화(Count Vectorization)** 등이 있다.

## * 원-핫 인코딩(One-Hot Encoding)
원-핫 인코딩은 문장에서 등장하는 각 단어를 고유한 색인 값으로 매핑한 후 해당 색인 위치를 1로 표시하고 나머지 위치는 모드 0으로 표시하는 방식이다.

ex)
![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/af7a95a3-d350-41d7-a9ea-f1ea84c40537)
![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/1ba6de38-52fc-48b3-bafc-c90c58db4212)
> 출처:자연어처리와 컴퓨터비전 심층학습-윤대희,김동화 등 page:264~265
***

원-핫 인코딩은 단어나 문장을 벡터형태로 변환하기 쉽고 간단하다는 장점이 있다. 그러나 단어 하나 당 단어 집합의 크기를 가지기 때문에 큰 단어 집합을 가지고 있는 경우 자원을 많이 소모하고 비효율 적이다. 또한 벡터가 입력 텍스트의 의미를 내포하고 있지않으므로 두 문장이 의미적으로 유사하다고 해고 벡터가 유사하게 나타나지 않는다. 예를 들어 'i scream for ice cream'과 'ice cream for i scream'에 원-핫 인코딩이나 빈도 벡터화를 적용하면 둘 다 [1,1,1,1,1]벡터로 변환된다.

이러한 문제를 해결하기 위해 **워드 투 벡터(Word2Vec)** 같은 **워드 임베딩(Word Embedding)** 기법을 사용한다. 워드 임베딩은 단어의 고정된 길이의 실수 벡터로 표현하는 방법으로, 단어의 의미를 벡터 공간에서 다른 단어와의 상대적 위치로 표현해 단어 간의 관계를 추론한다. 그러나  워드 임베딩은 고정된 임베딩을 학습하기 때문에 다의어나 문맥 정보를 다루기 어렵다는 단점이 있다. 이 단점을 해결하기 위해 인공 시경망을 활용한 동적 임베딩(Dynamic Embedding)기법을 사용한다.
## * 언어 모델
**언어 모델(Language Model)** 이란 입력된 문장으로 각 문장을 생성할 수 있는 확률을 계산하는 모델이다. 이를 위해 주어진 문장을 바탕으로 문맥을 이해하고 문장 구성에 대한 예측을 수행한다.

주어진 문장 뒤에 나올 수 있는 문장은 매우 다양하기 때문에 완성된 문장 단위로 확률을 계산하는 것은 어렵다. 이러한 문제를 해결하기 위해 문장 전체를 예측하는 방법 대신 하나의 토큰 단위로 예측하는 방법이 자기 회귀 모델이다.

### 1. 자기회귀 언어 모델
자기회귀 언어 모델(Autoregressive Language Model)은 입력된 문장들의 조건부 확률을 이용해 다음에 올 단어를 예측하는 모델이다.

이 모델은 이전에 등장한 모든 토큰 정보를 고여하여, 문장의 문맥 정보를 파악해 다음 단어를 생성한다. 다음 단어는 이전 단어를 기반으로 이루어지며 이 과정이 반복된다. 이를 수식으로 표현하면 이러하다.

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/a2b5e67a-e49a-49c7-88fd-79c9055c611a)
> 출처:자연어처리와 컴퓨터비전 심층학습-윤대희,김동화 등 page:266
***

언어 모델에서 조건부 확률을 계산하기 위해 이전에 등장한 단어를 기반으로 다음 단어의 확률을 계산한다. 위 수식에 **조건부 확률의 연쇄법칙(Chain rule for conditional probability)** 을 적용하면 다음과 같다.
![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/2f742cfd-fd9c-4d7d-b0b4-4b98e2ca69d4)
> 출처:자연어처리와 컴퓨터비전 심층학습-윤대희,김동화 등 page:267
***

이 공식을 시각화 하면 다음과 같다.
![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/e45ed091-dd41-4415-9621-cfd712be4b18)
> 출처:자연어처리와 컴퓨터비전 심층학습-윤대희,김동화 등 page:267
***

자기 회귀 모델은 출력값이 모델의 입력값으로 사용되는 특징 때문에 자기회귀라는 이름이 붙었다. 즉 자기 회귀 모델은 이전에 등장한 모든 토큰의 정보를 활용해 입력된 문장의 문맥을 파악하고 다음 토큰을 예측한다.

### 2. 통계적 언어 모델
**통계적 언어 모델(Statistical Language Model)** 은 언어의 통계적 구조를 이용해 문장이나 단어를 생성하거나 분석한다. 시퀀스에 대한 확률 분포를 추정해 문장의 문맥을 파악해 다음에 등장할 단어의 확률을 예측한다.

일반적으로 통계적 언어 모델은 **마르코프 체인(Markov Chain)** 을 이용해 구현된다. 마르코프 체인은 이전 상태와 현재 상태 간의 전이 확률을 이용해 다음 상태를 예측한다. 

예를 들어 말뭉치에 'Hello'라는 문장이 1000번 등장하고 'Hello nice'라는 문장이 500번 'Hello friend'라는 단어가 100번 등장했다 가정하면 빈도의 조건무 확률은 이렇게 표현된다.
> P(nice|Hello)=500/1000, P(friend|Hello)=100/1000

이 방법은 단어의 순서와 빈도에만 기초해 문장의 확률을 예측하므로 문맥을 제대로 파악하지 못하면 불완전하거나 부적절한 결과를 생성한다. 또한 한 번도 나타나지 않은 단어나 문장에 대해선 확률을 예측하기 어렵다. 이렇게 관측한 적 없는 데이터를 예측하지 못하는 문제를 **데이터 희소성(Data Sparsity)** 문제라고 한다. 하지만 통계적 언어 모델은 대규모 자연어 데이터를 처리하는데 효과적이며, 딥러닝 등의 인공지능 기술이 발전하면서 더욱 강력한 모델을 구현할 수 있게 되었다.

## * N-gram
N-gram은 가장 기초적인 통계적 언어 모델이다. N-gram은 텍스트에서 연속된 N개의 단어 서퀀스를 하나의 단위로 취급하여 특정 단어 시퀀스가 등장할 확률을 추정한다.

이 모델은 입력 텍스트를 하나의 토큰 단위로 분석하지 않고 N개의 토큰을 묶어서 분석한다. 연속된 N개의 단어를 하나 취급한다. N이 1일 때는 유니그램, N이 2일 때는 바이그램, N이 3일 때는 트라이 그램이다.

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/8c4caf80-7db7-4786-978c-606f6f10899f)
> 출처:자연어처리와 컴퓨터비전 심층학습-윤대희,김동화 등 page:270

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/3d6f3c33-d992-4dcf-81bf-b511c44f6175)
> 출처:자연어처리와 컴퓨터비전 심층학습-윤대희,김동화 등 page:270
***

위 사진은 N-gram의 묶는 방식과 사용되는 조건부 확률이다.
## * TF-IDF
TF-IDF(Term Frequency-Inverse Document Frequency)는 텍스트 문서에서 특정 단어의 중요도를 계산하는 방법으로, 문서 내에서 단어의 중요도를 평가하는 데 사용되는 통계적인 가중치를 의미한다. 즉 문서 내 단어에 가중치를 부여하는 방법이다.(Bag of Words)

### 1. 단어 빈도(Term Frequency,TF)
TF는 문서 내에서 특정 단어의 빈도수를 나타내는 값이다. 예를 들어 3대의 문서에서 'you'라는 단어가 20번 등장 했다면 해당 단어의 TF값은 4가된다.

TF값이 높을수록 해당 단어가 특정 문서에서 중요하다고 생각할 수 있는데 단어 자체가 특정 문서에서 자주 사용되무로 전문용어나 관용어로 간주할 수 있다.

### 2. 문서 빈도(Document Frequency, DF)
DF란 한 단어가 얼마나 많은 문서에 나타나는지를 의미한다. 특정 단어가 많은 문서에 나타나면 문서 집합에서 단어가 나타나는 횟수를 계산한다.

만약 5개의 문서에서 'you'라는 단어가 4번이든 5번이든 6번이든 등장하기만 했다면 관계없이 DF값은 5가된다.

DF값이 높은 단서는 일반적으로 널리 사용되는 단어이며, 중요도가 낮을 수 있다. 반대로 DF 값이 낮다면 특정 단어가 적은 수의 문서에만 등장한다는 뜻이므로 중요도가 높을 수 있다.

### 3. 역문서 빈도(Inverse Document Frequency, IDF)
IDF란 전체 문서 수를 문서 빈도로 나눈 다음에 로그를 취한 값이다. 이는 문서 내에서 특정 단어가 얼마나 중요한지 나타낸다. 따라서 문서에서 특정 단어의 등장 횟수가 적으면 IDF는 커진다. 이는 중요도가 높다는 의미이다.

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/88fd3515-54b5-4eb1-9697-499b6802e984)
> 출처:자연어처리와 컴퓨터비전 심층학습-윤대희,김동화 등 page:270
***

IDF의 수식에 분모에 1을 더해주는 이유는 분모가 0이 되는 것을 방지하고자 더하는 것이다. 또한 로그를 취해주는 이유는 DF값이 너무 적을 때 값이 너무 커지므로 이것을 방지하고자 로그를 취하게 되었다.

### 4. TF-IDF
TF-IDF는 앞선 문서 빈도와 역문서 빈도를 곱한 값으로 사용한다.

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/8277037c-4e19-4f1a-82a6-65e57895a1d6)
> 출처:자연어처리와 컴퓨터비전 심층학습-윤대희,김동화 등 page:274

문서 내에 자주 등장하지만, 전체 문서 내에 해당 단어가 적게 등장한다면  TF-IDF값은 커진다. 따라서 전체  문서에서 자주 등장할 확률이 높은 관사나 관용어 등의 가중치는 낮아진다.

그러나 이런 빈도 기반 벡터화는 문장의 순서나 문맥을 고려하지 않는다. 그러므로 문장 생성과 같이 순서가 중요한 작업에는 부적합하다. 또한 벡터가 해당 문서 내의 중요도를 의미할 뿐, 벡터가 단어의 의미를 담고 있지 않다.

## * Word2Vec
Word2Vec은 2013년 구글에서 공개한 임베딩 모델로 단어 간의 유사성을 측정하기 위해 **분포 가설(distributional hypothesis)** 을 기반으로 개발됐다.

분포 가설은 같은 문맥에서 함께 자주 나타나는 단어들은 서로 유사한 의미를 가질 가능성이 높다는 가정이다. 분포 가설은 단어 간의 **동시 발생(co-occurrence)** 확률 분포를 이용해 단어 간의 유사성을 측정한다.

예를 들어 'I will go to Busan by car tomorrow.'와 'I will go to Busan by airplane tomorrow.'라는 두 문장에서 'car'와 'airplane'는 주변에 분포한 단어들이 똑같거나 유사하므로 비슷한 의미를 가질것 이라고 예상한다. 

### 1. 단어 벡터화
단어를 벡터화하는 방법은 크게 **희소 표현(sparse representation)**과 **밀집 표현(dense representation)** 으로 나눌 수 있다. 원-핫 인코딩, TF-IDF 등의 빈도 기반 방법이 희소 표현이고, Word2Vec은 밀집 표현이다.

ex)
희소표현
![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/e586e0f4-e87e-4175-bf9c-0097148de658)

밀집 표현
![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/d6d9675a-69bc-4264-b698-059080d2d013)
![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/39c00a85-dcc8-49a8-b31c-1f8fa05eb22f)
> 출처:자연어처리와 컴퓨터비전 심층학습-윤대희,김동화 등 page:278

Word2Vec과 같은 밀집 표현은 단어를 고정된 크기의 실수 벡터로 표현하기 때문에 단어 사전의 크기가 커져도 벡터가 커지진 않는다. 또한 벡터의 대부분이 0이 아닌 실수로 이루어져있어 공간 낭비가 희소 표현에 비해 적다.

이 Word2Vec은 밀집 표현을 위해 CBow와 Skip-gram을 사용한다. 

### 2. CBoW
**CBoW(Continuous Bag of Words)** 란 주변에 있는 단어를 가지고 중심에 있는 단어를 예측하는 방법이다. **중심 단어(Center Word)** 는 예측해야할 단어 이고, 예측에 사용되는 단어는 **주변단어(Context Word)** 이다.

중심 단어를 맞추기 위해 몇개의 주변 단어를 고려할지 범위를 정하는데, 이것이 윈도(Window)다.

학습을 위해 Window를 이동해 가며 학습하는데, 이러한 방법을 **슬라이딩 윈도(Sliding Window)** 라 한다. CBoW는 슬라이딩 윈도를 사용하여 한 번의 학습으로 여러 개의 중심 단어와 그에 대한 주변 단어를 학습한다.

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/7295b8f9-272c-41a9-9b5b-f4b68da6a02d)
![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/c8ed486a-91a7-4175-9509-efb9798b10be)
> 출처:자연어처리와 컴퓨터비전 심층학습-윤대희,김동화 등 page:280

이 사진들은 학습 데이터와 학습 과정을 표현한 것이다.

CBoW 모델은 각 입력 단어를 원-핫 인코딩한 벡터값으로 입력 받는다. 입력 문장 안의 모든 단어의 임베딩 벡터를 평균 내어 중심 단어의 입베딩 벡터를 예측한다.

입력 단어는 원-학 벡터로 표현되어 투사층(Projection Layer)에 입력된다. 투사층은 원-학 벡터의 인덱스에  해당하는 임베딩 벡터를 반환하는 순람표 구조이다.

투사층을 통과하면 각 단어는 어떠한 크기의 입베딩 벡터로 변환된다. 세 단어의 임베딩 벡터가 입력되면 그 벡터의 평균 벡터를 가중치와 곱해서 나온 벡터로 중심 단어를 예측한다.

### 3. Skip-gram
**Skip-gram** 은 CBoW와 반대로 중심 단어를 입력받아 주변 단어를 예측하는 모델이다. 따라서 Skip-gram은 중심 단어를 기준으로 양쪽으로 윈도 크기 만큼의 단어 들을 주변 단어로 삼아 훈련 데이터 세트를 만든다.

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/ebde7d39-979e-4709-9119-30992e10f217)
![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/7a1d2e70-9985-4f59-9457-a2e52ba1358b)
> 출처:자연어처리와 컴퓨터비전 심층학습-윤대희,김동화 등 page:282
***

위 사진은 Skip-gram의 학습 데이터와 학습 과정의 예시이다. 

Skip-gram은 CBoW와 다르게 윈도 하나에서 중심 단어와 주변 단어를 하나의 쌍으로 학습하여 여러 학습 데이터가 만들어져 일반적으로 CBoW보다 성능이 좋다.

Skip-gram도 마찬가지로 입력 단어의 임베딩과 가중치를 곱하여 얻은 벡터로 주변 단어를 예측한다.

Word2Vec은 소프ㅌ트맥스 연산을 모든 단어를 대상으로 수행한다. 따라서 말뭉치의 크기가 커지면 필연적으로 단어의 사전도 커지므로 Word2Vec의 학습속도가 느려진다. 이를 해결하기 위해 계층적 소프트맥스와 네거티브 샘플릭 기법을 적용해 학습속도를 빠르게한다.

### 4. 계층적 소프트 맥스(Hierachical Softmax)
**계층적 소프트 맥스(Hierachical Softmax)** 는 출력층으 이진 트리(Binary tree)구조로 표현해 연산을 수행한다. 이때 자주 등장하는 단어일수록 트리의 상위 노드에 위치하고, 드물게 등장하는 단어일수록 하위 노드에 위치한다. 이러한 방식으로 확률을 계산하면 일반적인 소프트맥스 연산에 비해 빠른 속도를 보인다.

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/ae727c37-d190-41a7-b348-b9571b2c053a)
> 출처:자연어처리와 컴퓨터비전 심층학습-윤대희,김동화 등 page:283
***

각 노드는 학습이 가능한 벡터를 가지며, 입력값은 해당 노드의 벡터와 내적값을 계산한 후 시그모이드 함수를 통해 확률을 계산한다.

### 5. 네거티브 샘플링(Negative Sampling)
**네거티브 샘플링(Negative Sampling)** 은 Word2Vec 모델에서 사용되는 확률적인 샘플링 기법으로 전체 단어 집합에서 일부 단어를 샘플링하여 오답 단어로 사용한다.

학습 윈도에서 등장하지 않는 단어를 n개 추출하여 정답 단어오 함께 소프트맥스 연산을 수행한다. 이를 통해 전체 단어의 확률을 계산할 필요 없이 모델을 효율적으로 학습할 수 있다.

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/a7f56301-5461-4345-85b0-69349d66f432)
> 출처:자연어처리와 컴퓨터비전 심층학습-윤대희,김동화 등 page:285
***

이 그림을 보면 '재미있는'이라는 중심 단어를 통해 세 쌍의 학습 데이터를 추출한다. 네거티브 샘플링 Word2Vec  모델은 실제 데이터에서 추출된 단어 쌍은 1로, 네거티브 샘플링을 통해 추출된 가짜 단어 쌍은 0으로 레이블링한다. 즉, 다중 분류에서 이진 분류로 학습 목적이 바뀐다.

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/8ccf63e9-09ed-4340-82cf-f7a7f03885d8)
> 출처:자연어처리와 컴퓨터비전 심층학습-윤대희,김동화 등 page:285
***

위 사진은 네거티브 샘플링 Word2Vec과 그냥 Word2Vec의 차이이다.

[추천 참고 자료](https://wikidocs.net/22660)
