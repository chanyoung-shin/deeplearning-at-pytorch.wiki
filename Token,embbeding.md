# 토큰화
 컴퓨터가 인간의 언어를 이해하고 해석 및 생성하기 위한 기술인 자연어처리를 하기 위해 말뭉치를 토큰으로 나눠야한다. 여기서 말뭉치는 자연어 모델을 훈련하고 평가하는데 사용되는 대규모의 자연어이다.

 토큰화는 자연어를 컴퓨터가 이해할 수 있게 나누는 과정이다. 토큰화는 컴퓨터가 텍스트를 보다 효율적으로 분석하고 처리할 수 있도록하는 중요한 단계이다. 이 토큰화를 위해 토크나이저를 사용한다. 토크나이저는 텍스트 문자열을 토큰으로 나누는 알고리즘이다.

## 단어 및 글자 토큰화
### 단어 토큰화
**단어 토큰화(Word Tokenization)**는 텍스트의 단위인 단어로 분리하는 작업이다. 모든 언어에 띄어쓰기가 있는건 아니지만 대부분의 언어는 띄어쓰기를 이용해 문장을 의미 있는 단위로 분리하여 표현한다. 단어 토큰화는 split()메서드를 이용하면 쉽게 토큰화 가능하다.

```python
sentence="i am a bold"
tokenized=sentence.split()
print(tokenized)
```
![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/47a24699-4366-4810-bf86-99bd896c2620)

그러나 단어 토큰화는 한국어 접사, 문장 부호, 오타 혹은 띄어쓰기 오류 등에 취약하다는 단점이 있다.

## 글자 토큰화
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

## 형태소 토큰화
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

# 임베딩
컴퓨터는 텍스트 자체를 이해할 수 있다. 따라서 텍스트를 숫자로 변환하는 텍스트 **벡터화(Text vectorization)** 과정이 필요하다. 이것이 임베딩이다.

기초적인 텍스트 벡터화로는 **원-핫 인코딩(One-Hot Encoding), 빈도 벡터화(Count Vectorization)** 등이 있다.
