# 1.mAP(mean Average Precision)
 먼저 YOLO같은 객체인식 모델을 알아보기 전에 객체인식 모델의 성능평가 기준이 되는 mAP에 대해서 알아야한다.
## Precision, Recall
 Precision:실제 양성 데이터에서 모델이 맞춘 데이터의 비율이다.  
 Recall:모델이 양성이라고 예측한 것중에서 실제로 양성인 비율이다.
![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/c90a4591-ddd0-415f-bb36-74a0cb5b5527)  
> 사진 출처:[link](https://ko.wikipedia.org/wiki/%EC%A0%95%EB%B0%80%EB%8F%84%EC%99%80_%EC%9E%AC%ED%98%84%EC%9C%A8)  

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/6df02db4-0516-4ebe-bfeb-d4a12e7efe74)  
 tp:True Positive fp:False Positive  fn:False Negative TN:True Negative  

## IoU(Intersection over Union)
 객체인식 모델은 IoU를 이용하여 TP를 판단한다. IoU는 전체 영역중에 겹치는 영역이다.
![wikipedia](https://upload.wikimedia.org/wikipedia/commons/thumb/2/2d/Intersection_over_Union_-_object_detection_bounding_boxes.jpg/450px-Intersection_over_Union_-_object_detection_bounding_boxes.jpg)  
![wikipedia](https://upload.wikimedia.org/wikipedia/commons/thumb/c/c7/Intersection_over_Union_-_visual_equation.png/450px-Intersection_over_Union_-_visual_equation.png)  
사진을 누르면 원본링크로 들어간다.

## Precision-Recall Curve(PR Curve)
PR Curve는 confidence level(신뢰도,여기선 IoU가 된다.)값의 변화에 대한 Precision과 recall을 나타낸것이다.  
![cloud factory](https://wiki.cloudfactory.com/media/pages/docs/mp-wiki/metrics/precision-recall-curve-and-auc-pr/6a33324886-1684131968/precision-recall-score-example.webp)  
이 PR Curve의 영역이 바로 AP이다. 클래스마다의 AP를 구하고 이것의 평균이 바로 mAP이다.

# 2.YOLOv1
## abstract
기존의 객체인식 알고리즘과는 다르게 한번의 입력만으로 전체이미지에서 객체의 바운딩 박스와 인식된 객체의 클래스를 예측하는 알고리즘이다. 따라서 처리속도가 매우 빠르다. 기본 모델은 초당 45번 이미지를 실시간으로 처리하고 더 작은 Fast YOLO는 초당 155 프레임의 속도로 처리한다.

## 입출력 과정
1.먼저 입력 이미지를 448x448의 형태로 고정하고 입력 이미지를 NxN의 grid cell로 나눔(논문에서 7x7)   

2.grid cell은 먼저 grid cell의 안에 object의 중심 있을 확률을 예측한다. 또한 각 grid cell은 B개의 bounding box를 예측한다.(x,y,w,h,confidence 그리드셀의 좌표를 0과 1사이로 normalization-정규화 했을 때 bounding box의 중심좌표 x , w h는 normalization 한 전체이미지 대비 너비와 높이) bounding box안에는 confidence라는 것이 있는데. 이것은 P(object)(그리드셀 안에 객체의 중심이 있을 확률)(와 IOU(실제 데이터와 예측 데이터 간)를 곱한 이다. 학습시 각 셀마다 생성된 bounding박스에서 confidence가 가장 큰 bounding box를 이용한다.  

3. 각 grid cell의 class 확률을 예측한다. 즉P(class∣object)를 계산한다. 테스트 시에는 이것과 P(object)와 IOU(실제 데이터와 예측 데이터 간)를 곱하여 confidence score을 구한다고 한다. 테스트에서 이것까지 곱하는 이유 객체의 존재, 위치의 정확성, 그리고 클래스의 정확성을 모두 고려한 종합적인 예측 성능을 구하기 위함이다.  

4.최종 출력은 NxNx(Bx5+C)가 된다. B는 grid cell당 예측한 bounding box의 갯수 이고 5는 x,y,w,h와 confidece C는 각 클래스별 확률을 의미한다. 즉 논문처럼 7x7의 그리드 셀로 나누고 각 셀마다 2개의 바운딩 박스를 생성하고 20개의 클래스가 있다면 출력은 7x7x30의 텐서가 된다.  

### YOLO Non-Max Suppression
YOLO는 여러 개의 바운딩 박스를 생성하기 때문에 바운딩 박스를 걸러주는 작업이 필요하다. 이 작업을 Non-Max Suppression(NMS)라 하며 다음과 같다.   
1.Cell 마다 confidence값이 C<0.6(0.6 미만)인 bounding box는 버린다.  
2.남아있는 C중 가장 큰것을 선택한다. 이후 이 것과 다른 박스의 IOU>0.5인 겹치는 박스는 버린다.  
3.이 과정을 반복한다.  

## yolo architecture
![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/c8eb8d3d-4a7d-4dd6-acf1-6387b2b25498)  
YOLO의 아키텍쳐는 24개의 convolution layer와 2개의 full connected layer로 이루어져 있다. 1x1 convolution layer을 사용하여 연산량을 줄였다. 또한 학습은 두 가지의 과정으로 나뉜다. 먼저 imageNet을 사용하여 분류 작업에 집중하여 (20개의 convolution layer와 뒤따르는 full connected layer) 사전 학습시켰다. 이 pretrain model에 4개의 convolution layer와 2개의 full connected layer을 덧붙여 성능을 향상 시켰다. 그리고 탐지성능을 높이기 위헤 224x224에서 448x448의 해상도를 높였다고 한다.

## loss function
![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/432e61b3-3d3a-4239-93dd-b4bd223e5fa4)  
> [ yolo paper](https://arxiv.org/pdf/1506.02640)  
YOLO의 손실함수는 3가지 부분으로 나뉜다.

### Regression Loss
![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/70debaa3-c732-44b1-a386-42415459ad3c)  
Regression Loss는 바운딩 박스의 x,y,w,h에 대한 loss이다. 실제 좌표 또는 너비와 비슷하면 비슷할수록 값이 작다. 그러나 이 식으로 보연 w와 h부분에 루트가 씌워져 있다. 이 루트를 취 것은 object의 크기의 절대적인 값이 큰 경우 절대적인 오류도 커지기 때문에 손실에 왜곡에 생기는 것을 줄이기 위해 루트를 취한 것이다. 
![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/c045d021-48bc-40da-bf8d-a5ea0ad7417b)  
이것은 i번째의 셀에서 j번 째의 바운딩 박스의 responsible을 나타낸다. 즉 안에 객체가 있다고 판단되면 1 아니면 0의 값을 가진다.  
![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/ebd6c2d5-7dc5-4d03-90a0-3f0c72fa0114)-이것은 bounding box의 Loss를 늘리기 위한 것으로 기본값은 5이다.



### Confidence Loss
 Confidence Loss는 모델이 객체를 더 정확하게 검출할 수 있게한다. 이 것은 상에서 물체가 감지될 때하고 감지되지 않을 때로 나눠진다.  
![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/ad3bd0ce-6340-43e1-b470-0e476db5bf56)  
> [ yolo paper](https://arxiv.org/pdf/1506.02640)  

상자 안에 객체가 있다고 판단했을 때의 손실 함수 부분이다.  
![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/761bc6f1-01c6-446d-b9a9-77ecf3f25497) 이것은 i번째 셀의 j번째 ground truth confidence score이다.  앞의 Ci는 모델이 예측한 confidence score다.  

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/680530f4-64d3-4c10-8981-2c1e01371f51)
상자 안에 객체가 없다고 판단했을 때의 손실 함수 부분 이다.  
![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/7845767b-ff83-47e9-87f4-0fcc16679f15) 이것은 i번째의 셀에서 j번 째의 바운딩 박스의 not responsible을 나타낸다. 즉 안에 객체가 없다고 판단되면 1 아니면 0의 값을 가진다.  
![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/5f449bae-5419-428f-997d-aa3bde9dcad6) non-object loss에는 가중치 0.5를 곱해준다.

## Classification Loss
![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/61fdcf79-2b88-4f7d-bdbc-846ae34e93d8)  
클래스 별 확률 값에 대한 오차 제곱이다.

## 5와 0,5를 곱해주는 이유
우선 YOLO의 loss는 Regression Loss과 Confidence Loss가 합쳐진 형태다. 많은 grid cell이 객체를 포함하지 않을 때 Confidence score가 0으로 수렴하게 된다. 그러면 이것이 cell의 gradient를 지배하게 되어 오류가 발생하여 모델이 불안정해져 학습시 최적점에 제대로 도달하지 못하게 된다. 이를 해결하기 위해 bounding box에 대한 Loss를 늘리고 객체를 포함하지 않는 grid cell의 confidence score loss를 줄였다고 한다.



