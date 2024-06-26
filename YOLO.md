# mAP(mean Average Precision)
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

# YOLOv1
## abstract
기존의 객체인식 알고리즘과는 다르게 한번의 입력만으로 전체이미지에서 객체의 바운딩 박스와 인식된 객체의 클래스를 예측하는 알고리즘이다. 따라서 처리속도가 매우 빠르다. 기본 모델은 초당 45번 이미지를 실시간으로 처리하고 더 작은 Fast YOLO는 초당 155 프레임의 속도로 처리한다.

## 과정
1.먼저 입력 이미지를 448*448의 형태로 고정하고 입력 이미지를 N*N의 grid cell로 나눔(논문에서 7*7)   
2.grid cell은 먼저 grid cell 안에 object가 있을 확률을 예측한다. 또한 각 grid cell은 B개의 bounding box를 예측한다.(x,y,w,h,confidence x y는 중심좌표,w h는 너비와 높이) bounding box안에는 confidence라는 것이 있는데. confidence는 Object가 있을 확률과 실제 데이터와 예측된 바운딩박스의 IOU를 곱한것이다. 이것은 손실함수에서 사용한다. 학습이 아닐 시에는 P(object)×max(P(class∣object))로 계산한다.  
3. 각 grid cell의 class 확률을 예측한다.
