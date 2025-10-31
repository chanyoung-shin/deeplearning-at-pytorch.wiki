# Seq2seq
The s2s model is a deep learning model that outputs one data array (sequence) as another data array, and uses something called an Encoder and a Decoder.

An encoder receives an array of data and converts it into a collection of numbers. The decoder then converts this collection of numbers back into another data array. For example, the encoder receives the English data array "Hello World!" and converts it into a collection of numbers. The decoder then converts the collection of numbers into the Korean data array "안녕 세계!"

<img width="312" height="162" alt="image" src="https://github.com/user-attachments/assets/105630ce-706a-4f20-968d-eecdf6cff204" />
[source](https://yjjo.tistory.com/35)
(model architecture image)

However, this model has a drawback: if the input sequence becomes too long, it becomes difficult to capture all the information.

#attention mechanism
The attention mechanism was designed to solve this problem, which brings more information about the important parts of the input sequence.

## process
<img width="1035" height="453" alt="image" src="https://github.com/user-attachments/assets/23a850ec-a685-4416-90e3-0cbe713c59cf" />

First, the hidden state(h1,h2, h3) for each word is saved in the encoder of the existing seq2seq.

And then calculate the attention score (how related they are) of them and the output value (hidden state) of the decoder.)(h1*h4, h2*h4, h3*h4, * is dot product)

Then, the softmax value between each attention score is calculated.

The reason for going through the softmax process is to convert the attention score into a probability distribution so that the values ​​do not jump around too much and to enable stable learning.

Next, each attenuation score is multiplied by the hidden state of the existing input sequence. ex(softmax(h1*h4)*h1)

All vectors created in this way are added together to create a context vector, and this context vector is used when outputting h5. This process can be repeated until the end of the sentence.

##Types of attention mechanisms

## Storong to Gradient Vanishing

In the original seq2seq, the loss generated from h6 must go through a long path of h6->h5->h4->h3->h2->h1 to be transferred to h1. However, in the attention mechanism, a short path is created between h6 and h1 (h1 is included in the calculation formula for deriving h6), and through this, the loss is transferred to h1 almost directly.
