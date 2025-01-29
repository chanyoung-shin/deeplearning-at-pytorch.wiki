# Tokenization
Tokenization is the process of splitting a corpus into tokens for natural language processing (NLP), allowing computers to better understand, interpret, and generate human language. A **corpus** refers to a large collection of text used to train and evaluate language models.

Tokenization is a crucial step in NLP because it enables more efficient analysis and processing of text data. **Tokenizers** are algorithms that split a text string into tokens.

---

## 1. Word and Character Tokenization

### 1. Word Tokenization
**Word tokenization** is the process of splitting text into individual words. Although not all languages use whitespace, most do, so splitting on whitespace is common and straightforward. For instance, in Python, you can use the `split()` method:

```python
sentence = "i am a bold"
tokenized = sentence.split()
print(tokenized)
```
![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/47a24699-4366-4810-bf86-99bd896c2620)

However, word tokenization has the drawback of being vulnerable to Korean affixes, punctuation, typos, or spacing errors.

### 2. Character Tokenization

Character tokenization is a method of dividing sentences not only by spaces but also at the character level, which has the advantage of allowing the construction of a relatively small vocabulary. Using a small vocabulary allows for resource savings during training and enables more frequent learning of each word when training on the entire corpus.
python
sentence="i am a bold"
tokenized=list(sentence)
print(tokenized)

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/82ceac24-00ab-4490-aa92-ff856ac1b3c7)
***

In English, text can be split relatively easily into individual alphabet characters. However, in Korean, each character (e.g., "한") is composed of multiple jamo (consonants and vowels), so tokenization often needs to occur at the jamo level. Python libraries that support jamo functions can handle this conversion.

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/12129702-2834-4d50-8b96-d86706783dda)
> Source: *Deep Learning for Natural Language Processing and Computer Vision*, by Yoon Dae-hee, Kim Dong-hwa, et al., p.235

Tokenizing at the character (or jamo) level can produce a smaller vocabulary compared to word-level tokenization. Additionally, this approach can capture linguistic features such as affixes or punctuation that might be overlooked in word-level tokenization. However, individual tokens (jamo or single characters) carry no inherent meaning, so the model must learn how to combine them to interpret context. Furthermore, tasks like text generation or named entity recognition become more complex when dealing with many homonyms or polysemes. Longer input sequences can also increase computational overhead.

---

## 2. Morphological Tokenization
**Morphological tokenization** splits text into morphemes, the smallest meaningful units of language, taking grammar and structure into account. This method is crucial in agglutinative languages like Korean, where words often combine roots, affixes, and particles into a single token that whitespace alone cannot adequately segment.

Several libraries support morphological tokenization, including **KoNLPy**, **NLTK**, and **spaCy**.

### KoNLPy
[KoNLPy](https://konlpy.org/) is a Python library specifically for Korean NLP. It can extract nouns, perform morphological analysis, and provide part-of-speech (POS) tagging.

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/45d5a7ee-ac79-49f8-ae8c-269023ee531c)
![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/3a95fe5b-bcaf-4a04-bbd8-9d12bfa05b58)
> Source: *Deep Learning for Natural Language Processing and Computer Vision*, by Yoon Dae-hee, Kim Dong-hwa, et al., pp.238–239

The images above show KoNLPy usage to extract nouns, phrases, morphemes, and to perform POS tagging.

### NLTK
[NLTK](https://www.nltk.org/) (Natural Language Toolkit) is a Python library for various NLP tasks, including tokenization, morphological analysis, parsing, named entity recognition, and sentiment analysis. Among its many features, it provides the **Punkt** tokenizer and the **Averaged Perceptron Tagger** for English POS tagging.

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/5e8531f5-f30b-4a41-95ae-dff7cb51df3c)
> Source: *Deep Learning for Natural Language Processing and Computer Vision*, by Yoon Dae-hee, Kim Dong-hwa, et al., p.243

The figure above shows how to install the `punkt` and `averaged_perceptron_tagger` models in NLTK.

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/8acf6b82-4979-490c-a403-4e8e08f5723b)
> Source: *Deep Learning for Natural Language Processing and Computer Vision*, by Yoon Dae-hee, Kim Dong-hwa, et al., p.243

This demonstrates code that separates words by whitespace, handles punctuation, and splits text into sentences based on punctuation marks like periods (`.`), exclamation points (`!`), and question marks (`?`).

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/f6c2eea3-41c0-477c-a189-4595de7f9f9e)
> Source: *Deep Learning for Natural Language Processing and Computer Vision*, by Yoon Dae-hee, Kim Dong-hwa, et al., p.244

Here, NLTK is used to perform POS tagging on the extracted tokens.

### spaCy
[spaCy](https://spacy.io/) is an open-source library built in Cython for high-performance NLP. Like NLTK, it includes features such as tokenization, POS tagging, and named entity recognition. However, spaCy uses machine learning-based approaches that aim for higher speed and accuracy, generally requiring larger resources than the standard NLTK models.

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/3330a643-3499-462d-9378-90fda7ec1ffb)
> Source: *Deep Learning for Natural Language Processing and Computer Vision*, by Yoon Dae-hee, Kim Dong-hwa, et al., p.246

The figure above shows spaCy's POS tagging in action.

Such tokenization processes are crucial for enabling computers to understand human language. They are often imperfect in the face of irregular spacing, spelling errors, slang, or domain-specific abbreviations. Nonetheless, morphological analysis and POS tagging are essential in NLP because they enable the identification of word meanings and the structural relationships within sentences.

---

# Embedding
Computers do not understand raw text, so **text vectorization** is necessary to convert text into numerical formats. This process is referred to as **embedding**.

Basic methods of text vectorization include **One-Hot Encoding** and **Count Vectorization**, but these approaches do not capture semantic relationships. More advanced methods, such as **Word2Vec**, learn dense embeddings that can encode word meanings and relationships.

---

## * One-Hot Encoding
One-hot encoding assigns a unique index to each word in the corpus. Each word is represented as a vector of length equal to the total vocabulary size, where the vector contains all zeros except for a single one at the position corresponding to the word.

Example:

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/af7a95a3-d350-41d7-a9ea-f1ea84c40537)
![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/1ba6de38-52fc-48b3-bafc-c90c58db4212)
> Source: *Deep Learning for Natural Language Processing and Computer Vision*, by Yoon Dae-hee, Kim Dong-hwa, et al., pp.264–265

One-hot encoding is simple to implement and transform text into vectors. However, it requires a vector the size of the entire vocabulary for each word, which becomes inefficient with a large vocabulary. Additionally, these vectors do not capture semantic information—two sentences with similar meaning may have identical one-hot vectors without reflecting their semantic similarity. For example, both "i scream for ice cream" and "ice cream for i scream" become `[1,1,1,1,1]` using naive one-hot or count-based representations.

To address this, **Word2Vec** and other **word embedding** techniques learn fixed-length dense vectors that encode semantic relationships in a vector space. Word2Vec representations are static, meaning they assign a single embedding per word regardless of context. To better handle polysemy and contextual usage, **dynamic embedding** methods based on neural networks are employed (e.g., ELMo, BERT, GPT, etc.).

---

## * Language Model
A **language model** computes the probability of a sentence (or sequence of words) by predicting how likely a particular token or series of tokens is to appear given the preceding context. This involves learning the underlying structure and semantics of the language.

It is challenging to calculate probabilities for complete sentences due to their complexity and variability. Instead, models typically break this down into predicting the next token given all previous tokens—an approach referred to as an **autoregressive** model.

### 1. Autoregressive Language Model
An **autoregressive language model** uses conditional probabilities based on all previously observed tokens to predict the next token in a sequence. The model processes the input sequence token by token, continuously updating its understanding of the context.

Mathematically, it can be expressed as:

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/a2b5e67a-e49a-49c7-88fd-79c9055c611a)
> Source: *Deep Learning for Natural Language Processing and Computer Vision*, by Yoon Dae-hee, Kim Dong-hwa, et al., p.266

Using the **chain rule for conditional probability**, this becomes:

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/2f742cfd-fd9c-4d7d-b0b4-4b98e2ca69d4)
> Source: *Deep Learning for Natural Language Processing and Computer Vision*, by Yoon Dae-hee, Kim Dong-hwa, et al., p.267

Visually:

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/e45ed091-dd41-4415-9621-cfd712be4b18)
> Source: *Deep Learning for Natural Language Processing and Computer Vision*, by Yoon Dae-hee, Kim Dong-hwa, et al., p.267

These models are called autoregressive because the output at each step is fed back into the model as input for predicting the next token, repeatedly incorporating the newly generated token into the context.

### 2. Statistical Language Model
A **statistical language model** uses statistical patterns from large corpora to estimate the probability of sequences of words or sentences. Often, this is implemented using a **Markov chain**, where the probability of moving to the next state (token) depends on the current state (and sometimes a limited number of previous states).

For example, if the word "Hello" appears 1,000 times in the corpus, and out of those, the bigram "Hello nice" appears 500 times and "Hello friend" appears 100 times, then:

> P(nice | Hello) = 500/1000  
> P(friend | Hello) = 100/1000

However, such models rely heavily on observed frequencies in the data and cannot effectively handle unseen or rare events (the **data sparsity** problem). Despite these limitations, statistical language models can be effective for large-scale natural language data and form the basis for more advanced approaches.

---

## * N-gram
An **N-gram** is one of the simplest statistical language models. It treats sequences of N consecutive words (or tokens) as a single unit and estimates the probability of encountering these sequences in the text.

Instead of analyzing one token at a time, the model groups tokens into N-length sequences. For instance:
- **Unigram**: N = 1  
- **Bigram**: N = 2  
- **Trigram**: N = 3

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/8c4caf80-7db7-4786-978c-606f6f10899f)
> Source: *Deep Learning for Natural Language Processing and Computer Vision*, by Yoon Dae-hee, Kim Dong-hwa, et al., p.270

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/3d6f3c33-d992-4dcf-81bf-b511c44f6175)
> Source: *Deep Learning for Natural Language Processing and Computer Vision*, by Yoon Dae-hee, Kim Dong-hwa, et al., p.270

The images above illustrate how N-grams are formed and how conditional probabilities are used.

---

## * TF-IDF
**TF-IDF (Term Frequency–Inverse Document Frequency)** is a statistical measure used to evaluate how important a word is to a document within a collection (or corpus). Essentially, it is a way of assigning weights to words, commonly referred to as a **Bag of Words** approach.

### 1. Term Frequency (TF)
**Term Frequency (TF)** is the frequency of a particular word in a single document. If the word "you" appears 20 times in a single document of 5,000 words, its TF might be calculated simply as 20. (Sometimes, it is normalized by the total number of words in the document.)

A high TF suggests that the term is important or specialized in that document, possibly indicating domain-specific terminology or phrases.

### 2. Document Frequency (DF)
**Document Frequency (DF)** measures how many documents in the entire corpus contain the word, regardless of how many times it appears in each document.

If 5 documents contain the word "you" at least once (whether 1 time or 100 times), the DF for "you" across the corpus is 5.

A high DF indicates a word is widely used across documents and may be less “important” in terms of distinguishing one document from another. A low DF indicates a word appears in fewer documents, thus it might be more significant for those documents.

### 3. Inverse Document Frequency (IDF)
**Inverse Document Frequency (IDF)** is calculated by dividing the total number of documents by the DF (often adding 1 to avoid division by zero) and then taking the logarithm:

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/88fd3515-54b5-4eb1-9697-499b6802e984)
> Source: *Deep Learning for Natural Language Processing and Computer Vision*, by Yoon Dae-hee, Kim Dong-hwa, et al., p.270

Adding 1 to the denominator prevents undefined values, and the logarithm avoids giving extremely high weights to very rare words.

### 4. TF-IDF
**TF-IDF** is computed by multiplying **TF** by **IDF**:

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/8277037c-4e19-4f1a-82a6-65e57895a1d6)
> Source: *Deep Learning for Natural Language Processing and Computer Vision*, by Yoon Dae-hee, Kim Dong-hwa, et al., p.274

If a word appears often in a particular document but rarely in the rest of the corpus, its TF-IDF score will be high, reflecting its importance in that document.

However, TF-IDF ignores word order and context. Thus, it is unsuited for tasks that rely heavily on sequence information, such as text generation. Furthermore, the TF-IDF vector primarily indicates importance rather than semantic content.

---

## * Word2Vec
**Word2Vec**, introduced by Google in 2013, is an embedding model that measures word similarity based on the **distributional hypothesis**—words occurring in similar contexts tend to have similar meanings. In practice, Word2Vec learns word embeddings using co-occurrence patterns in large corpora.

Consider the sentences:  
- "I will go to Busan by car tomorrow."  
- "I will go to Busan by airplane tomorrow."  

Since "car" and "airplane" appear in similar contexts, Word2Vec infers these words share related meanings.

### 1. Sparse vs. Dense Representations
There are two main approaches to vectorizing words:
- **Sparse representation** (e.g., one-hot encoding, TF-IDF)  
- **Dense representation** (e.g., Word2Vec embeddings)

**Sparse representations** become large quickly (equal to the size of the vocabulary) and mostly contain zeros.

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/e586e0f4-e87e-4175-bf9c-0097148de658)

**Dense representations**, as learned by Word2Vec, maintain a smaller fixed dimension (e.g., 100, 200, or 300) with real numbers. These embeddings can capture semantic relationships between words.

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/d6d9675a-69bc-4264-b698-059080d2d013)
![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/39c00a85-dcc8-49a8-b31c-1f8fa05eb22f)
> Source: *Deep Learning for Natural Language Processing and Computer Vision*, by Yoon Dae-hee, Kim Dong-hwa, et al., p.278

Word2Vec uses two main architectures to learn dense embeddings: **CBOW** and **Skip-gram**.

### 2. CBOW (Continuous Bag of Words)
**CBOW** predicts a **center word** using the **context words** around it. The size of the context window (e.g., 2 tokens to the left and right of the center word) is specified beforehand. The model effectively averages (or sums) the embeddings of the context words to predict the center word.

During training, the window “slides” over each sentence in the corpus to create multiple training instances—a process called **sliding window**.

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/7295b8f9-272c-41a9-9b5b-f4b68da6a02d)
![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/c8ed486a-91a7-4175-9509-efb9798b10be)
> Source: *Deep Learning for Natural Language Processing and Computer Vision*, by Yoon Dae-hee, Kim Dong-hwa, et al., p.280

Each input word is typically represented via a one-hot vector, which is transformed into an embedding via a lookup in the projection layer. After combining the context embeddings, the model predicts the embedding of the center word.

### 3. Skip-gram
**Skip-gram** is the inverse of CBOW: it takes a center word and predicts the context words. For a window size \( k \), Skip-gram creates up to \( 2k \) training examples for each center word (the center word paired with each surrounding word). Generally, Skip-gram outperforms CBOW but can be slower because it produces more training examples.

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/ebde7d39-979e-4709-9119-30992e10f217)
![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/7a1d2e70-9985-4f59-9457-a2e52ba1358b)
> Source: *Deep Learning for Natural Language Processing and Computer Vision*, by Yoon Dae-hee, Kim Dong-hwa, et al., p.282

Skip-gram also leverages a projection layer to learn embeddings, but uses the center word to predict each context word.

Word2Vec naively uses a softmax output across the entire vocabulary, which becomes expensive for large corpora (and large vocabularies). Two techniques, **Hierarchical Softmax** and **Negative Sampling**, speed up training.

### 4. Hierarchical Softmax
With **Hierarchical Softmax**, the output layer is represented as a binary tree. Frequent words appear near the top of the tree, and rare words deeper down. At each node, a sigmoid function is used to compute probabilities, reducing the computational cost compared to a full softmax over all words at once.

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/ae727c37-d190-41a7-b348-b9571b2c053a)
> Source: *Deep Learning for Natural Language Processing and Computer Vision*, by Yoon Dae-hee, Kim Dong-hwa, et al., p.283

Each node in the tree holds a trainable vector. When predicting a word, the model traverses the path from root to leaf, calculating probabilities along the way.

### 5. Negative Sampling
**Negative Sampling** is a probabilistic method that randomly selects a small number of words (negative examples) from the vocabulary that do not appear in the context window of the center word. This approach reframes the problem as a binary classification (the real word vs. sampled “negative” words), drastically reducing computation compared to a full softmax.

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/a7f56301-5461-4345-85b0-69349d66f432)
> Source: *Deep Learning for Natural Language Processing and Computer Vision*, by Yoon Dae-hee, Kim Dong-hwa, et al., p.285

In the example above, the center word “재미있는” (“interesting”) produces three positive training pairs with actual context words. Negative Sampling then chooses several “fake” words as negative examples, labeling them with 0 while the real pairs get a label of 1.

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/8ccf63e9-09ed-4340-82cf-f7a7f03885d8)
> Source: *Deep Learning for Natural Language Processing and Computer Vision*, by Yoon Dae-hee, Kim Dong-hwa, et al., p.285

The figure contrasts the original full softmax Word2Vec with the Negative Sampling version.  

For further reading, see the [recommended reference](https://wikidocs.net/22660).
