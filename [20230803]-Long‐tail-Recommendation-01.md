[ Empowering Long-tail Item Recommendation through Cross Decoupling Network (CDN) ]
- KDD 2023, Google brain team
- 무엇을 decoupling 하는 것일까?

# Problem settings

- 목표 : Long-tail distributions에 속하는 items에 대한 사용자 참여를 예측하는 것. Items는 예를들어 videos, apps 등이 될 수 있음.
- Formulating the problem
    - Given a set of users $\mathcal{U}=\{1,2,...,m\}$, a set of items $\mathcal{I}=\{1,2,...,n\}$ and their content information(e.g. item tags, categories).
    - Let $\hat{d}(u,i)$ be the user $u$’s feedback (e.g. click, install) towards item $i$ in the training set
        - $\hat{d}(u,i)=1$ (considered a positive) when $u$ provides a click/install to item $i$, otherwise it is 0 (considered a negative).
    - Let $d(u,i)$ be the user feedback towards item in the test set. 우리가 예측하기를 원하는 것.
    - The frequency of the user’s positive feedback towards item $i$ : $\Sigma_{u\in\mathcal{U}}\hat{d}(u,i)$, which follows a highly skewed long-tail distribution across items.
        - A few head items receive most of the users’ feedback, while most items receive little user feedback (tail items).
        - 이러한 불균형은 imbalance factor IF으로 표현 가능 (click을 제일 많이 받은 item, 가장 적게 받은 item의 비율로 표현. CF에서 negative는 실제 노출되었는데 click을 받지 못한것과 노출이 안된것이 섞여 있음)
            
            $$\text{IF}=\max_{i,j\in\mathcal{I}}\frac{\Sigma_{u\in\mathcal{U}}\hat{d}(u,i)}{\Sigma_{u\in\mathcal{U}}\hat{d}(u,j)}$$
            
    - $\hat{p}(i|u), p(i|u) :$  given user $u$, the estimated (by training data) / true probability of picking item $i$ from candidate pool $\mathcal{I}$
    - $\hat{p}(i), p(i) :$  estimated / true item prior probability
    - $\hat{p}(u|i), p(u|i) :$  estimated / true conditional probability of user click when item $i$ is known
- 우리의 목표는 long-tail items의 추천 성능을 향상시키면서, 전체 성능을 그대로 유지시키거나 향상시키는 것.
    - (Self 고민할 부분) long-tail items의 추천 성능을 향상 시키는 것에 집중했는데, 단일 모델로 2가지 성능을 달성하는 것과, 각각의 목적을 달성하는 모델 2개를 구분하는 것 중 어떤 전략을 취해야하는가?
- Motivation & theoretical analysis
    - Long-tail distribution의 영향력은 아래의 2가지 측면으로부터 기인함
        - The discrepancy between training and serving data
            - (1) *The item prior probability* $p(i)$ : a.k.a, training / serving skew. 학습이 아무리 잘되었다고 하더라도 모델이 serving data에서 큰 bias를 가지게 된다 (예측력이 떨어진다). $\hat{p}(i) \neq p(i)$
            - (2) The user preference given items = *the conditional probability $p(u|i)$*. Long-tail 환경에서 estimated user preference는 underfitting되어 심지어 학습데이터에서도  큰 bias를 가지게 한다. $\hat{p}(u|i) \neq p(u|i)$
    - Long-tail distribution에 영향을 주는 item prior와 conditional probability를 잘 예측한다면, long-tail에서 recommendation의 성능을 향상 시킬수 있다.
        - $\log{\frac{p(i)}{\hat{p}(i)}} \rightarrow 0$ , $\log{\frac{p(u|i)}{\hat{p}(u|i)}} \rightarrow 0$ 이 필요? How to prove?
    - *Proof*
        - (1) $p(i|u)=\frac{e^{s(u,i)}}{\Sigma_{j\in\mathcal{I}}e^{s(u,j)}}$
            - (Self 고민할 부분) for a given user $u$, the user’s preference towards item $i$ 와 the user preference given items의 차이는 무엇인가? 분모의 차이가 $p(u)$, $p(i)$이다? 전자, 즉 $p(i|u)$는 recommendation의 목표이며 true value
            - $s(u,i)$는 true user $u$ preference towards the item $i$ 를 의미한다. User, item embedding의 내적으로 계산될 수도 있음.
            - Google brain team의 RecSys 2019 논문인 *Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations* 연구참고
                - Data sparsity가 존재하는 long-tail distribution(power-law item distribution)에서 item content features를 고려한 two-tower neural net을 RS로 제안.
                - In-batch negatives로 Two-tower neural net의 loss를 계산하면, long-tail과 같은 highly skewed data 분포에서는 sampling biases가 발생해서 성능을 감소시킴. 이를 해결하기 위한 알고리즘 제시.
                - Modeling framework에서 아래에 해당하는 부분을 참고하면 된다.
                    - User tower(the neural networks which take user features) and Item tower(the neural networks which take item features)의 output은 user embedding vector와 item embedding vector의 내적으로 계산
                    - Query (user, contents features)가 주어졌을 때 전체 item set에서 특정 item candidate를 pick하는 확률은 softmax function을 이용
        - (2) $\hat{p}(i|u)$=?
            - By, Bayes’ theorem, the user’s preference towards items : $p(i|u)=\frac{p(u|i)}{p(u)}p(i)$
            - The posterior probability (based on observed data) : $\hat{p}(i|u)=\frac{\hat{p}(u|i)}{\hat{p}(u)}\hat{p}(i)$
                - $\hat{p}(i)$는 training set에서 추정
            - The differences between the desired conditional prob- ability and the estimated one :
                - $\log{\frac{p(i|u)}{\hat{p}(i|u)}}=\log{\frac{p(u|i)}{p(u)}p(i)}-\log{\frac{\hat{p}(u|i)}{\hat{p}(u)}\hat{p}(i)}=\log{\frac{p(u|i)}{\hat{p}(u|i)}}+\log{\frac{\hat{p}(u)}{p(u)}}+\log{\frac{p(i)}{\hat{p}(i)}}$ ← (a)
            - Canonical link function을 사용하면 $s(u,i)=\log{\frac{p(i|u)}{p(1|u)}}$라고 가정할 수 있다.
            - $s(u, i)-\log \frac{p(i \mid u)}{\hat{p}(i \mid u)}=\log \frac{p(i \mid u)}{p(1 \mid u)}-\log \frac{p(i \mid u)}{\hat{p}(i \mid u)}=\log \frac{\hat{p}(i \mid u)}{p(1 \mid u)}$
            - 양변에, 지수를 취하면, $\hat{p}(i|u)=e^{s(u, i)-\log \frac{p(i|u)}{\hat{p}(i|u)}} p(1|u)$
            - 모든 아이템에 대하여, 확률을 합하면 1이 된다. 즉, $1=\sum_{i \in \mathcal{I}} \hat{p}(i|u)=\sum_{i \in \mathcal{I}} e^{s(u, i)-\log \frac{p(i|u)}{\hat{p}(i|u)}} p(1|u)$
            - $p(1|u)$를 기준으로 2개의 식을 합치게 되면, $\hat{p}(i|u)=\frac{e^{s(u, i)-\log \frac{p(i \mid u)}{\hat{p}(i \mid u)}}}{\sum_{j \in \mathcal{I}} e^{s(u, j)-\log \frac{p(j \mid u)}{\hat{p}(j \mid u)}}}$이 된다. ← (b)
            - (a)와 (b)를 합치면, item과 상관없는 $\log{\frac{\hat{p}(u)}{p(u)}}$항은 분자, 분모에서 $\exp({\text{const}})$의 형태로 사라지게 되어, 최종적으로 다음의 식을 얻을 수 있다.
            
            $$\hat{p}(i|u)=\frac{e^{s(u, i)-\log \frac{p(i)}{\hat{p}(i)}-\log \frac{p(u \mid i)}{\hat{p}(u \mid i)}}}{\sum_{j \in \mathcal{I}} e^{s(u, j)-\log \frac{p(j)}{\hat{p}(j)}-\log \frac{p(u \mid j)}{\hat{p}(u \mid j)}}}$$
            
        - (1) = (2)가 되기 위해서 $\log{\frac{p(i)}{\hat{p}(i)}} \rightarrow 0$ , $\log{\frac{p(u|i)}{\hat{p}(u|i)}} \rightarrow 0$ 이 필요함

# Preliminary

(참고 논문 list)

- [ ]  *STOC 2020, Does Learning Require Memorization? A Short Tale about a Long Tail*
- [ ]  *DLRS 2016, Wide & Deep Learning for Recommender Systems*
- [ ]  *ICLR 2017*, *OUTRAGEOUSLY LARGE NEURAL NETWORKS:THE SPARSELY-GATED MIXTURE-OF-EXPERTS LAYER*
- [ ]  ***WWW 2021*, *A Model of Two Tales: Dual Transfer Learning Framework for Improved Long-tail Item Recommendation***
- [ ]  *ICLR 2020,* *DECOUPLING REPRESENTATION AND CLASSIFIER FOR LONG-TAILED RECOGNITION*
- [ ]  *CVPR 2020, Rethinking Class-Balanced Methods for Long-Tailed Visual Recognition from a Domain Adaptation Perspective*
- [ ]  *CVPR 2020, BBN: Bilateral-Branch Network with Cumulative Learning for Long-Tailed Visual Recognition*

## **Training / Serving skew**

- `https://developers.google.com/machine-learning/guides/rules-of-ml#training-serving_skew`
- Training-serving skew is a difference between performance during training and performance during serving. This skew can be caused by:
    - A discrepancy between how you handle data in the training and serving pipelines.
    - A change in the data between when you train and when you serve.
    - A feedback loop between your model and your algorithm.
- 이것을 해결하기 위한 가장 좋은 방법은, system이나 data의 변동사항을 알 수 있도록 명시적으로 모니터링을 해야 함. (고민할 부분) 이것이 가능하게 하려면 어떻게 해야할까?
- Rule 29) Serving time에 사용한 features sets를 로그로 남긴 후, training time에 그것을 사용하도록 한다.
    - Rule 31에 대한 해결 방법이기도 하다.
- Rule 32) 학습 파이프라인, 서빙 파이프라인 코드의 재사용
- Rule 33) 1월 5일까지 수집된 데이터를 바탕으로 모델을 생성하는 경우, 1월 6일 이후의 데이터로 모델을 테스트한다.
    - 일반적으로 모델을 학습시킨 데이터 이후에 수집된 데이터를 이용하여 모델 성능을 측정한다. 그러면 시스템이 프로덕션에서 수행할 작업을 더 잘 반영할 수 있다.
    - Fix 된 golden test set이 있어야, 모델 고도화의 성능을 추적할 수 있지 않을까?
        - 학습데이터가 증분된다고 하더라도, 증분되는 시점에서의 test set을 구축하면 되지 않을까?
        - Fix 된 test set이 외부에서 주어지는 경우, 그 이전 기간의 학습데이터로 잡는 것은 어떨까?
- Rule 36) Position-bias를 없애기 위해서, 컨텐츠 위치에 관한 특성을 추가한다.
    - 모델은 “1st position=True” example에 대해서 다른 요소의 가중치를 덜 부여하게 된다.
- Rule 37)
    - The difference between the performance on the holdout data and the "next­day" data. Again, this will always exist. You should tune your regularization to maximize the next-day performance. However, large drops in performance between holdout and next-day data may indicate that some features are time-sensitive and possibly degrading model performance.

## **Memorization and Generalization**

- Memorization : 본질적으로 overfitting을 의미한다. 즉, memorization은 모델이 unseen data에 대해 일반화할수 없음을 의미한다.
- 논문 *Does Learning Require Memorization? A Short Tale about a Long Tail* 에서, label data에 대한 memorization은 close-to-optimal generalization error을 달성하기 위해 필요하다는 결론을 내리고 있다.
- 논문 *Wide & Deep Learning for Recommender Systems* 에서, memorization과 generalization을 함께 고려하는 RS design에 대해 설명하고 있다.
    - Recommend system을 query retrieval과 ranking system으로 구성했을때, ranking score 즉, the probability of a user action label $y$ given the features $\mathbf{x}$를 $P(y|\mathbf{x})$로 표현
        - $y$ : a user action label
        - $\mathbf{x}=\{x_1, x_2,...,x_d\}$ : the features, including user features, contextual features, and impression features
        <img width="903" alt="image" src="https://github.com/jeonghunyoon/papers/assets/8063766/8e554759-743f-4bda-bf3b-41c386146e97">
    - Memorization can be loosely defined as learning the frequent co-occurrence of items or features and exploiting the correlation available in the historical data.
        - Wide linear models (feature interactions through a wide set of cross-product feature transformation)
            - $y=\mathbf{w}^T\mathbf{x}+b$
            - $\phi_k(\mathbf{x})=\Pi_{i=1}^{d}x_{i}^{c_{ki}}$ where $c_{ki}\in\{0,1\}$
                - ex) AND(gender=female, language=en)
    - Generalization is based on transitivity of correlation and explores new feature combinations that have never or rarely occurred in the past.
        - Deep neural networks
        - 약점 : user는 특정 preference를 가진 경우가 있고, niche item에 feedback이 몰려있다(sparse user - item matrix). Dense low-dimensional embedding vector는 nonzero prediction을 하는 경향을 가진다.
    - Joint training of wide & deep model
        - $P(Y=1|\mathbf{x})=\sigma(\mathbf{w} _ {wide}^{T}[\mathbf{x}, \phi(\mathbf{x})]+\mathbf{w}_{deep}^{T}a^{(l_f)}+b)$ where $a^{l_f}$ is the final activations

## **A gated mixture of experts (MOE) architecture**

- ICLR 2017 논문 *OUTRAGEOUSLY LARGE NEURAL NETWORKS:THE SPARSELY-GATED MIXTURE-OF-EXPERTS LAYER* 참고
    - Google research blog : https://ai.googleblog.com/2022/11/mixture-of-experts-with-expert-choice.html?m=1
- 학습데이터로부터 정보를 흡수하는 neural network의 능력은 모델의 parameters 수에 영향을 받는다. 따라서 model capacity (number of parameters) 를 늘리기 위해 다양한 conditional computation이 제안되었다.
- 문제를 최대한 단순하게 분리하고, 단순한 해를 합쳐서 최종적인 해를 산출
    - Network의 일부를 per-example 단위에서 active or inactive
    - the gating decisions
- A sparsely-gated Mixture-of-Experts Layer (MoE) consists of
    - a set of $n$ expert networks $E_1,…, E_n$ which are themselves simple feed-forward neural networks, each with their own parameters.
    - and a gating network $G$ whose output is a sparse $n$-dimensional vector.
- The output vector $y$ of the MoE (weighted sum) : $y=\Sigma_{i=1}^{n}G(x)_iE_i(x)$
    - $G(x)$ : the output of the gating network
        - A simple choice of non-sparse gating function : the softmax function with a trainable weight matrix $W$ and input $x$
    - $E_i(x)$ : the output of the $i$-th expert network for a given input $x$
    
    <img width="949" alt="image" src="https://github.com/jeonghunyoon/papers/assets/8063766/0ff647d5-173a-4a2a-beb8-f91dd3c0c422">

## **A regularized bilateral branch network**

- Google Brain team의 WWW2021 논문 *A Model of Two Tales: Dual Transfer Learning Framework for Improved Long-tail Item Recommendation* 참고
- ICLR 2020 논문인 *DECOUPLING REPRESENTATION AND CLASSIFIER FOR LONG-TAILED RECOGNITION* 참고
    - 학습과정에서 representation learning scheme과 classification scheme을 decoupling
    - (발견 1) data imbalance는 high-quality representations을 얻는 부분에 큰 이슈가 아닐 수 있음. Original data를 사용하는것이 효과가 제일 좋을 수 있음(class-balancing strategies를 활용할 필요 없이)
    - (발견 2) The simplest instance-balanced (natural) sampling을 이용하여 classifier를 조정하는 것만으로 강력한 long-tail recognition을 달성할 수 있음
    - (고민할 부분) Decoupling? 더 살펴봐야 한다.

# Architecture

<img width="900" alt="image" src="https://github.com/jeonghunyoon/papers/assets/8063766/cfc8a0ee-8204-4429-9496-d724f123bad9">

## Decoupling 1 : Item memorization and generalization

- 목적 : $p(i)$?
- CVPR 2020 논문인 *Rethinking Class-Balanced Methods for Long-Tailed Visual Recognition from a Domain Adaptation Perspective* 참고
    - The enhanced item representation learning은 item distribution discrepancy를 완화시켜줄수 있다고 함.
    - (고민할 내용) 연결이 잘 되지 않음. MoE가 어떻게 연결?
- Features for memorization and generalization
    - Memorization features : user와 item 사이의 interaction을 기억하는데 도움을 주는 features. 예를들어 item id 등. uniqueness, independence 특성을 가진다.
    - Generalization features : user preference와 item features 사이의 correlation을 학습하는데 도움을 주는 features. 예를들어 item categories 등.
- A gate : 학습가능한 함수이며 item representation의 memorization과 generalization의 weight를 조절
- Item representation learning
    - The item embedding : $\mathbf{y}=\Sigma _ {k=1}^{n _ 1}G(\mathbf{i}) _ kE _ {k}^{mm}(\mathbf{i} _ {mm})+\Sigma _ {k=n _ 1+1}^{n _ 1+n _2}G(\mathbf{i}) _ kE _ {k}^{gen}(\mathbf{i} _ {gen})$
        - $E_{k}^{mm}()$ : the memorization-focused experts which take all memorization features $\mathbf{i}_{mm}$ (item id 등)  by concatenating their embeddings as input
        - $E_{k}^{gen}()$ : the generalization-focused experts which take all generalization features $\mathbf{i}_{gen}$ (item categories 등)  by concatenating their embeddings as input
        - $G()$ : the gating function with $G(\mathbf{i}) _ k$ being its $k$-th element, and $\Sigma _ {k=1}^{n _ 1+n _ 2}G(\mathbf{i})_k=1$
        - $k$는 features의 개수만큼 생성되는 것인가? $n_1$ : mm  features의 수?
        - $G(\mathbf{i})_k$에서 $\mathbf{i}$는 item features 전체를 의미하는건가?

## Decoupling 2 : User sample decoupling

- 목적 : $p(u|i)$?
- A regularized bilateral branch network
    - A main branch : 기존의 highly skewed long-tail distribution $\Omega_m$에서 학습한다. $\Omega_m$은 head, tail item의 feedback data를 모두 포함한다.
    - A regularizer branch : 상대적으로 data가 balanced 된 distribution $\Omega_r$에서 학습한다. $\Omega_r$은 tail item의 feedback을 포함하고, head item feedback은 일부만 포함한다. Head item은, tail item 중 가장 많이 등장한 tail item의 등장 frequency 만큼 down-sampling을 한다.
- Each training step
    - a training example $(\mathbf{u}_m, \mathbf{i}_m) \in \Omega_m$ 은 main branch 학습에 사용되고, user representation vector는 $\mathbf{x}_m=h_m(f(\mathbf{u_m}))$로 표현
    - a training example $(\mathbf{u}_r, \mathbf{i}_r) \in \Omega_r$ 은 regularizer branch 학습에 사용되고, user representation vector는 $\mathbf{x}_r=h_r(f(\mathbf{u_r}))$로 표현
- Shared user tower인 $f()$는 tail items에 대한 user의 preference를 교정시켜주며, user preference estimation의 popularity bias를 완화시켜주는 역할을 한다. (고민할 부분)
- $h_m$, $h_r$은 각각 memorization-focused experts, generalization-focused experts와 joint learning → item distribution discrepancy 완화에 사용된다.

## Cross learning

- $\gamma$-adapter : head, tail을 연결시키는 역할. 학습이 진행되며 epoch가 증가할 때, 학습의 관점을 tail쪽으로 전환시킨다.
- The predicted logit : $s(i _ m, i _ r) = \alpha _ t\mathbf{y} _ {m}^{T}\mathbf{x} _ m+(1-\alpha _ t)\mathbf{y} _ {r}^{T}\mathbf{x} _ r$
    - $\mathbf{x}_m$, $\mathbf{x}_r$ : the learned user representations from main and regularizer branch
    - $\mathbf{y}_m$, $\mathbf{y}_r$ : the learned item representations from main and regularizer branch
    - $\alpha_{t} = 1-(\frac{t}{\gamma \times T})^2$, where $\gamma>1$, is $\gamma$-adapter, and a function of the training epoch $t$.
- $\gamma$-adapter으로 인해서, universal patterns를 먼저 학습하고, 학습이 진행되면서 tail items으로 학습이 초점이 shift 되는 것을 알 수 있다. 이 순서는 high-quality representation 을 얻는 것에서 중요함.
    - 논문 저자들은, 경험적으로 $\gamma$-adapter가 the highly-skewed long-tail distribution에서 학습시 큰 이득을 준다고 한다.
    - CVPR20 논문 *BBN: Bilateral-Branch Network with Cumulative Learning for Long-Tailed Visual Recognition* 참고
- The probability of user $u$’s preference towards different items through a softmax function (in the industry application) :
    - $p(i|u)=\frac{e^{s(i_m,i_r)}}{\Sigma_{j\in\mathcal{I}}e^{s(j_m,j_r)}}$
- Loss function : $L=-\Sigma_{u\in\mathcal{U}, i\in\mathcal{I}}\alpha_{t}\hat{d}(u_m, i_m)\log{p(i|u)}+(1-\alpha_{t})\hat{d}(u_r, i_r)\log{p(i|u)}$
    - $\hat{d}(u_m, i_m)$ : the user feedback form the main branch
    - $\hat{d}(u_r, i_r)$ : the user feedback form the regularizer branch
- 학습할때는 regularizer를 사용하지만, inference에는 사용하지 않는다. 즉, $s(u, i)=\mathbf{y}_{m}^{T}\mathbf{x}_m$를 사용한다.

# Discussion
- Item의 long tail과 user의 long tail이 존재할 수 있다. 2개를 나눠서 보는 방향은?

# Algorithm
Input : user set $\mathcal{U}$, item set $\mathcal{I}$, feature vector $\mathbf{u}, \mathbf{i}$ that maps each user and item input to an embedding space, regularizer rate $\gamma$, epoch number $T$

- Initialized model parameters $\Theta$;
- Construct sets $\Omega_m, \Omega_r$;
- for $t=1$ to $T$ do
  - Calculate $\alpha_t$ based on Equation $\alpha_t=1-\left(\frac{t}{\gamma \times T}\right)^2, \quad$ where $\gamma>1$;
  - Generate a training example $\left(u_m, i_m\right) \in \Omega_m$, and a training example $\left(u_r, i_r\right) \in \Omega_r$;
  - Decouple the memorization and generalization features for $i_m$ and $i_r$
  - Calculate item representations $\mathbf{y}_m, \mathbf{y}_r$ with the decoupled features for $i_m$ and $i_r$ based on Equation $\mathbf{y}=\Sigma _ {k=1}^{n _ 1}G(\mathbf{i}) _ kE _ {k}^{mm}(\mathbf{i} _ {mm})+\Sigma _ {k=n _ 1+1}^{n _ 1+n _2}G(\mathbf{i}) _ kE _ {k}^{gen}(\mathbf{i} _ {gen})$; 
  - Calculate user representations $\mathbf{x}_m, \mathbf{x}_r$ for $u_m$ and $u_r$ based on Equation $\mathbf{x}_m=h_m\left(f\left(\mathbf{u}_m\right)\right), \quad \mathbf{x}_r=h_r\left(f\left(\mathbf{u}_r\right)\right)$;
  - $s\left(i_m, i_r\right) \leftarrow \alpha_b \mathbf{y}_m^T \mathbf{x}_m+\left(1-\alpha_b\right) \mathbf{y}_r^T \mathbf{x}_r$
  - $p \leftarrow \text{softmax}\left(s\left(i_m, i_r\right)\right)$
  - Update the loss function based on Equation $L=-\sum_{u \in \mathcal{U}, i \in \mathcal{I}} \alpha_t \hat{d}\left(u_m, i_m\right) \log p(i|u)+\left(1-\alpha_t\right) \hat{d}\left(u_r, i_r\right) \log p(i|u)$;
  - Update the model parameters;

# Experiment

## Datasets

- Movielens1M : 상위 20% items → head items로 구분
- BookCrossing : 상위 0.1% items → head items로 구분

## Baselines

- Two-tower Model
    - 2019 RecSys, *Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations*
- Re-balance strategies
    - ClassBalance
        - CVPR 2019, *Class-balanced loss based on efective number of samples*
            - Imbalanced class 각각에 대해 가장 효과적인 샘플 수를 계산하고, loss function 계산시 weight를 조정
    - LogQ
        - ICLR 2021, *Long-tail learning via logit adjustment*
        - Item frequency-related term을 loss function에 적용하여, 학습과정중에 head와 tail item의 weight를 다르게 학습
- Decoupling
    - NDP : two-stage training - representation and classification
    - BBN

## Results
### MovieLens1M
| Measure% | Overall |  | Head |  | Tail |  |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
|  | HR@50 | NDCG@50 | HR@50 | NDCG@50 | HR@50 | NDCG@50 |
| Two-tower | $24.68 \pm 0.16$ | $7.29 \pm 0.06$ | $33.83 \pm 0.39$ | $10.06 \pm 0.14$ | $10.32 \pm 0.50$ | $2.96 \pm 0.14$ |
| ClassBalance | $20.21 \pm 0.17$ | $5.91 \pm 0.06$ | $30.20 \pm 0.20$ | $8.96 \pm 0.09$ | $5.19 \pm 0.16$ | $1.34 \pm 0.03$ |
| LogQ | $13.37 \pm 0.23$ | $3.50 \pm 0.07$ | $10.75 \pm 0.38$ | $2.62 \pm 0.09$ | $17.30 \pm 0.15$ | $4.81 \pm 0.05$ |
| NDP | $14.72 \pm 0.14$ | $4.28 \pm 0.06$ | $14.92 \pm 0.22$ | $4.20 \pm 0.07$ | $14.41 \pm 0.22$ | $4.41 \pm 0.07$ |
| BBN | $16.18 \pm 0.38$ | $4.84 \pm 0.17$ | $22.55 \pm 0.91$ | $6.89 \pm 0.36$ | $6.19 \pm 0.82$ | $1.61 \pm 0.25$ |
| CDN | $\mathbf{2 6 . 7 5} \pm \mathbf{0 . 1 2}$ | $\mathbf{7 . 9 3} \pm \mathbf{0 . 0 4}$ | $\mathbf{3 6 . 4 6} \pm \mathbf{0 . 1 4}$ | $\mathbf{1 0 . 9 7} \pm \mathbf{0 . 0 4}$ | $\mathbf{1 1 . 5 1} \pm \mathbf{0 . 1 8}$ | $\mathbf{3 . 1 5} \pm \mathbf{0 . 0 8}$ |
| Improv% | $8.39 \%$ | $8.78 \%$ | $7.77 \%$ | $9.05 \%$ | $11.53 \%$ | $6.42 \%$ |
### BookCrossing
| Measure% | Overall |  | Head |  | Tail |  |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
|  | HR@50 | NDCG@50 | HR@50 | NDCG@50 | HR@50 | NDCG@50 |
| Two-tower | $2.32 \pm 0.45$ | $0.81 \pm 0.17$ | $19.76 \pm 4.62$ | $7.58 \pm 1.81$ | $0.72 \pm 0.08$ | $0.19 \pm 0.02$ |
| ClassBalance | $1.47 \pm 0.32$ | $0.47 \pm 0.10$ | $8.94 \pm 2.46$ | $3.36 \pm 0.88$ | $0.79 \pm 0.13$ | $0.21 \pm 0.04$ |
| LogQ | $1.27 \pm 0.25$ | $0.37 \pm 0.07$ | $5.39 \pm 1.54$ | $1.76 \pm 0.51$ | $0.89 \pm 0.14$ | $0.24 \pm 0.04$ |
| NDP | $1.58 \pm 0.30$ | $0.42 \pm 0.08$ | $7.24 \pm 1.78$ | $1.94 \pm 0.48$ | $1.06 \pm 0.19$ | $0.43 \pm 0.09$ |
| BBN | $0.80 \pm 0.20$ | $0.20 \pm 0.05$ | $2.62 \pm 0.96$ | $0.66 \pm 0.26$ | $0.63 \pm 0.14$ | $0.16 \pm 0.04$ |
| CDN | $\mathbf{2 . 5 2} \pm \mathbf{0 . 3}$ | $\mathbf{0 . 8 2} \pm \mathbf{0 . 1 5}$ | $\mathbf{2 1 . 1 8} \pm \mathbf{4 . 8 2}$ | $\mathbf{7 . 4 2} \pm \mathbf{1 . 8 6}$ | $\mathbf{0 . 8 1} \pm \mathbf{0 . 0 5}$ | $\mathbf{0 . 2 2} \pm \mathbf{0 . 0 1}$ |
| Improv% | $8.94 \%$ | $1.16 \%$ | $7.21 \%$ | $-2.09 \%$ | $13.31 \%$ | $12.90 \%$ |
- NDP를 보면, two-stage training은 tail에서의 성능이 가장 좋으나, head에서의 성능이 낮으며, 이것은 forgetting issue가 있음을 보여준다. CDN의 cross decoupling이 forgetting을 완화시켜준다.