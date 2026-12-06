## Chapter 1: What is Machine Learning?

* **One-Sentence Intuition**: Traditional programming relies on humans hardcoding explicit rules (`if-else`); machine learning feeds massive historical data into a computer so it can discover patterns and make predictions on its own ("common sense, done by a computer"). *(传统编程靠人手写死规则；机器学习是喂给计算机海量历史数据，让它自己总结规律并做预测)*
* **Core Workflow (Remember - Formulate - Predict)**:
  * **Remember**: Look at historical data (consisting of **Features** and **Labels**). *(记忆：输入带特征和标准答案的历史数据)*
  * **Formulate**: Use an **Algorithm** to extract patterns from the data and build a **Model** (a set of rules/formulas). *(构建：用算法从数据里提炼规律，生成预测模型)*
  * **Predict**: Apply the trained model to make predictions on unseen future data. *(预测：用建好的模型预测没见过的新数据)*
* **Hierarchy ($\text{AI} \supset \text{ML} \supset \text{DL}$)**:
  * **Artificial Intelligence (AI)**: The broad set of all tasks where a computer makes decisions. *(人工智能：所有让计算机做决策的任务总称)*
  * **Machine Learning (ML)**: A subset of AI where computers make decisions strictly based on **data**. *(机器学习：完全基于数据做决策的 AI 子集)*
  * **Deep Learning (DL)**: A subset of ML that uses **neural networks**. *(深度学习：使用神经网络的机器学习子集)*

---

## Chapter 2: Types of Machine Learning

* **Supervised Learning — Data comes with ground-truth answers (Labels)** *(有监督学习：数据自带标准答案)*:
  * **Regression**: Predicts **continuous numerical values** (e.g., house prices, video watch time). *(回归：预测连续数值，如房价、观看时长)*
  * **Classification**: Predicts **discrete categories or states** (e.g., spam vs. ham, click vs. no-click). *(分类：预测离散类别或状态，如点击/不点击)*
* **Unsupervised Learning — Data has NO labels** *(无监督学习：数据没有标签)*:
  * **Clustering**: Groups similar data points together (compresses dataset **rows**, e.g., K-means). *(聚类：按相似度把样本分组，压缩表格的“行”)*
  * **Dimensionality Reduction**: Condenses correlated features into fewer columns while retaining key information (compresses dataset **columns**, e.g., Matrix Factorization / SVD). *(降维：合并相关特征，用更少列保留核心信息，压缩表格的“列”)*
  * **Generative Learning**: Learns the underlying data distribution to create brand-new, realistic samples (e.g., GANs). *(生成式学习：学会数据规律后凭空创造新样本)*
* **Reinforcement Learning (RL) — Trial, Error, and Rewards** *(强化学习：在环境中试错并拿奖惩)*:
  * An **Agent** navigates an **Environment** and learns optimal actions through a system of **Rewards** and **Penalties** (e.g., self-driving cars, playing Go).
* **Meta Interview Relevance (Unsupervised Learning Behind the Scenes)**:
  * **Vector Retrieval (ANN / Faiss)**: Core indexing structures like IVF-PQ rely on **K-means clustering** to partition vector spaces for millisecond-level retrieval across billions of items. *(亿级向量召回底层靠 K-means 聚类切分空间，跳过 99% 无关数据)*
  * **Representation Pre-training & Cold Start**: Unlabeled user behavior sequences (Item2Vec / Contrastive Learning) generate dense embeddings; clustering groups new users into demographic buckets for cold-start priors. *(未标注点击序列自监督生成 Embedding；新用户冷启动靠聚类分群兜底)*

---

## Chapter 3: Linear Regression

* **One-Sentence Intuition**: Draw a straight line ($\hat{y} = wx + b$) that passes as close as possible to all data points on a scatter plot to predict continuous numerical values (e.g., house prices, watch time). *(在散点图里画一条离所有点都尽可能近的直线，预测连续数值)*
* **How to Find the Best Line (Gradient Descent / Square Trick)**:
  * Start with a random line, pick a random data point, and compute the prediction error: `error = y - y_hat`. *(先瞎画一条线，挑个点算真实值与预测值的误差)*
  * Adjust the slope ($w$) and intercept ($b$) proportionally to the error: `w += lr * error * x` and `b += lr * error`. *(误差越大、拉动直线的步子就越大，自带正负方向)*
  * **Rule of Thumb**: Pick the **steepest downhill direction** (negative gradient), and take a **tiny step** controlled by the learning rate (`lr`) to avoid overshooting the minimum. *(口诀：选下降最陡的方向，迈 `lr` 控制的小碎步防止跨过头)*
* **Batch vs. SGD vs. Mini-batch Gradient Descent**:
  * **Batch GD**: Computes error across the entire dataset per update (accurate, but too slow/expensive at scale). *(看全量数据再动一次，太慢)*
  * **Stochastic GD (SGD)**: Updates using **1 random point** at a time (fast, but noisy/bumpy path). *(每次只看 1 个点就动，路线太颠簸)*
  * **Mini-batch GD**: Updates using a **small batch** of points (e.g., 64 or 256) — **the industry standard** for GPU efficiency and training stability. *(每次看一小批，工业界绝对主力，兼顾速度与稳定)*
* **Evaluation Metrics (MSE vs. RMSE)**:
  * **MSE (Mean Squared Error)**: Used during training because it is smooth, everywhere differentiable, and penalizes large errors heavily. *(训练时用：处处可导且重罚大误差)*
  * **RMSE (Root Mean Squared Error)**: Used for business reporting because taking the square root restores the original unit (e.g., dollars instead of dollars squared). *(汇报业务时用：开根号后单位和真实目标一致)*
* **Meta Interview Relevance**:
  * Serves as the baseline formulation for continuous targets like **Watch Time** prediction; the linear transformation ($Wx + b$) and gradient-based weight updates form the fundamental building blocks of every MLP layer in deep ranking models (like **DLRM**). *(连续值目标如 Watch Time 预测的基线模型；所有深度精排网络底层全连接层与反向传播更新逻辑的源头)*