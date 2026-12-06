## Chapter 1: What is Machine Learning?

* **One-Sentence Intuition**: Traditional programming relies on humans hardcoding explicit rules (`if-else`); machine learning feeds massive historical data into a computer so it can discover patterns and make predictions on its own ("common sense, done by a computer").
* **Core Workflow (Remember - Formulate - Predict)**:
  * **Remember**: Look at historical data (consisting of **Features** and **Labels**).
  * **Formulate**: Use an **Algorithm** to extract patterns from the data and build a **Model** (a set of rules / formulas).
  * **Predict**: Apply the trained model to make predictions on unseen future data.
* **Hierarchy ($\text{AI} \supset \text{ML} \supset \text{DL}$)**:
  * **Artificial Intelligence (AI)**: The broad set of all tasks where a computer makes decisions.
  * **Machine Learning (ML)**: A subset of AI where computers make decisions strictly based on **data**.
  * **Deep Learning (DL)**: A subset of ML that uses **neural networks**.

---

## Chapter 2: Types of Machine Learning

* **Supervised Learning — Data comes with ground-truth answers (Labels)**:
  * **Regression**: Predicts **continuous numerical values** (e.g., house prices, video watch time).
  * **Classification**: Predicts **discrete categories or states** (e.g., spam vs. ham, click vs. no-click).
* **Unsupervised Learning — Data has NO labels**:
  * **Clustering**: Groups similar data points together (compresses dataset **rows**, e.g., K-means).
  * **Dimensionality Reduction**: Condenses correlated features into fewer columns while retaining key information (compresses dataset **columns**, e.g., Matrix Factorization / SVD).
  * **Generative Learning**: Learns the underlying data distribution to create brand-new, realistic samples (e.g., GANs).
* **Reinforcement Learning (RL) — Trial, Error, and Rewards**:
  * An **Agent** navigates an **Environment** and learns optimal actions through a system of **Rewards** and **Penalties** (e.g., self-driving cars, playing Go).
* **Meta Interview Relevance (Unsupervised Learning Behind the Scenes)**:
  * **Vector Retrieval (ANN / Faiss)**: Core indexing structures like IVF-PQ rely on **K-means clustering** to partition vector spaces for millisecond-level retrieval across billions of items.
  * **Representation Pre-training & Cold Start**: Unlabeled user behavior sequences (Item2Vec / Contrastive Learning) generate dense embeddings; clustering groups new users into demographic buckets for cold-start 
  priors.

---

## Chapter 3: Linear Regression

* **One-Sentence Intuition**: Draw a straight line ($\hat{y} = wx + b$) that passes as close as possible to all data points on a scatter plot to predict continuous numerical values (e.g., house prices, watch time).
* **How to Find the Best Line (Gradient Descent / Square Trick)**:
  * Start with a random line, pick a random data point, and compute the prediction error: `error = y - y_hat`.
  * Adjust the slope ($w$) and intercept ($b$) proportionally to the error: `w += lr * error * x` and `b += lr * error`.
  * **Rule of Thumb**: Pick the **steepest downhill direction** (negative gradient), and take a **tiny step** controlled by the learning rate (`lr`) to avoid overshooting the minimum.
* **Batch vs. SGD vs. Mini-batch Gradient Descent**:
  * **Batch GD**: Computes error across the entire dataset per update (accurate, but too slow/expensive at scale).
  * **Stochastic GD (SGD)**: Updates using **1 random point** at a time (fast, but noisy/bumpy path).
  * **Mini-batch GD**: Updates using a **small batch** of points (e.g., 64 or 256) — **the industry standard** for GPU efficiency and training stability.
* **Evaluation Metrics (MSE vs. RMSE)**:
  * **MSE (Mean Squared Error)**: Used during training because it is smooth, everywhere differentiable, and penalizes large errors heavily.
  * **RMSE (Root Mean Squared Error)**: Used for business reporting because taking the square root restores the original unit (e.g., dollars instead of dollars squared).
* **Meta Interview Relevance**:
  * Serves as the baseline formulation for continuous targets like **Watch Time** prediction; the linear transformation ($Wx + b$) and gradient-based weight updates form the fundamental building blocks of every MLP layer in deep ranking models (like **DLRM**).
  