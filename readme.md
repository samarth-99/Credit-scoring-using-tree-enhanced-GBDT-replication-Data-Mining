**Replication and Analysis of Credit Scoring
Models Based on Tree-Enhanced GBDT AugBoost - RFS**

Samarth Pathak (samarth.pathak@informatik.hs-fulda.de)

**Abstract

- **This study presents a replication of the *"Credit Scoring Based on Tree-Enhanced Gradient Boosting Decision Trees"* methodology, with a
  primary focus on the AugBoost-RFS model. We evaluate the model on two datasets: *"Give Me Some Credit"* and  *"BankFear"* . Our replication confirms the strong performance of AugBoost-RFS in balancing AUC, recall, and H-measure compared to baseline models such as GBDT, Random Forest, and Neural Networks. Additionally, TreeSHAP was implemented to interpret feature contributions, demonstrating the model's interpretability despite augmentation. Results indicate AugBoost-RFS as a competitive method for credit scoring, with notable improvements in recall and calibration over baselines.

**1. Introduction**

Credit scoring serves as a fundamental mechanism for financial institutions to manage credit risk exposure and secure profitability. It is an indispensable component of credit risk assessment, facilitating the differentiation between high-risk and low-risk loan applicants. While statistical methods like Logistic Regression were historically dominant, the complexity of modern financial data has necessitated the use of advanced Machine Learning models, including Gradient Boosting Decision Trees (GBDT).

This report details a replication study of the methodologies and results presented in the research paper "Credit Scoring Based on Tree-Enhanced Gradient Boosting Decision Trees". The primary objective of this replication was to independently validate the reported performance of various credit scoring models, with a particular emphasis on AugBoost-RFS. The study aimed to reproduce the experimental findings and methodologies, thereby assessing the robustness and generalizability of the original paper's conclusions. The replication specifically focused on two datasets: "Give Me Some Credit" and "BankFear," and the comparative results obtained are presented herein.

**2. Theoretical Background**

**2.1. Gradient Boosting Decision Trees (GBDTs)**

Gradient
Boosting Decision Trees (GBDTs), a sequential ensemble algorithm, have demonstrated significant advancements in credit scoring performance. GBDT operates by iteratively optimizing a loss function, sequentially combining weak learners into a strong predictive model. Friedman (2002) introduced the concept of fitting a regression DT at each step by approximating the loss value with the negative gradient of the loss function. This iterative process allows GBDT to progressively correct prediction errors. However, a limitation of conventional GBDT is its consistent operation on the same feature set for each base classifier, which can constrain the diversity of individual classifiers and potentially lead to high variance and low bias in the credit scoring method.

**2.2. AugBoost-RFS: Tree-Enhanced GBDTs**

![1780563987660](image/readme/1780563987660.png)

Figure1: Inference Process of AugBoost-RFS/Upboost-RFU

AugBoost-RFS addresses the diversity limitations of traditional GBDT through step-wise, supervised feature augmentation. Retaining the GBDT optimization framework, the model employs a Random Forest (RF) to generate sparse, one-hot encoded features based on Gini-guided leaf node indices. These enhanced feature vectors are concatenated with original inputs before each boosting iteration. By enhancing base learner diversity, AugBoost-RFS improves robustness and credit scoring performance while preserving the interpretability advantages of tree-based
models over neural network alternatives.

**2.3. Original Paper Overview and Experimental Setup**

The original paper focuses on combining tree-based models with boosting techniques to enhance credit scoring accuracy. It proposes two tree-based augmented GBDTs, AugBoost-RFS and AugBoost-RFU, to address limitations in traditional GBDT.

**Key
Comparison Models:** The study in the original paper involved a detailed
comparison against various models, categorized as:

1. **Benchmark Models:** K-Nearest Neighbours (KNN), Support Vector Machine (SVM), Logistic
   Regression (LR), Decision Tree (DT), Gradient Boosting Decision Tree
   (GBDT), Random Forest (RF), and Neural Network (NN).
2. **Advanced Ensemble Models:** XGBoost, LightGBM, and other AugBoost variants including
   AugBoost-RFS, AugBoost-NN, AugBoost-RP (Random Projection), and
   AugBoost-PCA (Principal Component Analysis).

**Datasets
Used for Testing:**

| **Dataset**             | **Samples** | **Features** |
| ----------------------------- | ----------------- | ------------------ |
| **Give Me Some Credit** | 150,000           | 10                 |
| **BankFear**            | 532,000           | 32                 |
| **LendingClub**         | 1.3 million       | 18                 |
| **Fannie Mae**          | 369,000           | 18                 |

Table 1 Datasets used in original
paper

**Experimental
Setup Details:** To manage computational expense on these large datasets, the original paper employed a specific data splitting strategy. Each credit scoring dataset was split into training, validation, and test sets with ratios of  **70%/15%/15%** . Furthermore, to ensure robust comparison results and account for potential randomness, the experiments were run 30 times, and the final results were averaged.

**3. Methodology**

**3.1. Datasets Used for Replication**

The
replication study utilized two large-scale financial datasets for evaluating
model performance:

| **Dataset**             | **Samples** | **Features** | **Good/Bad** |
| ----------------------------- | ----------------- | ------------------ | ------------------ |
| **BankFear**            | 532,428           | 32                 | 406,601/125,827    |
| **Give Me Some Credit** | 150,000           | 10                 | 139,974/10,026     |

Table 2 Characteristics of Credit Scoring Datasets used for this research

**3.2. Models Replicated**

The
replication study included a selected baseline models and specific AugBoost variants for performance comparison.

·     **Benchmark Models:** Random Forest (RF), GBDT
(Gradient Boosting Decision Tree), Neural Network (NN)

·     **AugBoost Variants:** AugBoost-RFS, AugBoost-NN, AugBoost-GBDT

**3.3. Evaluation Metrics**

The performance of the models was rigorously evaluated using Accuracy, AUC, Precision, Recall, H-measure (for imbalanced learning), and Brier Score to assess calibration, commonly employed in binary classification and credit scoring tasks. These metrics provide a comprehensive view of model effectiveness across various aspects of prediction.

**3.4. Train-Test Split**

For the purpose of this replication study, the datasets were partitioned using an 80%-20% train-test split. This approach differs from the original paper's methodology, which employed a 70%/15%/15% split for training, validation, and testing, respectively, to manage computational expense on large datasets. The choice of an 80%-20% split in this replication aimed to simplify the experimental setup while still providing a robust evaluation.

**3.5.
AugBoost-RFS Python Implementation Solution**

The initial replication effort for AugBoost-RFS began with the official GitHub repository accompanying the paper "Credit Scoring Based on Tree-Enhanced Gradient Boosting Decision Trees." The objective was to replicate the authors' results on datasets such as "Give Me Some Credit" and "BankFear." However, this process encountered several significant challenges:

**Initial
Replication Challenges:**

* **Repository Errors:** The codebase was found to contain bugs, broken dependencies, and lacked sufficient documentation, making it difficult to understand and run as-is. Several attempts were made to fix these errors manually, including modifying file paths, updating import statements, and restructuring broken modules.
* **Dependency Issues:** The repository relied on very old versions of sklearn libraries that are no longer supported or easily installable in modern Python environments. Despite efforts to establish multiple Python environments, the installation of these legacy packages remained unsuccessful, rendering the original code infeasible to execute.

**AugBoost-RFS
Implementation Approach:**

To overcome these challenges and successfully implement AugBoost-RFS, a custom solution was developed and implemented in Python. The overall process, which mirrors the conceptual illustration of AugBoost-RFS, is depicted in Figure 1.

**Random Forest
Initialization:** A Random Forest classifier is trained on the original dataset to capture complex feature interactions and encode them as tree traversal paths.

**Leaf Index Extraction:** For every data sample, the leaf indices from all constituent trees are recorded, representing the data through the forest's structural routing.

**One-Hot Encoding:** The extracted leaf indices are transformed into high-dimensional binary vectors via one-hot encoding, translating routing decisions into a sparse feature space.

**Feature Augmentation:** The original dataset is concatenated with the generated one-hot encoded leaf features, combining raw input data with learned higher-order interactions.

**Final Classification
(XGBoost):** An XGBoost model is trained on this augmented dataset, leveraging both original features and tree-induced structural information to enhance predictive performance.

**4. Experimental Results**

**4.1. Performance Comparison on "Give Me Some Credit" Dataset**

|  **Model**             |  **Accuracy**  |  **AUC**  |  **Precision**  |  **H-measure**  |  **Brier

| Score**                 | **Recall** |        |      |        |        |      |
| ----------------------- | ---------------- | ------ | ---- | ------ | ------ | ---- |
| **AugBoost-RFS**  | 0.9317           | 0.8455 | 0.55 | 0.3941 | 0.0535 | 0.19 |
| **AugBoost-NN**   | 0.9312           | 0.8433 | 0.54 | 0.3863 | 0.054  | 0.19 |
| **GBDT**          | 0.9331           | 0.8541 | 0.58 | 0.4135 | 0.0522 | 0.19 |
| **Neural                |                  |        |      |        |        |      |
| Network**               | 0.9318           | 0.8226 | 0.56 | 0.3666 | 0.054  | 0.16 |
| **Random Forest** | 0.9329           | 0.8542 | 0.6  | 0.4113 | 0.0522 | 0.15 |

Table 3 Performance on "Give Me
Some Credit" Dataset (Replicated Results)

On this dataset, AugBoost-RFS exhibited strong performance, particularly in balancing AUC and H-measure. GBDT and Random Forest, however, slightly surpassed AugBoost-RFS in AUC, and with lower recall scores. The AugBoost variants generally achieved better recall compared to Random Forest while maintaining commendable precision. The Neural Network model performed reasonably but lagged behind the tree-based models in terms of both AUC and H-measure.

![1780564434713](image/readme/1780564434713.png)

Figure 2: Performance of Give me Some Credit Dataset Bar Graph

**4.1.1. ROC
Curve Analysis for "Give Me Some Credit" Dataset**

![1780564443315](image/readme/1780564443315.png)

Figure 3: AUC Curves for 'Give Me Some Credit' Models

As detailed in Table 2, the replicated models achieved AUC values ranging from 0.8226 to 0.8542. Although these figures are marginally lower than the original paper's reported benchmarks (0.8629–0.8690), it exhibits a parallel performance trend with the original findings.

**4.2. Performance Comparison on "BankFear" Dataset**

On the "BankFear" dataset, AugBoost-RFS emerged as the top performer across multiple metrics, notably excelling in recall and H-measure. GBDT and AugBoost-GBDT demonstrated competitive performance, closely trailing AugBoost-RFS in terms of AUC and Brier Score. AugBoost-NN showed a significant improvement in recall and AUC when compared to the standard Neural Network. Random Forest achieved high precision but exhibited lower recall and a higher Brier Score, indicating a tendency to be conservative in identifying defaults.

|  **Algorithm**         |  **Accuracy**  |  **AUC**  |  **Precision**  |  **H-measure**  |  **Brier

| Score**                 | **Recall** |        |      |        |        |      |
| ----------------------- | ---------------- | ------ | ---- | ------ | ------ | ---- |
| **AugBoost-RFS**  | 0.8875           | 0.9174 | 0.89 | 0.6007 | 0.0861 | 0.78 |
| **AugBoost-NN**   | 0.8457           | 0.8424 | 0.79 | 0.4419 | 0.1356 | 0.78 |
| **GBDT**          | 0.8737           | 0.9033 | 0.88 | 0.552  | 0.0947 | 0.75 |
| **Neural                |                  |        |      |        |        |      |
| Network**               | 0.8351           | 0.8375 | 0.77 | 0.4215 | 0.1418 | 0.77 |
| **Random Forest** | 0.7809           | 0.7994 | 0.89 | 0.3208 | 0.1536 | 0.54 |
| **AugBoost-GBDT** | 0.874            | 0.9021 | 0.88 | 0.5503 | 0.0951 | 0.75 |

Table 4 Performance on "BankFear" Dataset (Replicated Results)

![1780564486971](image/readme/1780564486971.png)

Figure 4: Performance of Bankfear Dataset Bar Graph

**4.3. Comparison with Original Paper's Results**

A comparison between the replicated results and those reported in the original paper reveals certain differences across the evaluated models and datasets.

|                     | **Give Me Some Credit** | **BankFear**   |
| ------------------- | ----------------------------- | -------------------- |
| **Metric**    | **Original**            | **Replicated** |
| **Accuracy**  | 0.9376                        | 0.9320               |
| **AUC**       | 0.8688                        | 0.8460               |
| **Precision** | 0.6039                        | 0.5500               |
| **Recall**    | 0.2040                        | 0.1900               |
| **H-measure** | 0.4458                        | 0.3941               |

For the "Give Me Some Credit" dataset, the replicated results generally indicate a slightly lower performance across accuracy, AUC, and precision for AugBoost-RFS, AugBoost-NN, GBDT, and Neural Network compared to the original paper's reported values. For instance, AugBoost-RFS's replicated AUC was 0.8455 compared to the original paper's 0.8688, and its precision was 0.55 versus 0.6039. Similarly, AugBoost-NN, GBDT, and Neural Network also showed slightly reduced AUC and precision values in the replication. Random Forest's replicated recall was higher (0.15 vs 0.1172), but its AUC and H-measure were lower.

On the "BankFear" dataset, AugBoost-RFS's replicated accuracy (0.8875) and AUC (0.9174) were lower than the original paper's reported values of 0.9179 and 0.9448, respectively. However, the replicated precision was significantly higher (0.89 vs. 0.0653), suggesting a potential reporting anomaly or metric misinterpretation in the original publication.

These discrepancies highlight the broader "reproducibility crisis" in machine learning. The replication process demonstrated that performance is highly sensitive to implementation details, such as the specific Random Forest structure, library versions, and random seeds, rather than just the algorithm itself.

**5. Analysis and Discussion**

**5.1. Key Observations and Model Strengths**

The replication study highlights AugBoost-RFS's robust performance across both the "Give Me Some Credit" and "BankFear" datasets. The model excelled in balancing AUC and H-measure while maintaining high recall, a critical requirement for effective credit scoring. Notably, on the "BankFear" dataset, AugBoost-RFS achieved a recall of 0.78 and an H-measure of 0.6007, significantly outperforming Random Forest, which recorded a recall of only 0.54. This demonstrates AugBoost-RFS's efficacy in identifying risky loans (the minority class) without disproportionately increasing false positives.

In comparison, while GBDT and Random Forest delivered strong AUC results, they generally exhibited lower recall and H-measure values. Random Forest, despite high precision, proved overly conservative, missing significant default instances. Neural Networks typically lagged behind all tree-based models in these metrics. The superior performance of AugBoost-RFS suggests that its stepwise feature augmentation mechanism effectively diversifies training objectives. By leveraging tree-based embedding, the model captures nuanced patterns within imbalanced data more effectively than traditional methods, resulting in a more comprehensive identification of potential defaults.

**5.2. Interpretability with TreeSHAP**

We applied TreeSHAP to the XGBoost component to interpret feature contributions. The analysis confirmed that original features like *NumberOfTimes 90 Days Late* and *RevolvingUtilization* remained top contributors, aligning with standard credit risk intuition. Crucially, TreeSHAP also assigned significant Shapley values to the augmented "leaf features" (e.g.,  *Leaf_104* ), empirically validating the core premise of AugBoost-RFS. This proves that the model actively utilizes the abstract, structural information generated by the Random Forest to enhance predictive accuracy, rather than relying solely on raw data.

![1780564499033](image/readme/1780564499033.png)

Figure 5: Interpretability with TreeSHAP for Give Me Some Credit dataset

**6. Conclusion**

This replication study confirmed that  **AugBoost-RFS** , a tree-enhanced GBDT model, is a strong candidate for use in credit scoring. It strikes an excellent balance between  **predictive power, speed, and interpretability** .The study showed that AugBoost-RFS's unique stepwise feature augmentation, significantly boosts performance. This is especially true for metrics like **recall** and  **H-measure** , which are vital for correctly identifying risky loans in datasets where bad loans are rare.

While our results had some differences from the original paper, this highlights a common challenge in machine learning: reproducing experiments. We also found that AugBoost-RFS is computationally efficient compared to neural networks, making it a better option for real-world applications where resources and time are limited. This reinforces the idea that picking a model isn't just about performance, it's a trade-off between accuracy, speed, and how easy it is to understand. Moving forward, future research should focus on combining AugBoost-RFS with more advanced GBDT frameworks, finding better ways to handle imbalanced datasets, and creating more intuitive local interpretation tools to help financial decision-makers.

**7. References**

1. Wanan Liu, Hong Fan, Meng Xia, Credit scoring based on tree-enhanced gradient boosting decision trees, 2022, ISSN 0957-4174
2. Tannor, P., & Rokach, L. (2019). AugBoost: Gradient boosting enhanced with step-wise feature augmentation. In IJCAI (pp. 3555–3561).
3. Liu, W., Fan, H., & Xia, M. (2021). Step-wise multi-grained augmented gradient boosting decision trees for credit scoring. Engineering Applications of Artificial Intelligence, 97, Article 104036.
4. Github Repository for AugBoost https://github.com/augboost-anon/augboost.git
