# Research Paper Summary

## Overview

Received 29 April 2026, accepted 11 May 2026, date of publication 14 May 2026, date of current version 26 May 2026. Hybrid Quantum Machine Learning for Intrusion Detection: A Comparative Study of QNN and QSVM Models RAID ANIS KERKATOU.

---

## AND SVETLANA PETROVA STEFANOVA5

**Overview**

Quantum Machine Learning (QML) has recently emerged as a promising paradigm by leveraging quantum feature spaces and hybrid quantum–classical optimization. In this work, we present a unified and reproducible benchmarking framework for QML-based intrusion detection under realistic Noisy Intermediate-Scale Quantum (NISQ) constraints. The proposed framework integrates hybrid Quantum Neural Networks (QNNs) and Quantum Support Vector Machines (QSVMs) within a consistent experimental pipeline, enabling a systematic comparison of quantum models, embedding strategies, and dimensionality reduction techniques.

Experiments are conducted on the NSL- KDD benchmark dataset for both binary (normal versus attack) and multiclass intrusion detection tasks. Multiple quantum embedding strategies, including angle, amplitude, and Instantaneous Quantum Polynomial (IQP) embeddings, are evaluated in conjunction with PCA-based dimensionality reduction to analyze trade- offs between expressivity, circuit complexity, and computational cost. The proposed models are benchmarked against strong classical baselines under identical preprocessing and evaluation conditions.

The results demonstrate that QNN- and QSVM-based IDS models achieve competitive and, in several scenarios, superior performance compared to classical approaches, particularly in multiclass settings characterized by nonlinear and imbalanced data distributions. In addition, we provide an in-depth analysis of scalability limitations, training complexity, and NISQ feasibility, highlighting practical considerations for real-world deployment. To ensure full reproducibility, all implementation details, datasets, and experimental configurations are publicly available at: https://github.com/raidanis/QML-IDS-NSLKDD.

These findings position hybrid QML as a promising complementary paradigm for next-generation intrusion detection systems, particularly in low- dimensional and high-complexity feature spaces. INDEX TERMS Cybersecurity, intrusion detection systems, quantum machine learning, quantum neural networks, quantum support vector machines, network security. The associate editor coordinating the review of this manuscript and approving it for publication was Ayman El-Baz I.

Classical machine learning (ML) techniques, including Principal Component Analysis (PCA), autoencoders, and kernel-based classifiers, have been widely adopted to detect malicious behaviors in network traffic data. While effective in controlled environments, these approaches often struggle with high- dimensional, noisy, and highly imbalanced tabular data, limiting their ability to capture subtle or evolving attack patterns and increasing computational overhead in large-scale deployments. Through quantum data embedding and quantum kernel mappings, QML models project classical data into high- dimensional Hilbert spaces, enabling the learning of complex nonlinear decision boundaries.

A growing body of literature has explored QML for anomaly and intrusion detection. Corli et al. [1] provide a comprehensive survey of QML-based anomaly detection methods. Oh and Park [2] introduced the Quantum Sup- port Vector Data Description (QSVDD), demonstrating the effectiveness of quantum kernel-based anomaly detection.

coders (HQC-AE) for intrusion detection, showing improved generalization under certain configurations. Second, the interaction between classical dimensionality reduction techniques and quantum feature embeddings remains insufficiently explored. Third, reproducibility is often limited due to incomplete disclosure of implementation details and experimental configurations.

Finally, the scalability and practical feasibility of QML-based intrusion detection systems under NISQ constraints remain open challenges. To address these gaps, this work proposes a unified and reproducible hybrid Quantum Machine Learning frame- work for intrusion detection. The framework integrates Quantum Neural Networks (QNNs) and Quantum Support Vector Machines (QSVMs) within a consistent experimental pipeline, enabling systematic comparison across models, embedding strategies, and dimensionality reduction config- urations.

PCA-based dimensionality reduction is employed as a principled mechanism to map high-dimensional network traffic data into a lower-dimensional space compatible with quantum hardware constraints. Multiple quantum embedding strategies, including angle encoding, amplitude encoding, and Instantaneous Quantum Polynomial (IQP) encoding, are evaluated to analyze their impact on model expressivity, trainability, and computational cost. The framework is evaluated on the NSL-KDD benchmark dataset for both binary and multiclass intrusion detection tasks.

A unified and reproducible QML-based intrusion detec- tion framework integrating QNN and QSVM models under a consistent experimental protocol. A systematic comparative analysis of multiple quantum embedding strategies and PCA configurations, high- lighting trade-offs between expressivity, scalability, and computational cost. A comprehensive benchmarking study against classical baselines, including SVM and Random Forest models, under identical preprocessing and evaluation conditions.

An in-depth analysis of scalability, training complexity, and NISQ-era constraints, providing practical insights into the feasibility of QML-based IDS. Public release of all code, datasets, and experimental configurations to ensure full reproducibility of results. Section III reviews related work on classical and quantum-based intrusion detection.

Section IV describes the proposed hybrid quantum machine learning framework, including data preprocessing, quantum embeddings, and model architectures. Section V presents and discusses the experimental results for both binary and multiclass intrusion detection tasks. QUANTUM MACHINE LEARNING FUNDAMENTALS This section briefly introduces the quantum computing concepts required to understand the proposed intrusion detection framework.

The discussion is intentionally concise and focuses on principles directly relevant to quantum machine learning models. Unlike classical bits, qubits can encode information in superposition, allowing a system of n qubits to represent states in a 2n-dimensional Hilbert space.

**Key Points**

- INTRODUCTION Intrusion and anomaly detection play a critical role in protect- ing modern digital infrastructures, ranging from enterprise.
- Recent advances in Quantum Machine Learning (QML) offer a promising alternative by leveraging quantum- mechanical principles such as superposition and entangle- ment to construct highly expressive feature representations.
- Hybrid quantum–classical models based on variational quantum circuits provide a practical pathway for Noisy Intermediate-Scale Quantum (NISQ) devices by combining quantum feature extraction with classical optimization.
- While widely used, this dataset has known limitations in representing modern cyber threats; therefore, its use in this work is intended to provide a controlled and reproducible benchmarking environment, and its limitations are explicitly discussed.

---

## Common single qubit gates include the Pauli operators

**Steps**

Measurement collapses a quantum state into a classical outcome, with probabilities determined according to the Born rule. Angle embedding maps classical features to rotation angles of parameterized quantum gates, while amplitude embedding encodes classical vectors directly into the amplitudes of quantum states. VARIATIONAL QUANTUM CIRCUITS AND HYBRID LEARNING Variational Quantum Circuits (VQCs) form the computa- tional backbone of many near term quantum machine learning models [5].

A VQC typically consists of three components: a data embedding layer, a parameterized variational layer, and a measurement stage, as illustrated in Fig. In the embedding stage, classical input features x are mapped to a quantum state through a data dependent unitary transformation U(x).

**Example**

Multi qubit gates such as the controlled- NOT (CNOT) gate introduce entanglement between qubits. More expressive mappings, such as Instan- taneous Quantum Polynomial (IQP) embeddings, exploit entanglement and higher order correlations to construct richer quantum feature spaces. These embeddings play a critical role in the performance of quantum models such as Quantum Support Vector Machines (QSVMs) and Quantum Neural Networks (QNNs).

**Key Points for Revision**

- Angle embedding maps classical features to rotation angles of parameterized quantum gates, while amplitude embedding encodes classical vectors directly into the amplitudes of quantum states.
- More expressive mappings, such as Instan- taneous Quantum Polynomial (IQP) embeddings, exploit entanglement and higher order correlations to construct richer quantum feature spaces.
- These embeddings play a critical role in the performance of quantum models such as Quantum Support Vector Machines (QSVMs) and Quantum Neural Networks (QNNs).

---

## U(θ) composed of parameterized single qubit rotations and

**Overview**

These layers introduce nonlinear transfor- mations and correlations among qubits, enabling the circuit to learn complex decision boundaries. The circuit parameters are optimized using classical gradient-based or gradient free optimization algorithms within a hybrid quantum-classical training loop. Finally, quantum measurements project the circuit output into classical observables, producing expectation values that FIGURE 1.

Classical features are encoded into quantum states via a data dependent embedding unitary U(x), followed by parameterized variational layers U(θ) that introduce entanglement. RELATED WORK Intrusion detection and anomaly detection have been exten- sively studied using classical machine learning techniques. More recently, deep learning architectures, including autoencoders and recurrent neural networks, have been adopted to capture complex temporal and nonlinear patterns in network traffic data.

Despite their success, these classical methods often suffer from scalability limitations, sensitivity to high dimensional noise, and reduced generalization when attack patterns evolve or data distributions shift. Quantum Machine Learning (QML) has recently emerged as a promising paradigm capable of constructing highly expressive feature spaces through quantum data encoding and kernel-based learning. Several studies have explored QML for anomaly detection in generic tabular and signal processing contexts.

Corli et al. [1] provide a comprehensive overview of QML-based anomaly detection techniques, categorizing them into supervised, unsupervised, and rein- forcement learning paradigms. Their survey highlights the theoretical potential of quantum models while emphasizing the lack of standardized evaluation protocols and large-scale experimental validation. Oh and Park [2] introduced Quantum Support Vector Data Description (QSVDD) for anomaly detection, extending the classical SVDD framework into the quantum domain.

Their approach employs quantum feature maps to embed classical data into a high dimensional Hilbert space, where a quantum kernel is used to learn a hypersphere that encloses normal data points. The method leverages quantum kernel estima- tion implemented through parameterized quantum circuits, enabling potentially richer feature representations than classi- cal kernels. Experimental evaluations on benchmark anomaly detection datasets demonstrated that QSVDD can achieve competitive or improved detection performance compared to classical SVDD, highlighting the potential of quantum- enhanced kernel methods for anomaly detection tasks.

Rasyidi et al. [3] proposed a hybrid quantum–classical autoencoder (HQC-AE) framework for unsupervised net- work intrusion detection. Their approach integrates parame- terized quantum circuits within the autoencoder architecture to enhance feature compression and anomaly detection. The authors conducted a large scale experimental study exploring several quantum design choices, including quantum layer placement, measurement strategies, variational and non-variational for- mulations, and latent space regularization.

Experimen- tal results showed that well configured HQC autoencoders can match or sometimes outperform classical autoencoder- based approaches and demonstrate stronger generalization in zero-day attack scenarios, although the performance is sensitive to architectural design and quantum noise. Rath and Date [4] conducted a comparative analysis of several classical to quan- tum mapping techniques, including basis encoding, angle encoding, and amplitude encoding, to evaluate their impact on machine learning performance. The results showed that quantum embedding strategies can improve classification accuracy and F1 scores by enabling richer feature representations, although they may introduce additional computational overhead.

However, their work focuses primarily on general classification tasks and does not investigate intrusion detection scenarios or evaluate the impact of these embeddings across multiple quantum machine learning architectures. Most prior works focus on a single quantum model or embedding strategy, restrict experiments to binary classification tasks, or apply dimensionality reduction exclusively within classical pipelines. Furthermore, comprehensive comparisons between quantum and classi- cal models under identical preprocessing and evaluation settings remain limited, particularly for tabular cybersecurity datasets.

By explicitly integrating PCA-based dimensionality reduction with multiple quantum embedding strategies and benchmarking the proposed models against strong classical baselines, this study offers a comprehensive assessment of the practical benefits and limitations of QML-based intrusion detection systems under realistic NISQ constraints. METHODOLOGY In this section, we present the methodological framework adopted in this study, which integrates classical machine learning models with hybrid quantum-classical neural net- works (QNNs) and Quantum Support Vector Machines (QSVMs). To ensure computational feasibility given the simulation cost of quantum circuits, we used a representative subset corresponding to 20% of the full NSL-KDD dataset.

Missing values, although rare in the NSL-KDD dataset, were handled using mean or mode imputation depending on the feature type.

**Key Points**

- This measurement process connects quantum computation with classical optimization and enables practical learning within the constraints of current Noisy Intermediate Scale Quantum (NISQ) hardware.
- Traditional approaches typically rely on statistical mod- els, shallow classifiers, or feature engineering combined with dimensionality reduction methods such as Principal Component Analysis (PCA).
- The model is trained only on normal network traffic and detects intrusions based on reconstruction error.
- The framework was evaluated on benchmark intrusion detection datasets such as UNSW-NB15, NSL-KDD, and CIC-IDS2017.
- Their study examined the integration of quantum data embeddings with various classical models such as Logistic Regression, K-Nearest Neighbors, Support Vector Machines, and ensemble methods.
- Overall, existing studies demonstrate the potential of QML for anomaly and intrusion detection, but several important limitations remain.
- In contrast, the present work provides a unified and systematic evaluation of hybrid Quantum Neural Networks and Quantum Support Vector Machines for intrusion detec- tion.
- DATASET DESCRIPTION In this study, we utilized the widely used NSL-KDD benchmark dataset, a refined version of the original KDD’99 dataset, which is extensively employed for evaluating intru- sion detection systems (IDS) [6].
- The NSL-KDD dataset addresses several limitations of the KDD’99 dataset, such as the presence of redundant records and biased class distributions.
- This subset preserves the key statistical properties of the original distribution while significantly reducing the computational overhead required for training and evaluating quantum models.
- DATA PREPROCESSING Before applying dimensionality reduction and embedding techniques, classical preprocessing steps were performed to ensure data quality and consistency.

---

## Denial of Service (DoS), Probe, Remote to Local

**Overview**

Formally, the PCA transformation is defined as Z = XWk. where X denotes the standardized data matrix, Wk represents the matrix composed of the top-k eigenvectors of the covariance matrix, and Z is the projected dataset in the reduced feature space.

**Steps**

This balancing step reduces the risk of the Accuracy Paradox, where a classifier achieves high overall accuracy by favoring the majority class while failing to detect minority attack patterns [7]. These preprocessing steps ensure that the dataset is prop- erly conditioned for subsequent PCA-based dimensionality reduction and embedding within quantum machine learning pipelines. Prior studies have used PCA to identify compact feature subsets while preserving discriminative information [8], or combined it with classical classifiers to maintain performance under dimensionality constraints.

The theoretical foundations of PCA and its variance-based component selection are well documented in [9] and [10], Comparable preprocessing methodologies have been demonstrated to improve intrusion detection system performance by optimizing feature repre- sentation and lowering computational complexity [11]. It contains numerous heterogeneous features, many of which are redundant or weakly informative. PCA mitigates these issues by projecting the original feature space into a lower dimensional subspace that concentrates the variance within the first few principal TABLE 1.

Class distribution of the NSL-KDD dataset before and after balancing for binary classification. This reduces computational complexity and limits the influence of noisy or redundant features. In this work, PCA was applied to both binary and multi- class classification tasks.

Specifically, we considered k ∈{2, 4, 6, 8, 10} for Hybrid QNNs and classical baselines, while QSVM experiments were restricted to k.

**Example**

imbalance problem, we applied the Synthetic Minority Oversampling Technique (SMOTE), which increases the representation of minority classes such as R2L and U2R while maintaining comparability with the Normal class. DIMENSIONALITY REDUCTION USING PCA Principal Component Analysis (PCA) has been widely applied in intrusion detection research to address the high dimensionality of datasets such as NSL-KDD.

**Key Points for Revision**

- imbalance problem, we applied the Synthetic Minority Oversampling Technique (SMOTE), which increases the representation of minority classes such as R2L and U2R while maintaining comparability with the Normal class.
- This balancing step reduces the risk of the Accuracy Paradox, where a classifier achieves high overall accuracy by favoring the majority class while failing to detect minority attack patterns [7].
- DIMENSIONALITY REDUCTION USING PCA Principal Component Analysis (PCA) has been widely applied in intrusion detection research to address the high dimensionality of datasets such as NSL-KDD.
- Prior studies have used PCA to identify compact feature subsets while preserving discriminative information [8], or combined it with classical classifiers to maintain performance under dimensionality constraints.

---

## For binary classification, Figure 5 illustrates the explained

**Overview**

For multiclass classification, the corresponding PCA analysis is shown in Figure 6. The covariance matrix is defined as:. The retained variance ratio is defined as:.

where H2n denotes the 2n-dimensional Hilbert space associ- ated with an n-qubit quantum system. In this work, three commonly used embedding techniques are investigated: angle embedding, amplitude embedding, and Instantaneous Quantum Polynomial (IQP) embedding. where RY (xi) denotes the rotation operator RY (θ) =.

**Steps**

The projection matrix Wk is constructed from the eigenvectors corresponding to the top-k eigenvalues, preserving the maximum variance. QUANTUM DATA EMBEDDING After dimensionality reduction, the resulting classical feature vectors must be encoded into quantum states before being processed by a quantum circuit. This step, commonly referred to as quantum data embedding or quantum feature mapping, transforms classical information into a representation suitable for quantum computation.

By mapping classical data into high dimensional Hilbert spaces, quantum embeddings enable nonlinear feature transformations that can improve the expressive capability of quantum machine learning models. Let the classical feature vector be defined as x = (x1, x2, . . . , xn) ∈Rn. Different embedding strategies define different mappings between classical data and quantum states, resulting in varying circuit complexity and representational capacity.

Angle Embedding Angle embedding encodes classical features into the rotation angles of parameterized single-qubit gates. A common implemen- tation uses rotations around the Y axis, resulting in the following quantum state representation:. This encoding strategy produces shallow circuits with low gate complexity, making it suitable for noisy inter- mediate scale quantum (NISQ) devices [12].

However, because each feature independently controls a single- qubit rotation, the ability of angle embedding to capture complex feature relationships may be limited. Amplitude Embedding Amplitude embedding maps a normalized classical feature vector directly into the amplitudes of a quantum state.

**Key Points for Revision**

- QUANTUM DATA EMBEDDING After dimensionality reduction, the resulting classical feature vectors must be encoded into quantum states before being processed by a quantum circuit.
- This step, commonly referred to as quantum data embedding or quantum feature mapping, transforms classical information into a representation suitable for quantum computation.
- By mapping classical data into high dimensional Hilbert spaces, quantum embeddings enable nonlinear feature transformations that can improve the expressive capability of quantum machine learning models.
- where H2n denotes the 2n-dimensional Hilbert space associ- ated with an n-qubit quantum system.

---

## This method

**Explanation**

using only n qubits, providing an exponentially compact representation of classical data. However, preparing such states generally requires complex state preparation circuits with deeper gate sequences, which may intro- duce noise and training difficulties on current quantum hardware [13], [14]. IQP Embedding Instantaneous Quantum Polynomial (IQP) embedding constructs expressive feature maps using commut- ing diagonal operators that introduce nonlinear phase relationships between classical features.

The circuit typically consists of an initial layer of Hadamard gates followed by data dependent phase operations.

---

## The encoded quantum state

**Overview**

Here, Zi represents the Pauli-Z operator acting on qubit i, while ZiZj introduces entanglement between pairs of qubits. Evaluating their impact is therefore essential for understand- ing how quantum feature maps influence the performance of quantum machine learning models for intrusion detection tasks.

**Steps**

where the feature dependent unitary operator is defined UIQP(x) = exp xiZi + i<j xixjZiZj. These interactions allow IQP embedding to capture nonlinear correlations between classical features in the quantum Hilbert space, thereby improving the expressivity of quantum kernel methods [15], [16]. Each embedding strategy presents different trade-offs in terms of circuit depth, expressivity, and hardware feasibility.

QUANTUM NEURAL NETWORK ARCHITECTURE The Hybrid Quantum Neural Network (HQNN) implemented in this work follows a variational quantum circuit paradigm that integrates classical neural processing with quantum feature transformation. Input network traffic features are first reduced using PCA and processed by a classical fully connected layer. The resulting quantum state is then transformed through layers of trainable single qubit rotations and entangling gates forming a variational ansatz parameterized by θ.

The variational quantum circuit (ansatz) used in this work follows a hardware-efficient design composed of alternating layers of parameterized single-qubit rotations and entangling operations. These are followed by entangling operations implemented the Controlled-NOT (CNOT) gates arranged in a linear topology, where each qubit is entangled with its nearest neighbor.

**Key Points for Revision**

- Here, Zi represents the Pauli-Z operator acting on qubit i, while ZiZj introduces entanglement between pairs of qubits.
- These interactions allow IQP embedding to capture nonlinear correlations between classical features in the quantum Hilbert space, thereby improving the expressivity of quantum kernel methods [15], [16].
- Evaluating their impact is therefore essential for understand- ing how quantum feature maps influence the performance of quantum machine learning models for intrusion detection tasks.
- The variational quantum circuit (ansatz) used in this work follows a hardware-efficient design composed of alternating layers of parameterized single-qubit rotations and entangling operations.

---

## Figures 7–9, to balance expressivity and trainability under

**Overview**

This explicit specification ensures that the proposed HQNN architecture can be directly reproduced across different quantum machine learning frameworks. Quantum measurements produce expectation values that are forwarded to a classical post-processing layer (FC2), which outputs the final binary or multiclass prediction. Quantum circuit representation of angle embedding where classical features control the rotation angles of RY gates applied to qubits initialized in the state |0⟩.

Conceptual quantum circuit for amplitude embedding, where a classical vector x is encoded into the amplitudes of a quantum state using a state preparation unitary U(x). Quantum circuit representation of the IQP embedding feature map consisting of Hadamard gates, data dependent phase rotations, and entangling interactions between qubits. The complete circuit structures corresponding to the embedding strategies and variational layers are illustrated in Figures 7, 8, and 9, ensuring full reproducibility of the proposed quantum models.

where |ψ(z, θ)⟩denotes the quantum state after embedding and variational transformations, ˆO is the measurement operator, and f (·) represents a classical decision function. QUANTUM SUPPORT VECTOR MACHINE In addition to the QNN architecture, this work also evaluates a Quantum Support Vector Machine (QSVM), which leverages quantum kernel methods for classification. After classical preprocessing and PCA-based dimensional- ity reduction, feature vectors are encoded into quantum states using the selected embedding circuits.

Instead, the quantum circuit implicitly computes kernel values by evaluating overlaps between quantum states. where |φ(z)⟩represents the quantum state generated by the embedding circuit. In practice, the quantum kernel is estimated using a fidelity-based approach implemented via the adjoint method.

Due to the quadratic complexity of kernel evalua- tion, a subset of approximately 1000 samples is used to ensure computational feasibility. The number of measurement shots is fixed to 1024 to balance estimation accuracy and computational cost. The resulting kernel matrix is used within a classical Sup- port Vector Machine (SVM) classifier with a precomputed kernel.

IMPLEMENTATION DETAILS AND REPRODUCIBILITY To ensure full reproducibility of the proposed framework, all experiments were implemented using the PennyLane quantum machine learning library integrated with PyTorch for hybrid optimization. All experiments were conducted on a classical computing environment with fixed random seeds to ensure reproducibil- ity. The complete implementation, including preprocessing scripts, model architectures, hyperparameters, and evaluation pipelines, is publicly available at:.

**Key Points**

- This architecture is inspired by hardware-efficient ansätze commonly used in variational quantum algorithms, enabling compatibility with near-term quantum devices.
- Specifically, measurements are performed using Pauli- Z operators on each qubit, and the resulting expectation values are used inputs the classical output layer.
- Specifically, for two input vectors zi and zj, the kernel is computed by applying the embedding circuit to zi followed by the adjoint (inverse) embedding of zj, and measuring the probability of returning to the all-zero state:.
- This approach enables efficient estimation of state overlap without explicitly computing inner products in Hilbert space.
- Kernel computation is performed using batched parallel evaluation to accelerate simulation, and all circuits are executed on the lightning.qubit simulator backend.

---

## Algorithm 1 presents the detailed training procedure of the

**Steps**

BASELINE MODELS AND EVALUATION PROTOCOL To evaluate the effectiveness of the proposed QML frame- work, the HQNN and QSVM models are compared against several classical baselines, including Support Vector Machines with radial basis function kernels, Random Forests, and classical neural networks. All models are trained and evaluated using identical preprocessing steps, PCA configurations, and dataset splits to ensure a fair comparison. The dataset is divided into training and testing sets using an 80/20 split, and hyperparameters for classical models are selected using cross validation on the training data.

Model performance is evaluated using standard clas- sification metrics including accuracy, precision, recall, and F1-score.

---

## Encode Z into quantum states

**Overview**

NISQ CONSTRAINTS AND COMPUTATIONAL CONSIDERATIONS The proposed framework operates under NISQ-era lim- itations, including restricted qubit counts, circuit noise, and limited coherence times. Quantum simulations exhibit significantly higher compu- tational cost compared to classical models, particularly for QSVM kernel estimation, which scales quadratically with the number of samples. These constraints highlight the importance of balancing expressivity and computational feasibility when designing QML-based intrusion detection systems.

RESULTS AND DISCUSSION In this section, we present the performance evaluation of the proposed QML-based intrusion detection models. In addition, we analyze the impact of quantum embedding strategies and PCA-based dimensionality reduction. Specifically, this study focuses on: (i) comparing two major QML paradigms (variational Quantum Neural Net- works and quantum kernel-based QSVM), (ii) analyzing the impact of different quantum embedding strategies (angle, amplitude, IQP), and (iii) evaluating the role of PCA-based dimensionality reduction under NISQ constraints.

To ensure methodological consistency and fair compari- son, all models are implemented within the same pipeline, using identical preprocessing, feature spaces, and evaluation protocols. coders and QSVDD-based methods have demonstrated promising results, they rely on fundamentally different learning paradigms (unsupervised or reconstruction-based objectives), making direct comparison non-trivial without introducing additional experimental variables. Instead, this work aims to provide a focused and reproducible evaluation of supervised hybrid QML architectures for intrusion detection.

BINARY INTRUSION DETECTION RESULTS This section reports the performance of the proposed hybrid Quantum Machine Learning models for binary intrusion detection (Normal vs. To maintain clarity and conciseness, we present results only for the best performing configurations within each model family: Hybrid Quantum Neural Networks (H-QNN), Quantum Support Vector Machines (QSVM), and classical baselines. All models are evaluated under identical prepro- cessing pipelines, PCA configurations, and train-test splits.

Among classical approaches, the Random Forest classifier achieves the strongest baseline per- formance, benefiting from ensemble learning and robustness to feature noise. Kernel-based SVMs and classical neural networks exhibit competitive accuracy but show greater sensitivity to the choice of PCA dimensionality. The H-QNN-based intrusion detection system achieves performance comparable to, and in certain configurations slightly exceeding, the best classical baselines.

Notably, the H-QNN demonstrates strong generalization despite operating on a reduced feature space, indicating that the quantum embedding and variational circuit effectively capture dis- criminative patterns relevant to intrusion detection. This observation suggests that hybrid quantum-classical models can compensate for aggressive dimensionality reduction through expressive quantum feature representations. While its absolute accuracy remains close to that of the best performing H- QNN configuration, the QSVM exhibits stable behavior across PCA settings, highlighting the robustness of quan- tum kernel-based methods in binary intrusion detection tasks.

Although overall accuracy values appear similar, the distribution of errors reveals meaningful differ- ences. The H-QNN with amplitude embedding achieves the lowest false negative rate, indicating improved sensitivity to attack traffic. The Random Forest baseline, while competitive in overall accuracy, exhibits a slightly higher false positive rate, potentially leading to increased false alarms in practical deployments.

The QSVM demonstrates balanced classi- fication behavior, further confirming the robustness of quantum kernel-based approaches when operating on reduced dimensional feature representations. Angle embedding consis- tently yields stable results with shallow circuits and relatively low training overhead, making it particularly suitable for NISQ constrained settings. IQP embedding offers enhanced expressivity through entanglement and nonlinear phase interactions, leading to improved perfor- mance in several configurations, particularly for QSVM models.

Confusion matrices of the best-performing quantum and classical models on the NSL-KDD binary classification task. Overall, the binary intrusion detection results demonstrate that hybrid QML models can achieve detection performance comparable to strong classical baselines while operating in significantly reduced feature spaces. The H-QNN, in par- ticular, benefits from variational quantum circuits that enable flexible nonlinear decision boundaries under NISQ constraints.

MULTICLASS INTRUSION DETECTION RESULTS This section evaluates the performance of quantum and classical models on the multiclass intrusion detection task, where network traffic is categorized into five classes:. classification, this task presents a higher level of complexity due to severe class imbalance and overlapping feature distributions among attack categories. The Hybrid QNN demonstrates balanced performance across classes, achieving competitive macro-F1 scores despite operating in a reduced dimensional feature space.

This behavior suggests that the variational quantum circuit combined with quantum embedding improves the model’s ability to capture subtle decision boundaries associated with minority attack patterns. overall accuracy differences appear moderate, the distribution of errors across minority classes reveals meaningful distinc- tions. The H-QNN with amplitude embedding demonstrates improved detection of R2L and U2R attacks, reducing false negatives compared to classical baselines.

The improved recall observed for these categories suggests that quantum-enhanced feature representations may capture subtle structural patterns that are not fully exploited by classical ensemble methods. The Random Forest model, although competitive in overall accuracy, exhibits increased misclassification between Probe and DoS categories, reflecting the difficulty of separating closely related traffic behaviors under skewed distributions. Aggressive PCA reduction negatively affects classical clas- sifiers by removing discriminative information required to separate closely related attack types.

Quantum models, particularly QNNs, exhibit greater resilience to dimension- ality reduction, maintaining stable performance even with a limited number of principal components. Among the embedding strategies, IQP embedding con- sistently improves multiclass discrimination by introducing entanglement induced nonlinear correlations between fea- tures. While classical ensemble methods remain effective in terms of raw accuracy, quantum models demonstrate improved robustness in handling class imbal- ance and complex attack distributions.

In particular, the Hybrid QNN shows promise as a scalable and expressive model for fine grained intrusion categorization under NISQ constraints. COMPREHENSIVE DISCUSSION AND INTERPRETATION Taken together, the binary and multiclass experiments provide a coherent view of the capabilities and current limitations of hybrid quantum machine learning for intrusion detection. First, in terms of predictive performance, both H-QNN and QSVM models achieve results comparable to strong classical baselines across the evaluated metrics.

In the binary classification setting, the quantum models obtain accuracy and F1-scores that are competitive with Random Forest and RBF-SVM classifiers. Examination of the confusion matrices indicates that the H-QNN maintains a balanced distribution between correctly detected attacks and correctly identified normal traffic, suggesting that the model does not overly favor either class during optimization. This behavior suggests that variational quantum circuits, through entanglement and nonlinear feature transformations in Hilbert space, may capture higher-order correlations among features that are not easily exploited by shallow classical models operating on compressed inputs.

This observation suggests that quantum feature embeddings may help mitigate part of the information loss introduced by classical dimensionality reduction by map- ping compressed feature vectors into richer representations within a high dimensional Hilbert space.

**Key Points**

- The primary objective of this work is not to provide an exhaustive benchmark across all existing quantum intrusion detection systems, but rather to perform a controlled and systematic analysis of hybrid quantum machine learning design choices within a unified framework.
- Therefore, incorporating such models within the current framework would require a substantial redesign of the experimental protocol, which falls outside the scope of this study.
- A comprehensive benchmark including heterogeneous quantum IDS paradigms is identified as an important direction for future research.
- The QSVM model also achieves competitive results, particularly when combined with expressive embedding strategies such as amplitude encoding.
- In intrusion detection scenarios, minimizing false negatives is critical because undetected attacks pose significant security risks.
- Amplitude embedding provides compact state representations but introduces increased cir- cuit depth, which may affect trainability.
- These findings reveal an important trade-off between cir- cuit complexity and classification performance, emphasizing the importance of embedding selection when deploying QML-based intrusion detection systems on near term quan- tum hardware.
- Although classical ensemble methods such as Random Forest remain highly competitive, the observed per- formance of H-QNN and QSVM models provides empirical evidence that QML constitutes a viable alternative modeling paradigm for binary intrusion detection.
- Angle embedding remains computationally efficient and stable, while amplitude embedding provides compact encodings at the cost of increased circuit depth.
- These findings suggest that QML-based IDS architectures are especially well suited for multiclass intrusion detection tasks, where the ability to model high order feature interac- tions and nonlinear class boundaries is critical.
- This balance is particularly important in intrusion detection scenarios, where both missed attacks and excessive false alarms can degrade operational usability.
- While classical ensemble methods remain highly competitive in terms of overall accuracy, the Hybrid QNN exhibits improved stability in recognizing minority attack categories such as R2L and U2R, which are known to be difficult classes in the NSL-KDD dataset.
- Because near-term quantum circuits are constrained by the number of available qubits, PCA is used to project the original feature space into a lower dimensional representation.

---

## KDD’99 dataset, it may not fully reflect the characteristics

**Overview**

Consequently, while the results provide valuable insights into the behavior of hybrid quantum-classical models, further evaluation on more recent intrusion detection datasets would be necessary to confirm the generalizability of the proposed approach in real-world environments. QSVM models require the evaluation of quantum kernel matrices whose complexity grows quadratically with the number of training samples, leading to longer training times compared with classical classifiers. While the circuits remain compatible with the depth limitations of current NISQ devices, scalability to very large datasets is currently constrained by simulation costs and limited qubit resources.

Instead, the findings provide empirical evidence that hybrid quantum- classical architectures can achieve competitive performance for intrusion detection tasks when carefully designed with suitable embeddings and circuit structures. In particular, the results indicate that quantum models can remain robust under dimensionality constraints and class imbalance, two conditions commonly encountered in cybersecurity datasets. The observed stabil- ity across PCA configurations and the improved recognition of minority attack categories motivate further investigation of quantum-enhanced IDS architectures on larger datasets and, ultimately, on real quantum hardware.

Consequently, hybrid quantum machine learning should currently be viewed not as a replacement for classi- cal intrusion detection systems, but as a complementary modeling paradigm whose potential advantages emerge in high-complexity classification problems characterized by nonlinear feature interactions and constrained representa- tional spaces. SYSTEMS From a practical cybersecurity perspective, the results suggest that hybrid quantum–classical models may offer advantages in scenarios where feature dimensionality must be constrained while preserving complex feature interactions. In operational intrusion detection systems, dimensionality reduction is often required to ensure real-time processing and manageable model complexity.

The experimental results indicate that quantum embeddings combined with variational circuits can maintain competitive predictive performance even under aggressive feature compression. While these methods have demonstrated promising results, a direct comparison would require unified evaluation protocols and consistent preprocessing pipelines. Establish- ing such a standardized benchmarking framework remains an open challenge in quantum cybersecurity research.

Moreover, the absence of standardized benchmarks and reproducible implementations for many recent QML-based IDS approaches further complicates fair comparison. In con- trast, this work emphasizes reproducibility by providing a fully open-source implementation and controlled experimen- tal design. classical intrusion detection datasets significantly exceeds the number of qubits available on present-day quantum hardware.

Second, quantum circuits employed in this work are shallow by design to mitigate decoherence and gate noise [18], [19]. While this improves trainability and execution feasibility, it inherently limits the expressive power of the quantum models, particularly for complex multi-class intrusion patterns. Deeper variational circuits or more expressive embeddings could potentially yield better performance but are currently impractical on NISQ devices.

Finally, training hybrid quantum–classical models remains computationally expensive due to repeated circuit evalu- ations during optimization [22]. This limits large scale hyperparameter exploration and restricts the applicability of QML models in real-time intrusion detection scenarios under current hardware constraints. From a scalability perspective, the computational complex- ity of QSVM kernel estimation grows quadratically with the number of training samples, while variational circuit training in QNNs requires iterative evaluations that scale with both circuit depth and dataset size.

These constraints highlight the need for more efficient quantum kernel approximations, circuit compression techniques, and hybrid acceleration strategies to enable large-scale deployment. In addition, the present study focuses exclusively on supervised hybrid quantum learning paradigms (QNN and QSVM) under a unified experimental framework. Establishing standardized and reproducible benchmarking across heterogeneous QML paradigms remains an open challenge in the field.

CONCLUSION AND FUTURE WORK This paper presented a controlled and reproducible study of hybrid Quantum Machine Learning for intrusion detection, focusing on the integration of Quantum Neural Networks (QNN) and Quantum Support Vector Machines (QSVM) within a unified framework. Unlike prior works that typically evaluate a single quantum model or rely on heterogeneous experimental settings, this study systematically analyzes the interaction between quantum embeddings, dimension- ality reduction, and model architectures under consistent preprocessing and evaluation protocols. The findings suggest that QML models are not intended to replace classical IDS approaches in the near term, but rather to complement them in hybrid pipelines where dimensionality is controlled and interpretability is prioritized.

Third, we will investigate quantum-native dimensionality reduction and feature encoding techniques to reduce reliance on classi- cal preprocessing. Finally, the integration of noise-aware training, error mitigation strategies, and execution on real quantum hardware will be explored to bridge the gap between simulation and deployment. Damiani, ‘‘Hybrid quantum-classical autoencoders for unsupervised network intrusion detec- tion,’’ 2025, arxiv: 2512.05069.

Date, ‘‘Quantum data encoding: A comparative analysis of classical-to-quantum mapping techniques and their impact on machine learning accuracy,’’ EPJ Quantum Technol., vol. Lebdjiri, ‘‘Exploring the capabilities and limitations of VQC and QSVC for sentiment analysis on real-world and synthetic datasets,’’ in New Trends in Database and Information Systems.

**Key Points**

- Similarly, the training of variational quantum circuits in the Hybrid QNN involves iterative parameter optimization and repeated circuit evaluations on simulators.
- It is therefore important to clarify that the results presented in this study do not claim a definitive quantum advantage in the strict computational complexity sense.
- Overall, the experimental results demonstrate that QNN and QSVM models constitute viable alternatives to classical intrusion detection approaches in scenarios where feature dimensionality must be reduced and complex feature interac- tions remain important for classification.
- This property may be particularly valuable in resource- constrained environments such as edge networks, IoT infrastructures, or distributed monitoring systems where computational efficiency and compact feature representations are critical.
- While current NISQ hardware limitations prevent immediate deployment of large-scale quantum IDS, the proposed hybrid framework provides a conceptual pathway for integrating quantum-enhanced feature representations into future cybersecurity pipelines as quantum hardware continues to mature.
- In addition, it is important to note that several recent quan- tum intrusion detection approaches, such as hybrid quantum autoencoders and quantum data description models, operate under different learning paradigms and optimization objec- tives.
- LIMITATIONS AND NISQ CONSTRAINTS Despite the encouraging performance achieved by the pro- posed QML-based IDS, several limitations remain, primarily related to the constraints of current Noisy Intermediate Scale.
- This necessitates aggressive dimensionality reduction, such as PCA, which may discard fine grained feature interactions relevant to certain attack classes.
- Although simulators enable controlled evaluation and scal- ability analysis, they do not fully capture hardware specific noise sources, such as crosstalk, readout errors, and device calibration drift [20].
- As a result, performance on actual quantum processors may degrade without additional error mitigation strategies [21].
- Overall, these limitations reflect the current state of quantum technology rather than fundamental shortcomings of the proposed methodology.
- Alternative quantum intrusion detection approaches, such as hybrid quan- tum autoencoders and quantum data description methods, fol- low fundamentally different unsupervised or reconstruction- based learning strategies.
- As a result, direct comparison within the same pipeline would require significant modifi- cations to the training objectives and evaluation protocols.
- This design-oriented perspective enables a clearer understanding of the practical trade-offs that govern QML performance in cybersecurity applications.
- From a quantum perspective, the study highlights that the choice of data embedding and circuit architecture plays a critical role in determining classification performance under NISQ constraints.
- It is important to note that the evaluation is conducted on the NSL-KDD dataset, which, although widely used, may not fully capture modern network traffic characteristics.
- First, a comprehensive comparative evaluation including heterogeneous quantum intrusion detection mod- els, such as hybrid quantum autoencoders and quantum data description approaches, will be conducted under a unified benchmarking framework.
- As quantum hardware continues to mature, the pro- posed methodology provides a reproducible and extensible benchmark for assessing the realistic potential of Quantum Machine Learning in cybersecurity applications.
- Overall, this work provides a reproducible and systemati- cally controlled foundation for future research in quantum- enhanced intrusion detection, with particular emphasis on understanding the practical trade-offs of QML under realistic NISQ constraints.

---

## Shlens, ‘‘A tutorial principal component analysis,’’

**Overview**

C. da Rocha, and L.

**Steps**

Costa, ‘‘Principal component analysis: A natural approach to data exploration,’’ 2018, arXiv:1804.02502. prompt intrusion detection in SDN networks,’’ J. Cruz-Aceves, and J.

Ruiz-Pinales, ‘‘Quantum angle encoding with learnable rotation applied to quantum-classical convolutional neural networks,’’ Appl. Soft Comput., vol. Vasilakos, ‘‘Quantum machine learning: Exploring the role of data encoding techniques, challenges, and future directions,’’ Mathematics, vol.

Patel, ‘‘Enqode: Fast amplitude embedding for quantum machine learning using classical data,’’ 2025, arXiv:2503.14473. Killoran, ‘‘Quantum machine learning in feature Hilbert spaces,’’ Phys. Wild, ‘‘Importance of kernel bandwidth in quantum machine learning,’’ Phys.

Preskill, ‘‘Quantum computing in the NISQ era and beyond,’’ Quantum, vol. Lloyd, ‘‘Quantum machine learning,’’ Nature, vol. Coles, ‘‘Variational quantum algorithms,’’ Nature Rev.

Gambetta, ‘‘Hardware-efficient variational quantum eigensolver for small molecules and quantum magnets,’’ Nature, vol. Gambetta, ‘‘Error mitigation for short- depth quantum circuits,’’ Phys. Wiebe, ‘‘Circuit-centric quantum classifiers,’’ Phys.

RAID ANIS KERKATOU received the B.S. degree in computer science and the M.Sc. degree in artificial intelligence and its application from the University of Mujahid Abdelhafid Boussouf, Mila, Algeria. He is currently pursuing the Ph.D. degree in artificial intelligence, with a research focus on quantum machine learning (QML) and cybersecurity. His research interests include on the development of hybrid quantum- classical learning frameworks, including quantum neural networks (QNNs), quantum support vector machines (QSVMs), and variational quantum algorithms, for advanced intrusion detection systems and network security applications.

He is particularly interested in leveraging quantum feature representations and optimization techniques to enhance detection perfor- mance in high-dimensional and complex data environments. In addition, he investigates quantum reinforcement learning (QRL) for adaptive and intelligent cyber-defense strategies. His broader research interests include quantum optimization, dimensionality reduction techniques, and the integration of emerging arti- ficial intelligence paradigms into real-world, and data-driven cybersecurity systems.

HACENE BELHADEF received the Ph.D. degree in computer science from the Faculty of Engineering, University Fréres Mentouri Constantine 1, in 2010, and the HDR-Habilitation degree, in 2013. He is currently a Professor with the Faculty of New Information and Communication.

**Example**

His work also extends to computer vision applications for disaster management, including semantic segmentation and object detection for post-disaster damage assessment using datasets, such as FloodNet.

**Key Points for Revision**

- Costa, ‘‘Principal component analysis: A natural approach to data exploration,’’ 2018, arXiv:1804.02502.
- Ruiz-Pinales, ‘‘Quantum angle encoding with learnable rotation applied to quantum-classical convolutional neural networks,’’ Appl.
- Vasilakos, ‘‘Quantum machine learning: Exploring the role of data encoding techniques, challenges, and future directions,’’ Mathematics, vol.
- Patel, ‘‘Enqode: Fast amplitude embedding for quantum machine learning using classical data,’’ 2025, arXiv:2503.14473.

---

## Technologies, University of Constantine 2-Abdelhamid Mehri, where he

**Overview**

Belhadef is an Active Member of the international scientific community.

**Steps**

teaches undergraduate and graduate courses, supervises engineer, and master’s and Ph.D. students. Previously, he was the Head of Pedagogy and a Postgraduate Studies, where he was responsible for curriculum planning, quality assurance of academic programs, and coordination of graduate education. More recently, he was the Head of the Digital Transformation Department, contributing to strategic initiatives related to digital infrastruc- ture, academic innovation, and institutional modernization.

His academic activities include course development, curriculum coordination, student mentoring, and active participation in institutional and funded research projects. Through his research, teaching, leadership, and service activities, he contributes to the advancement of higher education and scientific research at both national and international levels. His research interests include quantum computing and quantum machine learning, as well as data mining, natural language processing, artificial intelligence, and machine learning.

His research addresses both theoretical foundations and applied solutions in advanced computational systems, with a particular emphasis on emerging quantum technologies. AICHA EUTAMENE received the M.S. degree in computer science from University Fréres Mentouri Constantine 1, Algeria, in 2009, the Ph.D. degree in computer science from the University of Constantine 2-Abdelhamid Mehri, Algeria, in 2016, and the HDR-Habilitation degree, in February 2026.

**Key Points for Revision**

- Previously, he was the Head of Pedagogy and a Postgraduate Studies, where he was responsible for curriculum planning, quality assurance of academic programs, and coordination of graduate education.
- More recently, he was the Head of the Digital Transformation Department, contributing to strategic initiatives related to digital infrastruc- ture, academic innovation, and institutional modernization.
- His academic activities include course development, curriculum coordination, student mentoring, and active participation in institutional and funded research projects.

---

## 1. Her research interests include natural language processing, machine

**Definition**

Stefanova is a member of ACM.

**Explanation**

learning, bioinformatics, quantum computing, and applications of artificial intelligence in computational biology. SVETLANA PETROVA STEFANOVA received the M.Sc. degree in computer science and the Ph.D. degree from the University of Ruse ‘‘Angel Kanchev,’’ Ruse, Bulgaria, in 1989 and 2003, respectively. Since 1990, she has been a Teacher with the Department of Electrical and Computer Engineering, University of Ruse ‘‘Angel Kanchev.’’ She has been a CEO of FAAC Bulgaria, Ruse, since 1995.

Her research interests include machine learning, intelligent systems, and computer graphics systems.

## Key Takeaways

- Received 29 April 2026, accepted 11 May 2026, date of publication 14 May 2026, date of current version 26 May 2026.
- Quantum Machine Learning (QML) has recently emerged as a promising paradigm by leveraging quantum feature spaces and hybrid quantum–classical optimization.
- Measurement collapses a quantum state into a classical outcome, with probabilities determined according to the Born rule.
- These layers introduce nonlinear transfor- mations and correlations among qubits, enabling the circuit to learn complex decision boundaries.
- Formally, the PCA transformation is defined as Z = XWk.
- where H2n denotes the 2n-dimensional Hilbert space associ- ated with an n-qubit quantum system.
- The circuit typically consists of an initial layer of Hadamard gates followed by data dependent phase operations.
- Here, Zi represents the Pauli-Z operator acting on qubit i, while ZiZj introduces entanglement between pairs of qubits.
- where |ψ(z, θ)⟩denotes the quantum state after embedding and variational transformations, ˆO is the measurement operator, and f (·) represents a classical decision function.
- This unified evaluation protocol allows a transparent comparison between classical and quantum approaches for both binary and multiclass intrusion detection tasks.
- Apply variational quantum circuit Measure expectation values Compute loss Update parameters.
- Similarly, the training of variational quantum circuits in the Hybrid QNN involves iterative parameter optimization and repeated circuit evaluations on simulators.
- His work also extends to computer vision applications for disaster management, including semantic segmentation and object detection for post-disaster damage assessment using datasets, such as FloodNet.
- Belhadef is an Active Member of the international scientific community.
- learning, bioinformatics, quantum computing, and applications of artificial intelligence in computational biology.

> **Note:** Some parts of this summary could not be fully verified against the source. Review sections marked with ⚠ for accuracy.