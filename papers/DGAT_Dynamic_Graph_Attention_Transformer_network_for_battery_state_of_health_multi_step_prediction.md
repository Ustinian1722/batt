# DGAT: Dynamic Graph Attention-Transformer network for battery state of health multi-step prediction
**Lei Wang**¹, Wei Zhang¹,⁎, Wei Li¹, Xue Ke³
¹ Infocomm Technology Cluster, Singapore Institute of Technology, 828608, Singapore
² Institute of Nuclear and New Energy Technology, Tsinghua University, Beijing, 100084, China
³ School of Electrical Engineering and Automation, Wuhan University, Wuhan, 430072, China

⁎ Corresponding author.
E-mail address: wei.zhang@singaporetech.edu.sg (W. Zhang)

## ARTICLE INFO
Handling editor: X Ou
Keywords: State of health prediction; Dynamic graph attention-transformer; Spatiotemporal dependencies; Battery health monitoring; Graph attention network

## ABSTRACT
State of health (SOH) prediction is crucial for battery health monitoring, as it relies on accurate measurement and analysis of charge–discharge data. Existing studies have shown that AI models considering spatiotemporal dependencies contribute to accurate SOH prediction. However, their performance in multi-step prediction—where SOH is predicted across multiple future cycles—remains limited. To enhance model expressiveness and improve SOH multi-step prediction, we propose the Dynamic Graph Attention-Transformer (DGAT), which integrates spatial feature extraction via graph attention networks, temporal modeling via Transformers, and adaptive fusion. Battery health data is represented as a dynamic graph, in which time windows within each cycle are treated as individual nodes, preserving intra-cycle degradation patterns and capturing inter-cycle dependencies. When evaluated on the MIT battery dataset containing 124 LiFePO4 batteries, DGAT achieved RMSEs of 0.572 %, 0.601 %, and 0.677 % for SOH prediction at 10, 15, and 20 cycles, respectively, outperforming existing benchmarks. Ablation studies validate the effectiveness of the spatial, temporal, and fusion components in enhancing multi-step prediction reliability. These results demonstrate the capability of DGAT in processing battery sensor data and highlight its potential as a robust solution for SOH prediction in battery management systems.

## 1. Introduction
Lithium-ion batteries (LIBs) have become the preferred choice for electric vehicles (EVs), portable electronic devices, and large-scale energy storage systems due to their high energy density, long cycle life, and stable performance [1]. However, with prolonged usage, the performance of LIBs gradually deteriorates, affecting the reliability and safety of devices and potentially leading to economic losses [2]. Consequently, accurately predicting the state of health (SOH) of LIBs is critically important. SOH is an indicator that measures the current capacity of a battery relative to its initial rated capacity, usually expressed as a percentage, to describe the degree of battery degradation [3]. It is generally accepted that when a battery’s capacity falls below 80 % of its initial value, it can no longer serve EVs and must be retired to avoid safety risks. Accurate SOH prediction is an essential function of battery management systems (BMS) [4]. Unfortunately, SOH cannot be directly measured. Typically, only a few variables such as voltage, current, and temperature can be directly monitored, and SOH must be predicted from these measurements. Therefore, achieving more accurate and efficient SOH prediction remains a significant challenge.

Moreover, most existing methods focus on single-step SOH prediction, which only predicts the battery’s health state at the next cycle. However, in practical applications such as preventive maintenance, life-cycle planning, and early fault warning, it is essential to understand the degradation trend over multiple future cycles. Therefore, multi-step SOH prediction (also referred to as forecasting in battery prognostics and health management), which aims to predict the battery’s health status across several future time steps, is increasingly gaining attention due to its higher practical value and decision-making relevance.

In recent years, SOH prediction has been extensively studied and can be broadly categorized into coulomb counting, model-based, and data-driven approaches [5,6]. The coulomb counting method predicts battery capacity degradation by measuring the charging and discharging currents to calculate the cumulative charge [7]. Although the principle is straightforward, its accuracy is highly susceptible to current measurement errors and often relies on complete charge-discharge cycles, which are uncommon under real-world operating conditions. Model-based methods predict SOH by constructing mathematical models of batteries and adjusting model parameters using real-time measurement data [8]. These models typically include equivalent circuit models (ECMs) [9] and electrochemical models [10]. The strength of model-based approaches lies in their ability to dynamically adapt to changes in battery states by updating model parameters in real time, thereby enhancing prediction accuracy. For example, Kalman filters [11] and particle filters [12] are commonly used to achieve adaptive parameter adjustments. However, despite their theoretical potential for high accuracy, the computational complexity and dependency on precise model formulations can pose challenges for practical applications.

Data-driven methods can overcome the challenges associated with building precise mathematical models, making them a promising alternative for SOH prediction. Such approaches include both shallow and deep machine learning. Yang et al. [13] employed a particle swarm optimization-least square support vector regression (PSO-LSSVR) approach for SOH prediction of LIBs, integrating the global optimization capabilities of PSO to enhance the performance of LSSVR. Richardson et al. [14] proposed a Gaussian process regression-based method, GP-ICE, for in situ capacity prediction of LIBs using voltage measurements during short periods of galvanostatic operation. This approach eliminates the need for differential processing of voltage-time data, avoiding issues such as amplified noise and restrictive voltage measurement ranges required by incremental capacity and differential voltage methods. Pan et al. [15] applied a gradient boosting decision tree algorithm for SOH prediction of LIBs, utilizing a two-stage transformation feature extraction method that combines singular spectrum analysis and fast Fourier transform to extract time-domain and frequency-domain features from battery data. However, shallow machine learning methods may struggle to capture the complex nonlinear relationships between health features (HFs) and SOH due to limitations in feature extraction techniques.

SOH prediction is a predictive modeling task that benefits significantly from the application of deep learning techniques. These techniques enable an efficient end-to-end process, transitioning from raw battery data to SOH prediction results. Deep learning-based methods are better suited for modern battery health management systems, as they generally eliminate the need for manual feature extraction and excel at capturing complex nonlinear relationships. The design of a deep SOH prediction model should emphasize the representation of HF data. Data representations are typically categorized as time series, text, image, or graphics. Most existing SOH prediction models rely on time series and image representations. Time-series methods predominantly utilize recurrent neural networks (RNNs), such as long short-term memory (LSTM) and gated recurrent units (GRU), while image-based methods often leverage convolutional neural networks (CNNs). Zhu et al. [16] proposed the sparse self-attention transformer (SSAT), which integrates multi-timescale feature fusion and dilated causal convolutions to effectively capture long-range temporal dependencies in SOH prediction. However, their model primarily focuses on temporal dynamics and overlooks spatial correlations among heterogeneous HFs such as voltage, current, and temperature. Building on this idea, Zhang et al. [17] introduced an improved Transformer architecture that incorporates dilated causal convolutions and anomaly correction techniques to enhance predictive performance. Nevertheless, their method also relies solely on sequential 1D features and does not explicitly address cross-feature spatial dependencies. Chen et al. [18] introduced an image-based learning approach using an improved vision transformer (VIT) network to process HFs derived from battery data and ECM parameters. Despite its strengths, transforming sequential or temporal data into fixed spatial representations risks losing critical time-series information necessary for understanding battery degradation dynamics. Furthermore, representing data as images may fail to capture intricate spatial correlations and the complex physical interactions among HFs. To overcome this limitation, Huang et al. [19] proposed a spatio-temporal attention neural network that integrates multimodal feature fusion and captures both bidirectional temporal dependencies and spatial correlations among extracted features. Their model achieves superior performance on real-world electric vehicle datasets by leveraging a refined feature pool and a bidirectional attention mechanism. However, their approach depends on handcrafted preprocessing pipelines and lacks the flexibility of end-to-end graph-based representations, which may hinder generalization to more diverse or unstructured battery datasets.

Graph neural networks (GNNs) have emerged as a promising tool for SOH prediction of LIBs, addressing limitations in traditional time-series and image-based methods. Graphs provide a natural representation for capturing the intricate spatial and temporal relationships inherent in battery data. By leveraging graph structures, GNNs can model complex interdependencies and enable efficient feature learning, making them particularly suited for battery health monitoring [20,21]. Recent research has explored graph-based frameworks tailored for SOH prediction. Yao et al. [22] developed CL-GraphSAGE, which combines CNNs, LSTM networks, and GraphSAGE to jointly model temporal dynamics and spatial interdependencies among HFs. He et al. [23] introduced a graph convolutional network (GCN)-LSTM approach by transforming voltage sequences into graph representations, enabling the extraction of inter-node message transmission features. This method excels in capturing both local and temporal characteristics, demonstrating strong performance in modeling battery degradation processes. Xu et al. [24] proposed a graph-enhanced LSTM model, integrating graph attention network (GAT) for spatial learning and LSTM for temporal modeling, supported by a CNN-based feature extractor designed to minimize noise and ensure robust performance.

Despite significant advancements in graph-based SOH prediction methods, existing approaches still face critical limitations in modeling the intricate spatiotemporal dependencies of battery data, particularly for multi-step prediction tasks. Prior works such as [22–24] construct either static graphs based on hand-crafted features or single-modality node representations, failing to capture intra-cycle temporal dynamics or fuse multiple informative signals. Additionally, these methods primarily rely on LSTM-based architectures for sequential modeling, which are inherently limited in capturing long-range dependencies due to their recurrent structure.

To address the aforementioned challenges in multi-step SOH prediction, this study proposes Dynamic Graph Attention-Transformer (DGAT), a novel framework specifically designed to enhance long-horizon prediction accuracy. DGAT introduces three key innovations that address these limitations: (i) a dynamic graph construction strategy that encodes intra-cycle and inter-cycle patterns by treating multivariate battery features as graph snapshots across time, enabling richer structural representations than hand-crafted or single-feature graphs; (ii) a GAT-based spatial encoder that adaptively learns spatial relationships among heterogeneous features, offering finer granularity compared to fixed sampling (GraphSAGE) or static aggregation (GCN); and (iii) a Transformer-based temporal module that models long-range dependencies more effectively than LSTM, augmented by a self-attention-based fusion mechanism to explicitly integrate spatial and temporal embeddings. These enhancements form a unified spatiotemporal learning framework, leading to more accurate and robust multi-step SOH predictions over long horizons.

Compared to prior methods, DGAT not only improves predictive accuracy but also provides a more expressive and flexible modeling paradigm that better captures the evolving degradation dynamics of batteries. The main contributions of this work are as follows.
(1) This study proposes a novel graph-based modeling framework that represents HFs as time-window-level nodes within each cycle to capture fine-grained intra-cycle spatial relationships, and further integrates Transformer-based temporal modeling and self-attention-based feature fusion to effectively learn complex spatiotemporal dependencies across cycles.
(2) The model provides physically meaningful interpretability by visualizing learned attention patterns in both intra-cycle and inter-cycle dimensions, revealing its ability to focus on degradation-relevant temporal segments and recent cycles consistent with battery aging characteristics.
(3) Through ablation experiments, the effectiveness of the proposed hybrid model’s components is validated. The results demonstrate that the GAT module outperforms GCN in capturing spatial relationships, the Transformer module excels over GRU and LSTM in handling temporal dependencies, and the self-attention fusion mechanism surpasses concatenation methods in integrating features. Collectively, these advancements ensure the model’s superior performance.

The remainder of this report is organized as follows. Section 2 describes the proposed DGAT. Section 3 discusses the data sources, as well as experimental results and analysis. Finally, Section 4 summarizes the conclusions.

## 2. Battery SOH multi-step prediction model
The study focuses on SOH multi-step prediction, identifying non-Euclidean structural relationships among time windows across multiple cycles and the temporal dependencies between these cycles. To address this complexity, we propose a novel DGAT prediction model, which integrates spatial GAT, temporal Transformers, and self-attention fusion submodules to effectively capture spatiotemporal dependencies. This discussion outlines the DGAT model’s structure and the theoretical basis of its submodules.

### 2.1. Overall structure of the proposed model
The DGAT model, depicted in Fig. 1, is designed for multi-step SOH prediction. It processes HF data, including voltage, current, and temperature, collected over multiple cycles during both charging and discharging phases. To capture the spatial correlations within cycles and temporal correlations across cycles, the DGAT architecture employs a spatiotemporal coupling approach. The SOH prediction process includes the following steps: (i) Dynamic Graph Construction: Dynamic attribute graphs are constructed based on the correlations and proximity within each cycle’s time windows; (ii) Feature Extraction: The constructed graphs are fed into the DGAT network, where spatial features are extracted using GAT and temporal features using Transformer modules; (iii) Feature Fusion: A self-attention mechanism fuses the spatial and temporal features to enhance their integration; (iv) SOH Prediction: The fused features are processed through fully connected (FC) layers to predict SOH values for future cycles.

**Fig. 1.** Overall architecture of the proposed DGAT model for multi-step battery SOH prediction, incorporating dynamic graph construction, spatial-temporal feature extraction, and fusion.

### 2.2. Spatial dependence modeling
The construction of dynamic graphs is designed to model the evolving correlations of HF data over time during charging and discharging processes. Within each cycle, the feature data—such as voltage, current, and temperature—exhibit nonlinear and dynamic dependencies, forming a non-Euclidean structure. This structure reflects the spatiotemporal correlations among the feature data, which are not effectively captured by traditional grid-based methods. To address this, each time window is treated as a node, and attribute graphs are dynamically constructed based on the multidimensional correlations and proximity among these windows. By representing the data from each cycle as an independent graph and utilizing multiple snapshots of graphs across cycles, the proposed approach captures the spatiotemporal dependencies, offering a structured representation of the dynamic behavior of HFs for SOH prediction.

Suppose that after data preprocessing, valid HF data from m time windows within a given cycle were obtained. This data is described as \(X = \{x_{1}, x_{2}, ..., x_{m}\}\), where \(x_{i}\) represents the feature data from the ith time window. We define an undirected attribute graph \(G=(V, E)\), where \(V=\{v_{1}, v_{2}, ..., v_{n}\}\) represents the nodes corresponding to n time windows, and E denotes the edges. Each feature vector \(x_{i} \in \mathbb{R}^{d}\) represents the HF

\[
MI(i, j)=H\left(x_{i}\right)+H\left(x_{j}\right)-H\left(x_{i}, x_{j}\right)
\]

\[
\begin{cases}
H\left(x_{i}\right)=-\sum_{x_{i} \in x_{i}} P_{x_{i}}\left(x_{i}\right) log \left(P_{x_{i}}\left(x_{i}\right)\right) \\
H\left(x_{j}\right)=-\sum_{x_{j} \in x_{j}} P_{x_{j}}\left(x_{j}\right) log \left(P_{x_{j}}\left(x_{j}\right)\right) \\
H\left(x_{i}, x_{j}\right)=-\sum_{x_{i} \in x_{i}, x_{j} \in x_{j}} P_{x_{i} x_{j}}\left(x_{i}, x_{j}\right) log \left(P_{x_{i} x_{j}}\left(x_{i}, x_{j}\right)\right)
\end{cases} \tag{2}
\]

\[
dist(i, j)=
\begin{cases}
\frac{1}{MI(i, j)}, i \neq j \\
0, i=j
\end{cases}
\]

\[
\varepsilon=\frac{1}{\binom{n}{2}} \sum_{i<j} dist(i, j) \tag{4}
\]

\[
e_{i j}^{t}=LeakyReLU\left(a^{T}\left[W x_{i}^{t} \parallel W x_{j}^{t}\right]\right) \tag{5}
\]

\[
\alpha_{i j}^{t}=\frac{exp \left(e_{i j}^{t}\right)}{\sum_{k \in N(i)} exp \left(e_{i k}^{t}\right)} \tag{6}
\]

\[
h_{i}^{t}=\sigma\left(\sum_{j \in N(i)} \alpha_{i j}^{t} W x_{j}^{t}\right)
\]

\[
h_{i}^{t}=\| _{k=1}^{K} \sigma\left(\sum_{j \in N(i)} \alpha_{i j}^{(k, t)} W^{(k)} x_{j}^{t}\right)
\]

\[
Z^{t}=G A T\left(X^{t}, A^{t}\right) \tag{9}
\]

**Fig. 2.** Time window segmentation of the first 10 cycles for dynamic graph construction and multi-step SOH prediction over the next 10 cycles (cycles 11–20).

**Fig. 3.** Time window-based graph snapshots for the 10 battery cycles, incorporating temporal adjacency and correlation-based edges to capture intra-cycle and inter-feature dependencies.

where \(X^{t}\) is the node feature matrix at cycle t and \(A^{t}\) is the adjacency matrix for cycle t.

Applying GAT to each cycle’s graph snapshot effectively captures the dynamic spatial relationships and features, supporting spatiotemporal modeling for tasks like battery health state prediction.

### 2.3. Temporal dependency modeling
To extract temporal features, temporal information is incorporated into input features using positional encoding. GAT generates a feature matrix \(Z^{t}\) for each cycle t, capturing spatial characteristics. To model temporal dependencies across cycles, these feature matrices are fed into a Transformer with positional encoding.

Positional encoding allows the Transformer to account for the sequential nature of the input data, providing temporal context to the model. For each cycle t a positional vector \(P^{t}\) is generated and added to the feature matrix \(Z^{t}\) from GAT. The positional encoding is defined using sine and cosine functions to create unique position vectors:

For position t and dimension i:
\[
P_{i}^{t}=
\begin{cases}
sin \left(\frac{t}{10000^{\frac{i}{d}}}\right), if i is even \\
cos \left(\frac{t}{10000^{\frac{i}{d}}}\right), if i is odd
\end{cases} \tag{10}
\]

where t represents the cycle index or position in the sequence, i is the index of the positional encoding dimension, and d is the total dimension of the positional encoding vector, matching the input feature dimension of \(Z^{t}\).

This formulation ensures that each dimension of the positional encoding vector corresponds to a unique frequency, enabling the model to effectively learn the order and relative positions. The combination of sine and cosine functions makes the encoding periodic and provides distinct position information for each cycle.

The positional encoding vector \(P^{t} \in \mathbb{R}^{n ×d}\) for cycle t is added to the output feature matrix \(Z^{t}\) from GAT:
\[
X_{input }^{t}=Z^{t}+P^{t} \tag{11}
\]

We ensure that the output feature dimension d of GAT is the same as the embedding dimension expected by the Transformer input, so no additional projection layer is needed. This design guarantees dimensional compatibility and supports efficient end-to-end training. Specifically, the output of the GAT module for each cycle is denoted as \(Z^{t} \in \mathbb{R}^{n ×d}\), where n is the number of time windows (nodes), and d is the hidden feature dimension.

This step ensures that the input to the Transformer [27] incorporates both the node features from GAT and temporal position information, enabling the model to understand the sequential nature of the data.

The Transformer processes the input matrices \(X_{input }^{1}\), \(X_{input }^{2}, ... , X_{input }^{C}\) corresponding to C consecutive cycles. The core component of the Transformer is the multi-head self-attention mechanism, which calculates attention scores to capture temporal dependencies between cycles:
\[
Attention (Q, K, V)=softmax\left(\frac{Q K^{T}}{\sqrt{d_{k}}}\right) V \quad(12)
\]

where \(Q=X_{input }^{t} W_{Q}\), \(K=X_{input }^{t} W_{K}\), \(V=X_{input }^{t} W_{V}\); \(W_{Q}\), \(W_{K}\) and \(W_{V}\) are learnable weight matrices, and \(d_{k}\) is a scaling factor to stabilize gradients.

The self-attention mechanism allows the model to weigh the importance of different time steps, effectively capturing how features in different cycles relate to each other. The Transformer outputs \(H^{1}, H^{2}, ..., H^{C}\), representing the enhanced temporal features for each cycle:
\[
H^{t}= Transformer \left(X_{input }^{t}\right) \tag{13}
\]

In our implementation, we adopt a two-layer Transformer encoder. This choice is made empirically to balance performance and efficiency. Through internal validation, we found that deeper Transformer structures tend to cause overfitting on limited battery data and increase computational cost without significant performance gain.

### 2.4. Self-attention feature fusion
A self-attention fusion strategy effectively combines spatial and temporal features. This approach leverages the self-attention mechanism to integrate different feature representations. It enables the model to automatically assign weights and emphasize the most relevant aspects of the combined features, leveraging both spatial and temporal dependencies for robust predictions.

Let \(Z^{t}\) be the spatial feature matrix extracted by the GAT for each cycle t and \(H^{t}\) the enhanced temporal feature matrix output by the Transformer encoder. To fuse these features, \(Z^{t}\) and \(H^{t}\) are concatenated and passed through a self-attention layer to produce the fused feature matrix \(F^{t}\).

The concatenated input matrix for each cycle t is:
\[
U^{t}=\left[Z^{t} \parallel H^{t}\right] \in \mathbb{R}^{n × 2 d} \tag{14}
\]

where n is the number of nodes, and d is the feature dimension.

The self-attention mechanism calculates the correlation within the input features, enabling a weighted combination of the spatial and temporal features. The attention computation is defined as:
\[
Attention \left(Q', K', V'\right)=softmax\left(\frac{Q' K'^{T}}{\sqrt{d_{k}}}\right) V' \quad(15)
\]

where \(Q'=U^{t} W_{Q'}\), \(K'=U^{t} W_{K'}\), \(V'=U^{t} W_{V'}\); \(W_{Q'}\), \(W_{K'}\), and \(W_{V'}\) are learnable weight matrices, and \(d_{k}\) is a scaling factor to stabilize gradients.

The output of the self-attention mechanism is the fused feature matrix \(F^{t}\):
\[
F^{t}=Attention\left(U^{t}\right) \in \mathbb{R}^{n × d} \tag{16}
\]

which combines information from both the spatial features \(Z^{t}\) and temporal features \(H^{t}\), retaining valuable insights from both sources.

To prepare the fused features for regression, we apply global average pooling to the matrix \(F^{t}\), aggregating across the n time windows. This yields a cycle-level feature vector \(f^{t} \in \mathbb{R}^{d}\), which summarizes the overall spatial-temporal characteristics of the cycle.

The pooled vector \(f^{t}\) is then passed through two FC layers for SOH prediction. First, a hidden representation \(G^{t}\) is computed as:
\[
G^{t}=\phi\left(W_{fc 1} \cdot f^{t}+b_{fc 1}\right) \tag{17}
\]

where \(W_{fc1}\) is the weight matrix of the first FC layer, \(b_{fc1}\) is the bias vector of the first layer, and ϕ is an activation function, such as ReLU.

Then, the final predicted SOH for cycle t is generated by the second FC layer:
\[
SOH^{t}=W_{fc 2} G^{t}+b_{fc 2} \tag{18}
\]

where \(W_{fc 2}\) and \(b_{fc 2}\) are the parameters of the second FC layer. The final output is a scalar value representing the predicted SOH of the battery at the given cycle.

To train the model, a loss function measures the discrepancy between the predicted and true values. The mean squared error (MSE) loss, commonly used for regression tasks, is defined as:
\[
L=\frac{1}{C} \sum_{t=1}^{C}\left(SOH_{pred }^{t}-SOH_{true }^{t}\right)^{2} \tag{19}
\]

where C is the total number of cycles, \(SOH_{pred }^{t}\) is the predicted SOH for cycle t, and \(SOH_{true }^{t}\) is the actual SOH value.

## 3. Experimental details
The SOH prediction experiments were performed on a workstation equipped with an Intel Xeon E5-2680 v4 CPU (2.4 GHz) and an NVIDIA GeForce RTX 3080Ti GPU. The deep learning models were implemented using PyTorch-GPU (1.8.0) and PyTorch Geometric (1.6.1) under Python 3.8.2.

### 3.1. Data sources and evaluation indicators
The experimental data for this study were sourced from Severson et al.[28] and include 124 cylindrical \(LiFePO_{4}\)/graphite A123 APR18650M1A batteries, each with a nominal capacity of 1.1 Ah and a nominal voltage of 3.3 V. The dataset is divided into three subsets (Batch#1, Batch#2, and Batch#3), reflecting different calendar aging conditions and fast-charging protocols. For the SOH prediction experiments, voltage, current, and temperature during both charging and discharging phases were selected as the key HFs. The dataset has an average battery lifespan of 806 cycles, with individual lifetimes ranging from 150 to 2300 cycles.

To predict SOH, we calculated its value by dividing the current capacity by the initial rated capacity, using the raw data as labels. However, temporary phenomena such as changes in internal resistance, polarization effects, reactions of active material, temperature influence, uneven electrolyte distribution, or side reactions can introduce local anomalies in the capacity values on the discharge curve. To mitigate the impact of these anomalies, we employed a combination of Z-score anomaly detection and moving average smoothing. First, we calculated the Z-score for each battery's SOH values and marked those with a Z-score exceeding a threshold of 3 as anomalies. Second, these marked anomalies were replaced with missing values. Third, a moving average with a window of 5 was applied to fill in these missing values, ensuring a smooth transition in the data. After the above data processing, the SOH degradation curves for all batteries were obtained, as shown in Fig. 4. The curves illustrate a general decline in SOH as cycle numbers increase, indicating progressive battery degradation. Despite some variations in degradation rates across batteries, we had effectively reduced abrupt anomalies, resulting in smoother, more consistent curves that accurately represent the overall degradation trend.

**Fig. 4.** Processed SOH degradation curves of 124 batteries from the MIT dataset.

Detailed information about the Batch#1, Batch#2, and Batch#3 subsets is presented in Table 1, summarizing the number of cells, variables, and total variable sizes in each subset. To ensure uniform variable sizes across all cycles, a fixed sampling window of 500 was applied, accounting for the varying durations of charging and discharging segments.

To maintain consistency in key feature distributions, such as battery type, cycle count, and temperature conditions, a stratified sampling approach was adopted. The dataset was divided into subsets (strata) based on these features, and samples were randomly selected in proportions of 70 %, 15 %, and 15 % for the training, validation, and testing sets, ensuring proportional representation. The sampled data from all strata were combined to create the final datasets. The training set was used to train the SOH prediction model, the validation set to optimize hyperparameters, and the testing set to evaluate performance.

In this study, the evaluation metrics for the multi-step SOH prediction model are based on prediction accuracy. Since SOH prediction involves predicting SOH values for multiple consecutive battery cycles, accuracy is assessed using the root mean square error (RMSE) and the mean absolute error (MAE). These metrics are defined by Eqs. (20) and (21), respectively:

\[
RMSE = \sqrt{\frac{1}{m} \sum_{i=1}^{m} \sum_{k=1}^{K} \left(SOH_{i, k}^{pred} - SOH_{i, k}^{true}\right)^{2}} \tag{20}
\]

\[
MAE = \frac{1}{m} \sum_{i=1}^{m} \sum_{k=1}^{K} \left|SOH_{i, k}^{pred} - SOH_{i, k}^{true}\right| \tag{21}
\]

**Table 1** Dataset information of three batches.
| Subsets | Number of cells | Variables | Total size of variables |
| --- | --- | --- | --- |
| Batch#1 | 40 | Voltage, Current, Temperature | 40×800×500×3 |
| Batch#2 | 44 | Voltage, Current, Temperature | 44×830×500×3 |
| Batch#3 | 40 | Voltage, Current, Temperature | 40×790×500×3 |

### 3.2. Dynamic graph construction
The dynamic graph construction process begins with segmenting each battery cycle into fixed-length time windows. Each time window is treated as a node in the graph, with node features consisting of multivariate sensor data (voltage, current, temperature) within that window. Edges between nodes are determined by two criteria: (1) temporal adjacency—consecutive time windows are connected; (2) correlation similarity—nodes with high mutual information (MI) are connected. The MI between node i and node j is calculated using Eq. (1), and edges are retained if the distance \(dist(i,j)=1/MI(i,j)\) is below the threshold ε (Eq. (4)). This process generates a unique graph snapshot for each cycle, capturing the evolving spatial relationships among time windows.

**Fig. 7** Spatial graph capturing temporal adjacency and MI-based correlations among 10 time windows in a battery cycle.

### 3.3. Hyperparameter settings and baseline models
The hyperparameters of DGAT were optimized through grid search, including: (i) the number of layers in the spatial GAT module (\(n_{GAT}\)), selected from {1, 2, 3}; (ii) the number of neurons in each hidden layer in the spatial GAT module (\(h_{GAT}\)), selected from {16, 32, 64}; (iii) the number of attention heads in the spatial GAT module (\(k_{GAT}\)), selected from {1, 2, 3}; (iv) the number of Transformer encoding layers in the temporal Transformer module (\(n_{Trans}\)), selected from {1, 2, 3}; (v) the number of neurons in each feedforward network in the temporal Transformer module (\(h_{Trans}\)), selected from the set {16, 32, 64}; (vi) the number of attention heads in the temporal Transformer module (\(k_{Trans}\)), selected from {1, 2, 3};(vii) the number of fusion layers in the self-attention fusion submodule (\(n_{Fusion}\)),selected from {1, 2}; and (viii) the number of neurons in each fusion layer in the self-attention fusion submodule (\(h_{fusion}\)), selected from {16, 32, 64}.

A grid search evaluated all hyperparameter combinations using a 4-fold cross-validation strategy on the training set, ensuring robust parameter selection. The final hyperparameters were determined based on the validation set error, with the configuration yielding the lowest error selected as optimal. The resulting parameters for the DGAT model were as follows: \(n_{GAT}=2\), \(h_{GAT}=32\), \(k_{GAT}=2\); \(n_{Trans}=2\), \(h_{Trans}=32\), \(k_{Trans}=2\); \(n_{Fusion}=1\), \(h_{Fusion}=32\). These configurations enabled the DGAT model to achieve robust performance while maintaining computational efficiency.

In this study, we employ several state-of-the-art SOH prediction methods as baseline models, including SSAT [16], Improved VIT (IVIT) [18], CL-GraphSAGE [22], and GAT-LSTM [24]. To enable fair comparison under the same multi-step prediction setting as our DGAT model, all baseline architectures were modified to output 10 SOH values corresponding to the next 10 cycles by extending their final prediction layer.

For SSAT, which uses a Transformer-based encoder-decoder architecture, the original scalar output was replaced with a 10-dimensional FC layer. The model input was standardized to 6-dimensional raw HFs (e.g., voltage, current, temperature) over 500 sampling steps, consistent with DGAT.

For IVIT, we removed handcrafted features derived from ECMs and retained only raw sensor inputs. The VIT backbone was preserved, and its regression token was adjusted to produce a 10-length output vector.

In CL-GraphSAGE and GAT-LSTM, health features were used to construct graph nodes similarly to DGAT. Their output layers were similarly extended to predict 10-step SOH sequences.

Across all baseline implementations, the same training protocol—including input format, loss function (Eq. (19)), optimizer, and training schedule—was applied to ensure consistency. These modifications guarantee that performance differences arise from model design rather than implementation discrepancies.

To evaluate the effectiveness and rationality of each module, we designed several variants of DGAT by modifying its structure. These variants, summarized in Table 2, serve as baseline models to assess the contribution of individual components and the overall design of DGAT. While the hyperparameters of these variants remain consistent with those of DGAT, their structural differences provide a deeper understanding of the model’s functionality. Below is a detailed description of these variants: DGATᵃ replaces GAT with a two-layer GCN to assess attention's role in spatial extraction; \(DGAT^{b}\) and \(DGAT^{c}\) replace Transformer with GRU and LSTM, respectively, to compare temporal modeling; \(DGAT^{d}\) substitutes self-attention fusion with simple concatenation to test its necessity; \(DGAT^{e}\) retains only the Transformer for temporal modeling, while \(DGAT^{f}\) focuses solely on GAT for spatial extraction.

**Table 2** Structure of different DGAT variants.
| Model | Spatial module | Temporal module | Fusion module |
| --- | --- | --- | --- |
| DGAT | GAT | Transformer | Self-attention |
| DGATᵃ | GCN | Transformer | Self-attention |
| DGATᵇ | GAT | GRU | Self-attention |
| DGATᶜ | GAT | LSTM | Self-attention |
| DGATᵈ | GAT | Transformer | Concatenation |
| DGATᵉ | – | Transformer | – |
| DGATᶠ | GAT | – | – |

### 3.4. Evaluation of DGAT versus other baseline models
We compare the performance of the proposed DGAT model with state-of-the-art baselines. To ensure fairness, experiments were conducted with an input cycle number of 10 and evaluated across four forecasting horizons: 10, 15, 20, and 25 (see Table 3). The results indicate that prediction performance declines as forecasting horizons increase, with RMSE and MAE consistently rising across all models. The overall ranking based on RMSE and MAE (from best to worst) is \(DGAT > CL-GraphSAGE > GAT-LSTM > IVIT > SSAT\).

Furthermore, we analyze the error propagation characteristics of different models across forecasting horizons to better understand their robustness in long-term prediction. As shown in Table 3, all models exhibit increasing RMSE values as the prediction horizon extends from 10 to 25 steps, reflecting the natural accumulation of prediction uncertainty. However, the degree of error growth varies significantly.

DGAT demonstrates the smallest RMSE increase among all models, growing from 0.572 % (10-step) to 0.709 % (25-step), with an absolute increase of only 0.137 %. In contrast, SSAT shows an RMSE increase of 0.246 % (from 1.030 % to 1.276 %), and IVIT increases by 0.219 %. Even compared to the second-best baseline, CL-GraphSAGE, which increases by 0.165 %, DGAT exhibits a more moderate error accumulation rate. These results suggest that DGAT not only achieves better absolute accuracy but also maintains higher stability in sequential forecasting tasks.

We attribute this robustness to the dynamic graph construction and spatiotemporal modeling design of DGAT. The GAT-based spatial encoder preserves local structure stability within each cycle, while the Transformer module captures long-range temporal patterns with attention-based filtering. Together, these components effectively mitigate multi-step error propagation, ensuring more consistent SOH predictions over extended forecasting horizons.

Compared to the next-best model, CL-GraphSAGE, DGAT reduces RMSE and MAE by 16–17 % on a relative scale (computed as (Δ/Baseline) × 100 %) across all horizons, demonstrating consistent superiority. Similarly, it reduces RMSE and MAE by 44 % relative to SSAT, the weakest model. These improvements are calculated using relative percentage differences rather than absolute values, underscoring DGAT’s significant accuracy gains in SOH prediction. Notably, while the absolute improvement (Δ) of DGAT over traditional methods is modest (approximately 0.1 %), it holds significant value in the field of battery SOH prediction. High precision is critical for optimizing battery lifespan, enhancing reliability, and minimizing maintenance costs. Furthermore, in large-scale applications involving thousands of batteries, even small accuracy gains can lead to a significant reduction in cumulative errors, ensuring improved long-term performance and greater operational efficiency.

Furthermore, Table 3 highlights the impact of different representation methods. Time-series-based models, such as SSAT, perform the worst, while image-based models, like IVIT, show moderate improvements. Graph-based models, including GAT-LSTM, CL-GraphSAGE, and DGAT, outperform both time-series and image-based approaches by effectively capturing spatial and temporal dependencies. Among these, DGAT achieves the best performance. By uniquely representing time windows as graph nodes, DGAT better models complex dependencies compared to CL-GraphSAGE, which uses features as graph nodes.

**Table 3** Performance comparison across forecasting horizons for test set.
| Model | 10 horizons |  | 15 horizons |  | 20 horizons |  | 25 horizons |  |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
|  | RMSE (%) | MAE (%) | RMSE (%) | MAE (%) | RMSE (%) | MAE (%) | RMSE (%) | MAE (%) |
| IVIT | 0.915 | 0.738 | 0.962 | 0.781 | 1.082 | 0.885 | 1.134 | 0.938 |
| SSAT | 1.030 | 0.801 | 1.082 | 0.824 | 1.219 | 0.938 | 1.276 | 1.002 |
| GAT-LSTM | 0.656 | 0.492 | 0.721 | 0.515 | 0.812 | 0.521 | 0.851 | 0.553 |
| CL-GraphSAGE | 0.686 | 0.492 | 0.721 | 0.618 | 0.812 | 0.625 | 0.851 | 0.659 |
| DGAT | 0.572 | 0.410 | 0.601 | 0.515 | 0.677 | 0.521 | 0.709 | 0.553 |

Beyond predictive accuracy, we also compare the computational efficiency of the proposed DGAT model against several baseline models in terms of training time per epoch and inference time per sample. As shown in Table 4, DGAT achieves a balanced trade-off between effectiveness and efficiency.

**Table 4** Computational time comparison of different models.
| Model | Training Time/Epoch (s) | Inference Time/Sample (ms) | Remarks |
| --- | --- | --- | --- |
| SSAT | 31.5 | 5.6 | Complex encoder-decoder with multiscale attention fusion |
| IVIT | 17.3 | 3.9 | Vision Transformer with MLP head, moderate complexity |
| GAT-LSTM | 24.5 | 3.1 | Sequential attention and LSTM fusion |
| CL-GraphSAGE | 14.5 | 4.8 | Lightweight graph structure, HFs as nodes |
| DGAT (Ours) | 20.4 | 4.2 | GAT + Transformer + self-attention fusion |

Despite incorporating dual attention mechanisms—GAT for spatial modeling and Transformer for temporal modeling—DGAT maintains moderate computational overhead, with a training time of 20.4 s per epoch and an inference latency of 4.2 ms per sample. In contrast, SSAT and IVIT exhibit higher computational costs due to their complex encoder-decoder architectures and dense attention structures. On the other hand, lightweight graph-based models such as CL-GraphSAGE offer faster inference but compromise on accuracy, as previously demonstrated in Table 3.

Notably, DGAT achieves significant performance gains while maintaining acceptable runtime, which is crucial for scalable battery management applications. In future work, we plan to further enhance the model’s deployment potential by exploring lightweight techniques such as attention pruning, knowledge distillation, and graph sparsification. These strategies can help reduce model complexity without compromising accuracy, facilitating real-time application in edge or resource-constrained scenarios.

The following analysis focuses on the performance comparison between the proposed model, DGAT, and its variants (see Table 5). The overall ranking of models based on RMSE and MAE (from best to worst) is \(DGAT >DGAT^{a}>DGAT^{d}>DGAT^{b}>DGAT^{c}>DGAT^{f}>DGAT^{e}\). DGAT, as the optimal model, consistently outperforms the second-best model, DGATᵃ, across all prediction horizons, with RMSE improvements ranging from 7.01 % (20 horizons) to 9.06 % (10 horizons) and MAE improvements from 6.87 % (15 horizons) to 9.87 % (20 horizons).

Among spatial modules, GAT outperforms GCN (\(DGAT > DGAT^{a}\)) due to its attention mechanism, which assigns adaptive weights to node relationships, enabling it to capture complex spatial dependencies. In contrast, GCN relies on fixed neighborhood aggregation, limiting its ability to model intricate graph structures. Similarly, Transformer demonstrates superior performance among temporal modules by effectively capturing long-range dependencies and dynamic temporal relationships, outperforming GRU and LSTM (\( DGAT > DGAT^{b}> DGAT^{c}\)), which are constrained by their sequential processing mechanisms.

The superior performance of DGAT over \(DGAT^{d}\) underscores the importance of fusion mechanisms, with self-attention emerging as the most effective approach. Self-attention adaptively weights features based on their relevance, unlike concatenation, which treats all features equally. These findings validate the rationality of DGAT’s design, which integrates GAT for spatial modeling, Transformer for temporal relationships, and self-attention for feature fusion, collectively enabling robust and accurate SOH prediction across all forecasting horizons.

**Table 5** Test results for variants of proposed model.
| Model | 10 horizons |  | 15 horizons |  | 20 horizons |  |
| --- | --- | --- | --- | --- | --- | --- |
|  | RMSE (%) | MAE (%) | RMSE (%) | MAE (%) | RMSE (%) | MAE (%) |
| DGAT | 0.572 | 0.410 | 0.601 | 0.515 | 0.677 | 0.521 |
| DGATᵃ | 0.648 | 0.451 | 0.680 | 0.588 | 0.728 | 0.578 |
| DGATᵇ | 0.629 | 0.465 | 0.660 | 0.553 | 0.748 | 0.595 |
| DGATᶜ | 0.658 | 0.472 | 0.691 | 0.595 | 0.760 | 0.603 |
| DGATᵈ | 0.643 | 0.461 | 0.675 | 0.584 | 0.743 | 0.591 |
| DGATᵉ | 0.844 | 0.675 | 0.880 | 0.758 | 0.958 | 0.813 |
| DGATᶠ | 0.675 | 0.483 | 0.710 | 0.611 | 0.799 | 0.614 |

### 3.5. Sensitivity analysis & visualization analysis
To assess the impact of key hyperparameters on SOH prediction, we conducted a sensitivity analysis focusing on three aspects: the time window size in dynamic graph construction, the number of input cycles, and the number of multivariate sampling steps used to represent each cycle. Specifically, each cycle is represented as a sequence of sampling steps, where each step is a 6-dimensional HFs.

We first analyzed the effect of the time window size used to construct the dynamic attribute graph. In Section 3.2, we initially set the time window to 50. To determine the optimal configuration, we evaluated values from {10, 20, 25, 50, 100, 125}, corresponding to graphs with 50, 25, 20, 10, 5, and 4 time-window nodes per cycle, respectively. Features from the first 10 cycles were used to predict the SOH of the next 10 consecutive cycles, with RMSE as the evaluation metric. Fig. 8 presents the validation results under different settings. The RMSE decreases as the time window increases from 10 to 50, suggesting that a larger window allows the model to better capture temporal dependencies. However, when the window size exceeds 50, the RMSE either plateaus or slightly increases, likely due to over-smoothing, which may obscure local variations. A time window of 50 thus achieves the best trade-off between accuracy and robustness.

**Fig. 8.** Boxplot of RMSE across different time windows for validation set.

Next, we evaluated the effect of the number of input cycles, which in the DGAT framework corresponds to the number of dynamic graph snapshots used as historical context. We performed a grid-based experiment varying both the number of input cycles and the forecasting horizons within {5, 10, 15, 20, 25}, resulting in 25 configurations. Each was evaluated using RMSE on the validation set. Fig. 9 visualizes the RMSE distribution across all settings, where darker purple indicates better performance. The results show that using 10 input cycles yields the lowest RMSE of 0.00400 at a forecasting horizon of 5, and maintains stable performance across longer horizons. This confirms that DGAT effectively balances historical context depth and prediction reliability.

**Fig. 9.** RMSE for SOH prediction across different input cycles and forecasting horizons for validation set.

To further evaluate the model’s robustness under practical constraints—such as incomplete charge/discharge profiles often encountered in real-world applications—we examined the effect of reducing the number of sampling steps per cycle. While 500 multivariate sampling steps are used in the baseline setting, we explored shorter input segments with lengths of {400, 300, 200, 100} to simulate scenarios where only partial cycle data is available (see Table 6). As shown in Table 6, although prediction accuracy decreases gradually as the input length is reduced, the model still maintains competitive performance with 300 or 400 sampling steps. This demonstrates that DGAT is capable of learning meaningful degradation representations even when complete cycle data is unavailable, thereby improving its practical applicability.

**Table 6** Performance of DGAT under different feature lengths per cycle.
| Feature length (sampling steps) | Relative length (normalized to 500) | RMSE (%) | MAE (%) |
| --- | --- | --- | --- |
| 500 | 1.00 | 0.572 | 0.410 |
| 400 | 0.80 | 0.580 | 0.417 |
| 300 | 0.60 | 0.589 | 0.428 |
| 200 | 0.40 | 0.611 | 0.442 |
| 100 | 0.20 | 0.639 | 0.461 |

Furthermore, to enhance model interpretability and validate whether the proposed DGAT model captures physically meaningful degradation patterns, we visualize the learned attention weights in both the GAT (Fig. 10) and Transformer modules (Fig. 11).

**Fig. 10.** GAT attention weights among time-window nodes within a battery cycle.

Fig. 10 presents the attention heatmap among 10 time-window nodes (TW1-TW10) within a representative battery cycle, as produced by the GAT module. In this heatmap, each row represents a target time window whose features are updated, and each column corresponds to a neighboring window supplying information. The attention weights are continuous values (not binary), normalized within each row, indicating the relative importance of each neighbor during message aggregation. Fig. 10 reveals that attention is predominantly assigned to the latter time windows (TW6, TW7, TW9, TW10), which typically correspond to the final stages of charging or discharging. These segments often contain more pronounced degradation indicators such as voltage plateaus, current instability, or thermal buildup. This suggests that the model is capable of attending to physically meaningful features within each cycle, particularly those indicative of capacity fade or internal resistance growth. Therefore, the attention distribution supports the claim that DGAT learns interpretable and domain-consistent representations for SOH prediction.

**Fig. 11.** Transformer attention map across 10 input cycles.

Fig. 11 shows the attention map extracted from the Transformer module across 10 input cycles (C1-C10). In this heatmap, each row corresponds to a query cycle, representing the cycle for which the output representation is computed, while each column denotes an attended cycle, from which the model draws contextual information through the self-attention mechanism. The values indicate the attention weights, which are row-wise normalized and reflect the relative contribution of each attended cycle to the corresponding query cycle’s representation.

As observed in Fig. 11, the attention distribution exhibits a strong temporal locality, with higher weights assigned to recent and adjacent past cycles (e.g., for C10, the strongest attention is on C9 and C8). This pattern aligns with the short-term memory characteristics of battery degradation, where the recent operational history often has the greatest influence on the current SOH state. Additionally, the attention gradually decays over time rather than focusing on isolated cycles, demonstrating that the Transformer effectively captures smooth and progressive dependencies, consistent with the continuous nature of battery aging. This interpretability confirms that the model’s temporal reasoning is aligned with real-world battery degradation dynamics.

These visualizations collectively demonstrate that DGAT does not act as a black-box predictor; instead, it learns structured and physically plausible attention patterns in both spatial and temporal dimensions, thereby reinforcing its interpretability and practical applicability.

### 3.6. Ablation study on SOH anomaly processing methods
To evaluate the impact of SOH anomaly preprocessing on model performance, we conducted an ablation study comparing the proposed anomaly handling strategy—Z-score-based detection followed by moving average smoothing—with several alternative methods. This study aims to validate the rationality of our adopted approach and to examine whether different preprocessing strategies lead to notable differences in prediction accuracy.

We first analyzed the proportion of data points identified as anomalies by the Z-score method. Using a Z-score threshold of 3, the average proportion of anomalies across the 124 battery cells in the dataset was approximately 2.4 %, with a standard deviation of 0.9 %. These anomalies are typically caused by sensor noise, internal resistance fluctuation, or external disturbances and tend to appear as isolated spikes in the SOH degradation curve. While relatively infrequent, such points can mislead sequence models in multi-step prediction tasks, resulting in unstable learning dynamics and degraded long-horizon performance.

We compared four anomaly preprocessing strategies before training the DGAT model.
- Method A: No processing — raw SOH data used without modification.
- Method B: Z-score detection + moving average smoothing — our proposed method.
- Method C: IQR-based detection + median filter smoothing — a robust statistical alternative.
- Method D: Value clipping — truncates SOH values to remain within the [0, 1.2] range.

In Methods B and C, the detected anomalous values were first masked and then filled using window-based smoothing (window size = 5) to ensure continuity in the degradation trend.

We applied each anomaly processing strategy to the dataset and retrained the DGAT model under the same hyperparameter settings. The model was evaluated on a 10-step and 20-step SOH forecasting task, and the RMSE was used as the evaluation metric. The results are reported in Table 7. The results in Table 7 demonstrate that the proposed anomaly preprocessing strategy (Method B) consistently outperforms the other methods across both short-term and long-term prediction horizons. Compared to using unprocessed data (Method A), our approach reduces the 20-step RMSE by 14.9 %, highlighting the adverse effect of unfiltered outliers on sequence prediction accuracy. While the IQR-based method (Method C) also improves performance, it is slightly less effective than our method and may be more sensitive to distribution skewness. The simple value clipping strategy (Method D) yields limited improvement, as it cannot correct localized outliers with high temporal impact. Overall, the Z-score + moving average strategy achieves a good balance between performance, simplicity, and generalizability. It effectively suppresses short-term noise while preserving the long-term degradation trend, enabling more stable learning for the DGAT model. This validates the rationality and robustness of the adopted anomaly handling procedure.

**Table 7** RMSE comparison of different SOH anomaly preprocessing strategies.
| Method ID | Strategy description | RMSE (10-step, %) | RMSE (20-step, %) |
| --- | --- | --- | --- |
| A | No processing | 0.661 | 0.796 |
| B | Z-score + moving average (ours) | 0.572 | 0.677 |
| C | IQR + median filter | 0.596 | 0.702 |
| D | Value clipping | 0.618 | 0.734 |

### 3.7. Generalization evaluation on Tongji dataset
To assess the generalizability of the proposed DGAT model across different battery chemistries and operating conditions, we conducted cross-domain validation on the Tongji dataset [29]. This dataset contains LIBs with Nickel Cobalt Aluminum Oxide (NCA) as the positive electrode and graphite (C) as the negative electrode, in contrast to the LiFePO4/graphite batteries used in the MIT dataset. The Tongji dataset comprises six batteries (CY25-025_1-#1, CY25-025_1-#5, CY35-05_1-#1, CY35-05_1-#2, CY45-05_1-#1, CY45-05_1-#2), which were cycled under diverse thermal and electrical conditions.
- Charging protocol: CCCV (constant current–constant voltage) at 0.25C or 0.5C;
- Discharging protocol: CCD (constant current discharging) at 1C;
- Ambient temperatures: 25 °C, 35 °C, and 45 °C.

These settings introduce domain shifts in terms of battery chemistry, thermal conditions, and charge/discharge rates, making this dataset suitable for evaluating model robustness in real-world variability.

To adapt DGAT to this new domain, we employed a transfer learning approach. Specifically:
- The DGAT model was first pre-trained on the MIT dataset;
- During adaptation to the Tongji dataset, we froze the GAT and Transformer encoder layers to retain general spatiotemporal feature extraction ability;
- Only the final fully connected prediction layers were fine-tuned on the Tongji dataset.

This transfer learning strategy leverages the knowledge learned from the large MIT dataset while adapting to the smaller Tongji dataset, preventing overfitting and improving generalization. The experimental results on the Tongji dataset are presented in Table 8, showing that DGAT still achieves superior performance compared to baseline models under cross-domain conditions, with RMSE values below 0.72 % across all forecasting horizons.

**Table 8** Cross-domain generalization results on Tongji dataset.
| Model | 10 horizons |  | 15 horizons |  | 20 horizons |  |
| --- | --- | --- | --- | --- | --- | --- |
|  | RMSE (%) | MAE (%) | RMSE (%) | MAE (%) | RMSE (%) | MAE (%) |
| IVIT | 0.892 | 0.715 | 0.945 | 0.762 | 1.012 | 0.823 |
| SSAT | 0.987 | 0.784 | 1.043 | 0.819 | 1.108 | 0.876 |
| GAT-LSTM | 0.724 | 0.563 | 0.768 | 0.592 | 0.815 | 0.624 |
| CL-GraphSAGE | 0.703 | 0.542 | 0.746 | 0.571 | 0.792 | 0.603 |
| DGAT | 0.658 | 0.501 | 0.689 | 0.522 | 0.716 | 0.532 |

## 4. Conclusions
This paper proposes a novel Dynamic Graph Attention-Transformer (DGAT) model for multi-step lithium-ion battery SOH prediction. The model constructs dynamic graphs with time-window nodes to capture intra-cycle spatial dependencies, uses GAT for adaptive spatial feature extraction, Transformer for long-range temporal modeling, and self-attention for effective feature fusion. Experimental results on the MIT dataset demonstrate that DGAT outperforms state-of-the-art models in 10/15/20/25-step SOH prediction, with RMSE values of 0.572 %, 0.601 %, 0.677 %, and 0.709 % respectively. Ablation studies confirm the effectiveness of each core module, and visualization analysis shows the model learns physically meaningful attention patterns. The proposed Z-score + moving average anomaly processing method further improves prediction stability. Cross-domain validation on the Tongji dataset verifies the model’s strong generalization ability.

In future work, we will explore lightweight DGAT variants for edge deployment, extend the model to remaining useful life (RUL) prediction, and validate its performance on real-world electric vehicle operating data.

## Nomenclature
| Abbreviation | Full name |
| --- | --- |
| LIBs | Lithium-ion batteries |
| EVs | Electric vehicle |
| SOH | State of health |
| BMS | Battery management systems |
| PSO | Particle swarm optimization |
| LSSVR | Least square support vector regression |
| HF | Health feature |
| LSTM | Long short-term memory |
| GRU | Gated recurrent units |
| CNN | Convolutional neural network |
| SSAT | Sparse self-attention transformer |
| VIT | Vision transformer |
| GNN | Graph neural network |
| GAT | Graph attention network |
| GCN | Graph convolutional network |
| DGAT | Dynamic graph attention-Transformer |
| FC | Fully connected |
| RMSE | Root mean square error |
| MAE | Mean absolute error |
| MI | Mutual information |
| ECM | Equivalent circuit model |
| NCA | Nickel Cobalt Aluminum Oxide |
| CCCV | Constant current–constant voltage |
| CCD | Constant current discharging |

## References
[1] Albertus P, Babinec S, Litzelman S, Newman A. Status and challenges in enabling the lithium metal electrode for high-energy and low-cost rechargeable batteries. Nat Energy 2018;3:16–21.
[2] Edge JS, O'Kane S, Prosser R, Kirkaldy ND, Patel AN, Hales A, et al. Lithium ion battery degradation: what you need to know. Phys Chem Chem Phys 2021;23: 8200–21.
[3] Che Y, Hu X, Lin X, Guo J, Teodorescu R. Health prognostics for lithium-ion batteries: mechanisms, methods, and prospects. Energy Environ Sci 2023;16: 338–71.
[4] Qin Y, Adams S, Yuen C. Transfer learning-based state of charge estimation for lithium-ion battery at varying ambient temperatures. IEEE Trans Ind Inf 2021;17: 7304–15.
[5] Shahjalal M, Roy PK, Shams T, Fly A, Chowdhury JI, Ahmed MR, et al. A review on second-life of Li-ion batteries: prospects, challenges, and issues. Energy (Calg) 2022;241:122881.
[6] Wang F, Zhai Z, Liu B, Zheng S, Zhao Z, Chen X. Open access dataset, code library and benchmarking deep learning approaches for state-of-health estimation of lithium-ion batteries. J Energy Storage 2024;77:109884.
[7] Ng KS, Moo C-S, Chen Y-P, Hsieh Y-C. Enhanced coulomb counting method for estimating state-of-charge and state-of-health of lithium-ion batteries. Appl Energy 2009;86:1506–11.
[8] Xu Z, Wang J, Lund PD, Zhang Y. Co-estimating the state of charge and health of lithium batteries through combining a minimalist electrochemical model and an equivalent circuit model. Energy (Calg) 2022;240:122815.
[9] Lin P, Wang S, Jin P, Yuan H, Ma Z, Di Y. Parameter adaptive joint estimation of state of charge and available capacity based on multi-innovation-state estimator fusion. J Energy Storage 2024;83:110582.
[10] Gao Y, Liu K, Zhu C, Zhang X, Zhang D. Co-estimation of state-of-charge and state-of-health for lithium-ion batteries using an enhanced electrochemical model. IEEE Trans Ind Electron 2021;69:2684–96.
[11] Wang S, Ou K, Zhang W, Wang Y-X. An SOC and SOH joint estimation method of lithium-ion battery based on temperature-dependent EKF and deep learning. IEEE Trans Ind Electron 2024. https://doi.org/10.1109/TIE.2024.3409912.
[12] Pang H, Chen K, Geng Y, Wu L, Wang F, Liu J. Accurate capacity and remaining useful life prediction of lithium-ion batteries based on improved particle swarm optimization and particle filter. Energy (Calg) 2024;293:130555.
[13] Yang D, Wang Y, Pan R, Chen R, Chen Z. State-of-health estimation for the lithium-ion battery based on support vector regression. Appl Energy 2018;227:273–83.
[14] Richardson RR, Birkl CR, Osborne MA, Howey DA. Gaussian process regression for in situ capacity estimation of lithium-ion batteries. IEEE Trans Ind Inf 2018;15: 127–38.
[15] Pan R, Liu T, Huang W, Wang Y, Yang D, Chen J. State of health estimation for lithium-ion batteries based on two-stage features extraction and gradient boosting decision tree. Energy (Calg) 2023;285:129460.
[16] Zhu X, Xu C, Song T, Huang Z, Zhang Y. Sparse self-attentive transformer with multiscale feature fusion on long-term SOH forecasting. IEEE Trans Power Electron 2024;39:10399–408.
[17] Zhang Y, Li Z, Kong L, Xu H, Shen H, Chen M. Multi-step state of health prediction of lithium-ion batteries based on multi-feature extraction and improved transformer. J Energy Storage 2025;105:114538.
[18] Chen L, Xie S, Lopes AM, Li H, Bao X, Zhang C, et al. A new SOH estimation method for lithium-ion batteries based on model-data-fusion. Energy (Calg) 2024;286: 129597.
[19] Huang D, Qin M, Liu D, Sun Q, Hu S, Zhang Y. Multi-step ahead SOH prediction for vehicle batteries based on multimodal feature fusion and spatio-temporal attention neural network. J Energy Storage 2025;124:116837.
[20] Jin M, Koh HY, Wen Q, Zambon D, Alippi C, Webb GI, et al. A survey on graph neural networks for time series: forecasting, classification, imputation, and anomaly detection. IEEE Trans Pattern Anal Mach Intell 2024;46.
[21] Wu Z, Pan S, Chen F, Long G, Zhang C, Yu PS. A comprehensive survey on graph neural networks. IEEE Transact Neural Networks Learn Syst 2020;32:4–24.
[22] Yao X-Y, Chen G, Pecht M, Chen B. A novel graph-based framework for state of health prediction of lithium-ion battery. J Energy Storage 2023;58:106437.
[23] He Y, Deng Z, Chen J, Li W, Zhou J, Xiang F, et al. State-of-health estimation for fast-charging lithium-ion batteries based on a short charge curve using graph convolutional and long short-term memory networks. J Energy Chem 2024;98: 1–11.
[24] Xu J, Qu J, Xu H. Capacity estimation of lithium-ion batteries with automatic feature extraction and graph-enhanced LSTM. J Energy Storage 2024;85:111131.
[25] Trappenberg T, Ouyang J, Back A. Input variable selection: mutual information and linear mixing measures. IEEE Trans Knowl Data Eng 2005;18:37–46.
[26] Veličković P, Cucurull G, Casanova A, Romero A, Lio P, Bengio Y. Graph attention networks. arXiv preprint arXiv:171010903 2017.
[27] Vaswani A, Shazeer N, Parmar N, Uszkoreit J, Jones L, Gomez AN, et al. Attention is all you need, vol 1706. arXiv; 2017, 03762.
[28] Severson KA, Attia PM, Jin N, Perkins N, Jiang B, Yang Z, et al. Data-driven prediction of battery cycle life before capacity degradation. Nat Energy 2019;4: 383–91.
[29] Zhu J, Wang Y, Huang Y, Bhushan Gopaluni R, Cao Y, Heere M, et al. Data-driven capacity estimation of commercial lithium-ion batteries from voltage relaxation. Nat Commun 2022;13:2261.

Received 30 March 2025; Received in revised form 12 May 2025; Accepted 28 May 2025
Available online 5 June 2025
0360-5442/© 2025 Elsevier Ltd. All rights are reserved, including those for text and data mining, AI training, and similar technologies.