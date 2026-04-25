# Multi-step prediction of battery state of health based on self-supervised pre-training and transfer learning using the xPatch model
Zhu Yuan \(^{a,c}\), Zhongwei Deng \(^a\), Yvxin He \(^a\), Zhansheng Ning \(^{**}\), Jincheng Liu \(^c\)

\(^a\) School of Mechanical and Electrical Engineering, University of Electronic Science and Technology of China, Chengdu, 611731, China
\(^b\) Faculty of Electrical Engineering, Mathematics and Computer Science, University of Twente, 7522 NB, Enschede, the Netherlands
\(^c\) Jiangsu Advanced Energy Storage Technology Co. LTD, Nanjing, 210023, China

## A R T I C L E I N F O
**Keywords**: Lithium-ion battery; State of health; xPatch model; Self-supervised learning; Transfer learning

## A B S T R A C T
Battery state of health (SOH) is a critical parameter in battery management systems, as its accurate prediction ensures safe operation and efficient energy management. However, batteries experience complex nonlinear aging processes, and variations in materials or usage conditions lead to diverse degradation modes, limiting prediction accuracy. Moreover, single-step SOH prediction often fails to meet multi-scenario energy management requirements. To address these challenges, this paper proposes a multi-step SOH prediction method for lithium-ion batteries (LIBs) based on self-supervised transfer learning with the xPatch model. The xPatch model combines convolutional neural networks (CNNs) and multi-layer perceptrons (MLPs) as its backbone, while a dual-stream mechanism captures long-term degradation trends and cyclic characteristics, balancing accuracy and computational efficiency. To adapt to different degradation patterns, a self-supervised learning (SSL) strategy integrating reconstruction, denoising, and prediction is designed. This framework not only reconstructs degradation behaviors but also enhances robustness against noise, improving generalization across LIB types and conditions. The proposed method is validated on three LIB aging datasets. Experimental results show an average SOH \(R^2\) of 0.964, while transfer learning improved \(R^2\) by 2.1 % compared to direct training, confirming the effectiveness of the approach in achieving accurate and robust SOH forecasting.

## 1. Introduction
Lithium-ion batteries (LIBs) have become a core energy storage solution in fields such as electronic products and electric vehicles due to their significant advantages, including high energy density, lightweight, recyclability, and low pollution [1,2]. However, as charging and discharging cycles continue, a series of irreversible physical and chemical changes occur inside the battery, leading to an inevitable decline in its performance [3,4]. Therefore, accurately predicting the future state of health (SOH) of batteries has become particularly critical. On one hand, reliable SOH prediction is the foundation for ensuring the safe and stable operation of electrical equipment, enabling effective early warning of potential risks and preventing safety incidents caused by battery performance degradation, thereby ensuring the long-term reliability of the entire energy storage system [5,6]. On the other hand, forward-looking SOH prediction enables timely formulation of preventive maintenance plans and optimization of charging–discharging strategies, thereby mitigating capacity degradation and effectively extending battery service life. [7,8]. This not only reduces resource waste caused by premature battery failure and lowers the lifecycle cost but also provides strong support for energy conservation, emissions reduction, and reduced resource usage.

The operational status of LIBs is typically monitored and managed through a battery management system (BMS). SOH, as a fundamental parameter within the BMS, serves as the core quantitative indicator reflecting the current health status and degradation level of the battery [9]. The most commonly used definition of this indicator is: the percentage ratio of the maximum capacity that LIBs can achieve in their current state to their factory-specified nominal capacity [10]. Essentially, SOH characterizes the retention rate of the actual maximum energy (i.e., current maximum capacity) that the battery can release when discharged from a fully charged state to a specified cutoff voltage, relative to its initial design nominal capacity. As the number of battery cycles and usage time increase, the SOH value of the battery exhibits a declining trend. The SOH definition expression is as follows:
\[SOH=\frac{C_{m}}{C_{n}} × 100 \% \tag{1}\]
where, \(C_{m}\) represents the maximum capacity of the battery under its current state, and \(C_{n}\) denotes the nominal capacity of the battery. In Eq. (1), SOH is defined through a simple ratio. However, due to the internal electrochemical reactions occurring within LIBs during use and the varying operating conditions, \(C_{m}\) exhibits significant nonlinear characteristics. Consequently, SOH cannot adequately describe the degradation trajectory of LIBs using a simple mathematical expression. To address this, researchers have developed various SOH estimation methods aimed at improving the accuracy of SOH estimation. Currently, SOH estimation methods can be broadly categorized into two main types: model-based methods and data-driven methods [11–13].

Model-based methods involve establishing precise physical models, electrochemical models, or empirical models to mathematically describe the nonlinear relationship between SOH and its observable internal and external characteristics (such as battery temperature, voltage, cell number, internal resistance, and other parameters) [14]. Models developed using such approaches (e.g., equivalent circuit models, semi-empirical degradation models, or electrochemical models) generally comprise interrelated algebraic and/or differential equations designed to simulate the physicochemical processes or macroscopic degradation behavior of batteries [15–17]. For example, Sun et al. investigated two different equivalent circuit models for SOH estimation in both the frequency domain and time domain [15]. Park et al. designed a semi-empirical model considering electrochemical degradation in LIBs for SOH estimation under different aging conditions [18]. Laribi et al. achieved monitoring of battery degradation processes by combining a fractional-order electrochemical impedance model with harmonic analysis [19]. However, the effectiveness of such models highly depends on a deep understanding of battery mechanisms, and their structural parameters are often calibrated for specific battery systems or operational scenarios, which limits their generalization capability and application convenience. Data-driven methods, on the other hand, bypass the need for explicit modeling of complex internal aging mechanisms. Their core lies in directly utilizing a large amount of experimental measurement data accumulated from the historical operation of battery systems (such as voltage, current, temperature, capacity, and other time-series information), and automatically extracting aging patterns and feature patterns embedded in the data using statistical learning theory [20]. Through the training process, which continuously updates model parameters, data-driven methods can adaptively learn the degradation trajectory of batteries and predict their future SOH based on this. By avoiding complex mechanism modeling processes, data-driven methods typically offer greater flexibility and scalability in implementation and demonstrate strong adaptability to diverse battery data, making them increasingly favored by researchers in recent years [12]. Especially driven by the rapid development of deep learning technology, such methods have shown significant application potential in various complex system state assessment domains, including SOH estimation.

Recurrent neural networks (RNNs) are one of the most commonly used models for processing sequential data, but gradient vanishing or gradient explosion are their obvious shortcomings. These issues directly limit model performance, resulting in inadequate capabilities for modeling long-term dependencies [2]. To effectively mitigate the inherent defects of RNNs, the long short-term memory network (LSTM) was proposed, which innovatively introduces a gating mechanism based on the standard RNN structure. The unique gating mechanism endows the model with the ability to selectively remember and forget information, enabling it to better capture long-term dependencies. As a result, LSTM has been widely adopted and continuously developed in subsequent research [21]. For example, Xiao et al. employed a hybrid network combining convolutional neural networks and LSTM to reflect the degradation trend of SOH through charging voltage deviations [22]. Additionally, the simpler gated recurrent unit (GRU) has garnered significant attention. By simplifying the gating mechanism while maintaining the ability to capture long-term dependencies, GRU reduces computational complexity, making it a preferred choice for battery SOH estimation. For instance, Cui et al. proposed an architecture combining GRU and dynamic spatio-temporal attention to map the relationship between six different health features and SOH, validated on the NASA battery dataset [23]. Dhananjay Rao et al. studied a SOH estimation method combining Fourier resampling data processing technology with GRU networks, experimentally analyzing the effectiveness of GRU models in battery SOH estimation [24]. Dai et al. achieved SOH estimation using ridge regression and GRU models on health features within the 20 %–80 % charge state range (i.e., the typical usage pattern of LIBs) [25]. Extensions such as Bidirectional Long Short-Term Memory Networks (BiLSTM) and Bidirectional Gated Recurrent Units (BiGRU) enhance the model’s expressive capability by simultaneously combining the outputs of both forward and backward layers, enabling comprehensively capture bidirectional contextual information within the sequence. To enhance the model’s robustness against interference, Zhao et al. used empirical mode decomposition with a time-varying filter to extract battery degradation signals at different frequencies, then processed the feature signals at various frequencies via BiLSTM, demonstrating good generalization performance in SOH estimation across different datasets [26]. To improve SOH estimation accuracy, Quan et al. designed a Swarm Intelligence algorithm to optimize the hyperparameters of a hybrid model combining bidirectional time-convolutional networks and BiGRU, validated using NASA and CALCE datasets under different initial SOH conditions [27]. Although RNN-based models perform well in SOH estimation, they inevitably lose some early-stage sequence dependency information when modeling long sequences due to inherent structural limitations. The Transformer, which uses the attention mechanism (AM) as its core component, assigns weights to each point in the sequence based on importance, effectively alleviating the strong temporal dependencies in the sequence and successfully overcoming the shortcomings of RNN-based models. For example, Luo et al. used the Transformer model to capture features extracted from electrochemical impedance spectroscopy (EIS) for SOH estimation [28]. To further leverage the performance of the Transformer architecture and improve SOH estimation accuracy, Chen et al. proposed a separable LogSparse self-attention Transformer. This model replaces the traditional AM with a separable LogSparse self-attention mechanism while improving the decoder component, thereby reducing computational complexity while enhancing SOH estimation performance [29].

Single-step battery SOH prediction may not satisfy diverse engineering requirements. Comprehensive daily usage and management needs of LIBs often require multi-step SOH predictions with varying forecasting horizons. For instance, single-step predictions are suitable for real-time health status updates in BMS, four-step predictions support intra-day charge-discharge strategy optimization, eight-step predictions help identify potential degradation trends to trigger preventive maintenance, while sixteen-step predictions provide critical data for estimating battery remaining service life and replacement decisions. The capability of multi-step prediction not only reflects a model’s temporal generalization performance but also directly addresses decision-making needs across different temporal scales in practical applications. Currently, researchers are increasingly focusing on multi-step battery SOH prediction studies. For example, Wang et al. introduced dynamic graph attention on top of the Transformer model to capture battery health features across both spatial and temporal dimensions, achieving multi-step SOH prediction on the MIT battery dataset [30]. Huang et al. implemented a multi-step ahead SOH prediction for batteries by integrating spatiotemporal attention with multi-modal feature fusion [31].

Although the above data-driven SOH estimation methods have achieved good results and demonstrated great application potential, a key limitation is that the current mainstream research paradigm is still based on a fully supervised learning framework. This paradigm requires the model to rely on a large amount of data samples with accurate target labels during the training phase. However, the extreme dependence of such methods on high-quality labeled data constitutes a bottleneck for their practical application, and often only a very limited number of labeled samples are available for model training. The significant gap between data scarcity and the demand for high-quality labeled data undoubtedly poses severe challenges for efficient and accurate battery SOH degradation research. To address the challenges of data scarcity and labeling bottlenecks, researchers have actively explored two emerging paradigms—transfer learning (TL) and self-supervised learning (SSL)—as effective solutions [32,33]. Under the TL framework, the core idea is to alleviate data constraints in the target domain through knowledge transfer. First, a base model is trained on a data-rich source domain, where it learns general battery degradation feature representations or predictive capabilities. Then, using specific transfer techniques, the pre-trained model or the knowledge it has learned is transferred to the target domain. SSL leverages the intrinsic structure or attributes of the data itself to automatically extract and learn general feature representations from labeled data, thereby reducing reliance on manual labeling. For example, Che et al. proposed a probabilistic regression LSTM model to achieve transfer learning on LIBs with similar degradation patterns [34]. Li et al. designed a cloud-based battery health management framework, using deep TL methods to construct battery SOH estimators for different types of electric vehicles [35]. SSL can extract deep-level feature information inherent in the data from abundant unlabeled measurement data, then fine-tune the model using labeled data to achieve knowledge transfer between different datasets. In SOH estimation, Che et al. employed an SSL strategy to pre-train the model using unlabeled data for text learning, with only three labeled sample data points used for training SOH estimation models under various conditions [36]. Fan et al. proposed a deep learning framework combining supervised learning and SSL, where the SSL component extracts battery hidden layer degradation information from unlabeled data [37]. Furthermore, data-driven battery state prediction methods typically assume accurate data, yet the BMS data collected during LIBs’ actual operation may be imperfect due to various influencing factors, which could directly or indirectly affect the accuracy of state prediction. Wang et al. investigated the adaptability of noise matrices under low data transmission accuracy [38]. Wu et al. proposed that non-Gaussian noise might reduce algorithmic accuracy [39]. Li et al. developed an enhanced iTransformer model transfer learning method to eliminate input noise, thereby improving the precision of state of health (SOH) and charge state (SOC) outputs [40].

However, the aforementioned data-driven SOH prediction methods still face the following challenges:
1. Although Transformer-based models effectively address the issue of information loss that becomes increasingly severe as sequence length increases in RNN-based models, they still face challenges in fully exploiting the temporal correlations within time-series data. Additionally, the high computational complexity of AM calculations leads to high model training costs, which may limit the practical application performance of such models in SOH prediction for BMS.
2. Most SSL methods overly focus on the macro-level representation of battery degradation trends while neglecting systematic measurement errors caused by hardware characteristics of different BMS models or other factors in real-world scenarios. This may weaken the model’s generalization ability.
3. Most current SOH prediction methods focus on single-step SOH prediction and cannot directly output the SOH degradation trajectory over continuous cycle periods. Single-step SOH prediction alone cannot meet battery management requirements such as battery replacement planning.

To address these issues, this paper investigates an xPatch model self-supervised transfer learning method for multi-step SOH prediction in LIBs. The main contributions of this study are as follows:
1. The xPatch model is used to learn LIB health features. This model employs a convolutional neural networks (CNNs) and a multi-layer perceptrons (MLPs) as the backbone network, utilizing a dual-stream mechanism to capture the long-term degradation trends and periodic characteristics of LIBs. This design reduces computational costs while ensuring the accuracy of SOH prediction.
2. A SSL method based on reconstruction-denoising-prediction is designed to characterize LIB degradation patterns. This SSL method not only learns battery aging patterns through data reconstruction but also introduces a denoising process to enhance the model’s generalization capability.
3. Multi-step SOH prediction with enough accuracy is achieved to meet the growing demands of battery management.
4. The proposed method is validated on three different battery degradation datasets. The results demonstrate that the designed SOH prediction method exhibits good accuracy and generalization capability.

The remainder of this paper is structured as follows: Section 2 provides a detailed description of the battery datasets. Section 3 elaborates on the methodological framework of this study. Section 4 evaluates and analyzes the method on the HUST, MIT, and XJTU battery aging datasets. Section 5 summarizes the entire paper.

## 2. Battery datasets and feature extraction
In this study, we used the degradation data of lithium iron phosphate/graphene cells under different discharge schemes collected by the HUST Power and Energy Storage Battery Laboratory [41], the battery aging dataset collected by the MIT Stanford Toyota Research Center [42], and the battery degradation data tested by XJTU [43] to validate the proposed SOH prediction method. The specific details of the dataset usage are shown in Table 1. Taking the 1-1 cell data from the HUST dataset, the first cell data from the first batch of the MIT dataset, and the first cell data from batch-1 of the XJTU dataset as examples, Fig. 1 illustrates the current and voltage curves of the three LIB aging datasets at different cycle numbers, as well as the SOH curves varying with cycle numbers. In actual LIB usage, there are significant differences in user habits, and batteries exhibit regularity during charging, with most charging protocols adopting a constant current-constant voltage (CC-CV) mode. The fluctuations in the SOH of MIT data are primarily caused by significant noise in SOH measurements, which results from capacity variations due to equipment failures during discharge strategy execution.

**Table 1 Basic parameters of different LIBs in the data set.**
| Dataset | Battery material | Discharge cut-off voltage | Charge cut-off voltage | Nominal capacity | Experimental temperature | Sampling frequency |
| --- | --- | --- | --- | --- | --- | --- |
| HUST | LiFePO4 | 2.0 V | 3.6 V | 1.1 Ah | 30 °C | 0.2 Hz |
| MIT | LiFePO4 | 2.0 V | 3.6 V | 1.1 Ah | 30 °C | 1 Hz |
| XJTU | LiNi0.5Co0.2Mn0.3O2 | 2.5 V | 4.2 V | 2.0 Ah | Room Temperature | 1 Hz |

As shown in Fig. 1, all three LIB aging datasets adopt a charging mode where CC charging is followed by CV charging until full charge. Therefore, this paper uses 16 health features (HFs) extracted based on the charging stage for SOH prediction. The above HFs include: mean voltage and current, standard deviation of voltage and current, kurtosis of voltage and current, skewness of voltage and current, slope of voltage and current, entropy of voltage and current, cumulative charge during CC and CV stages, and charging duration during CC and CV stages. The specific calculation equations are as follows:
\[\overline{f}=\frac{1}{N} \sum_{k=1}^{N} f_{k} \tag{2}\]
\[\sigma=\sqrt{\frac{1}{N-1} \sum_{k=1}^{N}\left(f_{k}-\overline{f}\right)^{2}} \tag{3}\]
\[kur=\frac{\sum_{k=1}^{N}\left(f_{k}-\overline{f}\right)^{4}}{(N-1) \sigma^{4}} \tag{4}\]
\[skew =\frac{\sum_{k=1}^{N}\left(f_{k}-\overline{f}\right)^{3}}{(N-1) \sigma^{3}} \tag{5}\]
\[slope =\frac{f_{end }-f_{start }}{t_{end }-t_{start }} \tag{6}\]
\[ent =-\sum_{k=1}^{N} f_{k} \cdot log \left(f_{k}\right) \tag{7}\]
\[\Delta Q=\sum_{k=1}^{N} I_{k} \cdot t_{k} \tag{8}\]
\[\Delta t=t_{end }-t_{start } \tag{9}\]
where, \(f\) represents voltage and current, \(k\) indicates the \(k\)-th sampling time, \(N\) denotes the number of voltage and current values measured during the charging phase, \(t\) is the sampling time, \(t_{start }\) and \(t_{end }\) respectively indicate the start and end times of the CC or CV phase. Fig. 2 illustrates the extracted health features (HFs) from different test batteries in the HUST dataset. As shown in the HF curves of various batteries in Fig. 2, different HF components exhibit distinct trends as the SOH of LIBs changes. As shown in Fig. 3(a), the correlation coefficients between the maximum battery capacity and most HF values exhibit strong correlations, with absolute values exceeding 0.6. Based on these trends, we can plot the relationship curve between the SOH of lithium-ion batteries and HF. We can describe the degradation process of LIBs using the relationship trends between the different HF and SOH.

We used t-distributed stochastic neighbor embedding (t-SNE) to analyze the differences in aging characteristics among three different battery datasets. As shown in Fig. 3(b), the three datasets exhibit significantly different clustering patterns in the low-dimensional space, indicating distinct degradation trajectories. The extended U-shaped manifold structure in the HUST dataset suggests that HF experiences significant nonlinear decline during aging. The nearly linear path distribution in the XJTU dataset indicates that the aging process in this dataset is driven by a dominant aging mechanism. The tight distribution in the MIT dataset indicates that the LIBs are in an early usage stage. There are clear boundaries among the three datasets in the t-SNE plot, reflecting that the degradation paths of different LIBs under varying materials or usage conditions differ significantly, posing challenges for SOH prediction across different models and usage states. Additionally, since the extracted HF values vary significantly in magnitude, to avoid the model being overly biased toward HF values in a particular magnitude range, we standardized the data using the following equation:
\[h_{i}'=\frac{h_{i}-\overline{h}}{\sigma} \tag{10}\]
where, \(h_{i}\) is the \(i\)-th value of different HF, \(h'\) is the standardized value, \(\bar{h}\) is the average value of different HF, and \(\sigma\) is the standard deviation of different HF.

## 3. Methodology
This study designs a multi-step SOH prediction method applicable to different LIBs based on the xPatch model. The method constructs a reconstruction-denoising-prediction SSL method based on the xPatch model for pre-training to characterize the degradation patterns of LIBs and then uses TL technology to perform SOH prediction with various step lengths on different batteries. In this section, the following subsections will detail the xPatch model, the pre-training method, and the concepts related to TL based on parameter transfer. Fig. 4 illustrates the overall framework of the proposed multi-step SOH prediction method for batteries.

### 3.1. xPatch model
Various time-series prediction models based on RNNs have garnered attention in SOH prediction tasks, but their ability to capture long-term dependencies in LIB aging sequences is limited due to the serial structure of RNNs. In contrast, the Transformer architecture does not rely on recursive operations to learn temporal dependencies in sequences, thereby enhancing its ability to capture long-term dependencies. However, its core structure, the multi-head attention (MHA) mechanism, scales rapidly with increasing sequence length (when the sequence length is \(L\), the spatial complexity of MHA is \(O(L^{2})\)). As \(L\) increases, the computational cost increases quadratically, which increases the training cost of the model. [44]. The space complexity of single-layer CNN and MLP is \(O(L)\). In general, models composed of multiple layers of CNNs or MLPs are commonly used, although this increases the model’s space complexity. However, when the number of layers is less than \(L\), the space complexity remains relatively small. Therefore, this paper selects the xPatch model, which uses CNNs and MLPs as the backbone network, to capture the LIBs degradation model. This design reduces computational costs while ensuring the accuracy of SOH. The overall architecture of the xPatch [45] model is shown in Fig. 5. Given a sequence \(X \in \mathbb{R}^{D ×L}\) of length \(L\) and \(D\) features, the computational steps of the xPatch model are as follows:

Step 1: Perform channel-independent operations on the sequence to obtain each feature sequence \(X^{(d)}=[x_{1}^{d}, x_{2}^{d}, \cdots, x_{L}^{d}] \in \mathbb{R}^{1 ×L}(d=1,2, \cdots, D)\)

Step 2: Use the xPatch backbone, consisting of a CNNs and an MLPs, to extract feature information from each feature sequence block. The detailed structure of the xPatch backbone is shown in Fig. 6. First, the exponential moving average (EMA) method is used to decompose each feature sequence into a cyclical component and a trend component by assigning greater weights to data at later time points. To enhance the robustness of battery SOH prediction, this paper employs the EMA decomposition method to split the SOH sequence into trend and fluctuation components. The trend component primarily characterizes the long-term degradation pattern driven by irreversible internal aging mechanisms within the battery. The fluctuation term reflects the impact of external operating conditions and measurement noise on SOH prediction. It is important to note that this decomposition is not intended to precisely decouple complex internal aging mechanisms. Rather, it serves as an effective engineering approach to isolate stable long-term trends and analyze the short-term effects of external conditions on SOH. For each feature sequence \(X^{(d)}\) starting from data point \(l=1\), the cyclical component and trend component obtained after EMA processing can be expressed as:
\[s_{l}^{d}=\lambda x_{l}^{d}+(1-\lambda) x_{l-1}^{d}, l>1 \tag{11}\]
\[X_{tre}^{(d)}=s_{l}^{d} \tag{12}\]
\[X_{sea}^{(d)}=X^{(d)}-X_{tre}^{(d)} \tag{13}\]
where, \(\lambda\) is the smoothing factor, \(0<\lambda<1\) (in this study \(\lambda= 0.3\)), \(X_{tre}^{(d)}\) is the trend component, and \(X_{sea}^{(d)}\) is the periodic component. Then, the obtained \(X_{sea}^{(d)}\) is subjected to patch operation to highlight the periodic features in the sequence and improve the pattern capture ability of the model. The specific process of patch operation is as follows:
\[X_{sea, }^{(d)}=\left[x_{sea, 1}^{(d)}, x_{sea , 2}^{(d)}, \cdots, x_{sea , P}^{(d)}\right] \in \mathbb{R}^{N × P} \tag{15}\]
\[N=\left\lfloor\frac{L-P}{S}\right\rfloor+2 \tag{16}\]
where, \(P\) is the sequence length after the patch operation (in this study \(P= 16\)), \(N\) is the number of patches, and \(S\) is the stride (in this study \(S= 16\)). Data embedding of the obtained patch sequence can yield:
\[Y_{1}^{(d)}= BatchNorm\left(\sigma\left(Embed\left(x_{sea, p}^{(d)}\right)\right)\right) \in \mathbb{R}^{N × P^{2}} \tag{17}\]
where, BatchNorm refers to batch normalization, \(\sigma\) refers to the GELU activation function, and Embed refers to data embedding. Subsequently, deep convolution, residual flow, and point convolution are used to capture the degenerate patterns in the periodic components, as detailed below:
\[Y_{2}^{(d)}=BatchNorm\left(\sigma\left(DepthConv\left(Y_{1}^{(d)}\right)\right)\right) \in \mathbb{R}^{N × P^{2}} \tag{18}\]
\[Y_{3}^{(d)}=BatchNorm\left(\sigma\left(PointConv\left(Y_{2}^{(d)}\right)\right)\right) \in \mathbb{R}^{N × P^{2}} \tag{19}\]
\[Y_{4}^{(d)}=Flatten\left(Y_{3}^{(d)}\right) \in \mathbb{R}^{1 × NP^{2}} \tag{20}\]
where, DepthConv refers to depth convolution operation, PointConv refers to point convolution operation, and Flatten refers to matrix flattening operation. For trend components, an MLP architecture is used to capture more prominent battery capacity degradation characteristics in trend components through average pooling and layer normalization. The calculation expression is as follows:
\[Y_{5}^{(d)}=LayerNorm\left(AvgPool\left(Liner\left(X_{true }^{(d)}\right), k=2\right)\right) \in \mathbb{R}^{1 \times(W / 2)} \tag{22}\]
where, LayerNorm is a layer normalization operation, AvgPool is an average pooling operation (with a kernel size of 2), and Liner is a linear transformation operation.

Step 3: Concatenate the feature extraction results of the cyclical component and trend component, then obtain the target length prediction result for each feature through a linear transformation.
\[Y^{(d)}=Liner\left(Con\left(Y_{5}^{(d)}, Y_{8}^{(d)}\right)\right) \in \mathbb{R}^{1 × T} \tag{25}\]

Step 4: Combine the prediction results of each feature to obtain the output of the xPatch model:
\[Y=Con\left(Y^{(1)}, Y^{(2)}, \cdots, Y^{(D)}\right) \in \mathbb{R}^{D × T} \tag{26}\]

### 3.2. Self-supervised learning pre-training
Self-supervised learning (SSL) enables representation learning without manual annotations by constructing pre-training tasks directly from raw data. Typical tasks include mask reconstruction and denoising, which guide models to capture intrinsic structural patterns and meaningful feature representations [46,47]. In this study, we adopted a SSL technique based on reconstruction-denoising-prediction for the xPatch model used in the pre-training of LIBs degradation patterns. The pre-training process is shown in Stage 2 of Fig. 3. To ensure the model can fully learn the feature time-dependent relationships during LIB degradation, we also performed predictions on the extracted HFs sequences to characterize their temporal relationships. Inspired by data reconstruction and noise removal SSL methods and to better capture the temporal relationships of HFs, we applied the reconstruction-denoising-prediction SSL method to the battery SOH domain to extract deep abstract information during battery usage.

The core process of data reconstruction involves randomly masking (setting to zero) a certain proportion of the HFs sequence and recording the position indices of the zeroed data points in the sequence. Then, the xPatch model is used to reconstruct the masked data and minimize the loss value between the reconstructed data and the original data, thereby driving the model to more deeply capture and understand the potential degradation patterns in the HFs sequence. The loss function used in the reconstruction process is defined as follows:
\[L_{r}=\frac{1}{R} \sum_{r=1}^{R}\left(a_{r}-\hat{a}_{r}\right)^{2} \tag{27}\]
where, \(R\) is the number of reconstructed data, \(a_{r}\) is the \(r\) th mask value, and \(\widehat{a}_{r}\) is the \(r\) th reconstructed value.

The core process of noise removal involves introducing noise into the original HFs sequence (in this study, we introduced Gaussian white noise with a mean of 0 and a variance of 0.1) and minimizing the loss value between the denoised data and the original data through the xPatch model. This enables the model to learn the intrinsic structure and robust feature representation of the HFs sequence data, thereby improving the model’s robustness. The loss function used in the noise removal process is defined as follows:
\[L_{n}=\frac{1}{L} \sum_{l=1}^{L}\left(a_{l}-\hat{a}_{l}\right)^{2} \tag{28}\]
where, \(L\) is the number of original data points, \(a_{1}\) is the \(l\)-th original value, and \(\widehat{a}_{1}\) is the \(l\)-th denoised value.

The core process of data prediction involves using the xPatch model to predict future data based on data within the HFs sequence review window, calculating the minimum loss value between the predicted value and the original value. This allows the model to better learn the temporal dynamics of HFs, especially the evolutionary patterns and dependencies from the current state to future decline states, thereby improving the model’s modeling and prediction capabilities. The loss function used in the data prediction process is defined as follows:
\[L_{p}=\frac{1}{P} \sum_{p=1}^{P}\left(a_{p}-\hat{a}_{p}\right)^{2} \tag{29}\]
where, \(P\) is the number of predicted data points, \(a_{p}\) is the \(P\)-th original value, and \(\widehat{a}_{p}\) is the \(P\)-th predicted value.

In order to simplify and ensure the balanced contribution of each self-supervised objective, we assign equal weights to the three loss terms in Eqs. (27)–(29), allowing us to obtain a loss function to guide the pretraining weight updates of the xPatch model.

### 3.3. Transfer learning
When the usage scenarios (such as charging and discharging protocols, ambient temperature) or battery materials (such as positive and negative electrode formulations) change, the model often struggles to adapt to these changes, leading to a decline in prediction performance [48]. Fig. 7(a)–(c) illustrates the maximum mean discrepancy (MMD) between pairwise comparisons of three distinct datasets. The results demonstrate that MMD values under four different radial basis function (RBF) kernels all remain below 0.1, indicating that despite variations in application scenarios and battery materials across the datasets, the 16 HF features extracted in Section 2 exhibit high consistency. This consistency makes them particularly suitable for SOH prediction across different battery models using the TL strategy. Using the pre-training data from Table 2 (presented in Section 4.1) as source domain data and HUST data from the transfer learning section as target domain, we analyzed the MMD between the two domains. The MMD values under four different RBF kernels are shown in Fig. 7(d), where the maximum MMD value is only 0.0062. This is primarily due to the use of data from source domain under different conditions compared to the target domain’s HUST dataset, which further reduced the feature distribution differences between the domains. Consequently, the MMD value shows a significant decrease compared to those in Fig. 7(a)–(c). Based on the analysis above, this paper proposes the TL method to enable the xPatch model to adapt to differences between different LIBs. The core idea of TL is to learn aging feature information from LIBs in the source domain and transfer it to the target domain. Freezing part or all of the model parameters in highly related tasks is the most common strategy in transfer learning. Although LIB usage conditions and internal materials may vary, their core electrochemical degradation mechanisms are typically similar, and the tasks in the source and target domains are fundamen-tally SOH prediction. Therefore, this paper employs a transfer learning approach with partial parameter freezing to achieve robust SOH prediction under varying LIB conditions. The specific strategy is illustrated in Fig. 7(e). By freezing the CNN portion and updating only the MLP layer, an asymmetric fine-tuning strategy is formed. This strategy leverages the stability of low-level temporal features (extracted by the CNN) across diverse battery types and operating conditions, while the high-level representations (learned by the MLP) are tailored to specific degradation patterns in the target domain. This approach effectively transfers knowledge while avoiding overfitting to the limited target data. This design not only preserves the generality of the pre-trained feature extractor but also significantly enhances training stability and computational efficiency, laying a crucial foundation for constructing battery SOH prediction models capable of adapting to complex real-world scenarios.

## 4. Experiment
### 4.1. Experimental setup
In this study, the SOH prediction framework for xPatch model self-supervised transfer learning was constructed under the following software environment: Windows 11 operating system, PyCharm 2025.1 editor, and PyTorch 2.7.0 deep learning framework software; and the following hardware environment: Intel Core i7-12800HX CPU and RTX 3080 Ti Laptop GPU. The data shown in Table 2 was used for model training, validation, and testing at different stages, and the Adam optimizer was employed to update the xPatch model parameters. The xPatch model parameter settings are detailed in Table 3. The model’s SOH prediction performance was evaluated using the mean absolute error (MAE), root mean square error (RMSE), and coefficient of determination \((R^{2})\). The specific calculation formulas for these evaluation metrics are as follows:
\[MAE=\frac{1}{T} \sum_{t=1}^{T}\left|SOH_{t}-\hat{SOH}_{t}\right| \tag{30}\]
\[RMSE=\sqrt{\frac{1}{T} \sum_{t=1}^{T}\left(SOH_{t}-\hat{SOH}_{t}\right)^{2}} \tag{32}\]
\[R^{2}=1-\frac{\sum_{t=1}^{T}\left(SOH_{t}-\hat{SOH}_{t}\right)^{2}}{\sum_{t=1}^{T}\left(SOH-\hat{SOH}_{t}\right)^{2}} \tag{33}\]
where, \(T\) is the SOH prediction length, \(SOH_{t}\) and \(\hat{SOH}_{t}\) are the \(t\)-th SOH measurement value and estimated value, respectively, and \(SOH\) is the average value of the SOH measured values. To evaluate the comprehensive performance of the models, we considered the impact of model parameters and three evaluation indicators on the comprehensive performance of the models. We adopted comprehensive efficiency score (CES) to evaluate the comprehensive performance of each model, and the specific calculation method is as follows:
\[CES=P_{norm}+MAE_{norm}+RMSE_{norm}+R_{norm }^{2} \tag{34}\]
where, \(P_{norm }\) represents the standardized values of different model parameters, \(MAE _{norm }\) the standardized values of MAE across models, \(RMSE _{norm }\) the standardized values of RMSE across models, and \(R_{norm }^{2}\) the standardized values of \(R^{2}\) across models.

**Table 2 Specific details of data set usage.**
| Purpose | Training set | Validation set | Test set |
| --- | --- | --- | --- |
| Pre-training | The ninth and tenth batches of data from the HUST data set, the third batch of data from the MIT data set, and the second and third batches of data from the XJTU data set | × | × |
| Model comparison | The first 50 % of data Nos. 3 – 8 from the seventh batch of the HUST data set | The last 50 % of data Nos. 3 – 8 from the seventh batch in the HUST data set | Data Nos. 1 and 2 in the seventh batch of the HUST data set |
| | The first 50 % of data Nos. 31 – 36 from the second batch in the MIT data set | The first 50 % of data Nos. 31 – 36 from the second batch in the MIT data set | Data Nos. 37 and 38 from the second batch in the MIT data set |
| | The first 50 % of data Nos. 3 – 8 in the fourth batch of the XJTU data set | The last 50 % of data Nos. 3 – 8 in the fourth batch of the XJTU data set | Data Nos. 1 and 2 in the fourth batch of the XJTU data set |
| Transfer learning | The first 50 % of data Nos. 5 – 8 in the first batch of the HUST data set | The last 50 % of data Nos. 5 – 8 in the first batch of the HUST data set | Data Nos. 1 – 4 in the first batch of the HUST data set |
| | The first 50 % of data Nos. 6, 7, 9, and 10 in the first batch of the MIT data set | The last 50 % of data Nos. 6, 7, 9, and 10 in the first batch of the MIT data set | Data Nos. 1, 2, 3, and 5 from the first batch of the MIT data set |
| | The first 50 % of data Nos. 5 – 8 in the sixth batch of the XJTU data set | The last 50 % of data Nos. 5 – 8 in the sixth batch of the XJTU data set | Data Nos. 1 – 4 in the sixth batch of the XJTU data set |

**Table 3 xPatch model parameter settings.**
| Model parameters | Pre-training | Transfer learning |
| --- | --- | --- |
| Sequence length | 30 | 30 |
| Patch length | 16 | 16 |
| Stride | 16 | 16 |
| CNN1 kernel size | 16 | 16 |
| CNN1 stride | 16 | 16 |
| CNN2 kernel size | 1 | 1 |
| CNN2 stride | 1 | 1 |
| Epochs | 200 | 50 |
| Loss function | HuberLoss | MSELoss |
| Batch size | 8 | 8 |
| Learning rate | 0.001 | 0.0005 |

### 4.2. Comparison among different models
To systematically evaluate the performance of the xPatch model in battery SOH prediction, this section compares it with the attention-based Transformer [49], PatchTST [44], and the linear baseline model DLinear [50]. The detailed parameter configurations of all comparison models are shown in Table 4. It is worth noting that we use the MSE loss function for parameter updates in all models. In this section, we used three battery aging datasets to validate the performance of the models. On the HUST dataset, we selected the data from batteries No. 1 and No. 2 in the seventh batch as validation data, naming them H7-1 and H7-2, respectively. On the MIT data set, we selected the data from batteries No. 37 and No. 38 in the second batch as validation data, naming them M2-37 and M2-38, respectively. On the XJTU data set, we selected the data from batteries 1 and 2 in fourth batch as validation data, naming them X4-1 and X4-2, respectively. Fig. 8 shows the SOH curves of xPatch and its comparison models on different test sets. Fig. 8 presents the average values of different SOH prediction length evaluation metrics for various models across different datasets in a radar chart format. The SOH evaluation metrics are shown in Table 5, where output lengths are denoted as O.

**Table 4 Comparison of model parameter settings.**
| Model parameters | Transformer | PatchTST | DLiner |
| --- | --- | --- | --- |
| Sequence length | 30 | 30 | 30 |
| Patch length | × | 16 | × |
| Stride | × | 16 | × |
| Model dimension | 16 | 16 | × |
| Number heads | 8 | 8 | × |
| Encoder layers | 4 | 4 | × |
| Decoder layers | 1 | × | × |
| Feed forward dimension | 64 | 64 | × |
| Moving average | × | × | 25 |
| Batch size | 8 | 8 | 8 |

**Table 5 Evaluation indicators for SOH prediction of different models.**
| Model | | Transformer | | | DLiner | | | PatchTST | | | xPatch | | |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| | Evaluation indicators | MAE(%) | RMSE(%) | \(R^2\) | MAE(%) | RMSE(%) | \(R^2\) | MAE(%) | RMSE(%) | \(R^2\) | MAE(%) | RMSE(%) | \(R^2\) |
| H7-1 | O = 1 | 1.036 | 1.614 | 0.95 | 0.730 | 0.746 | 0.979 | 0.898 | 0.913 | 0.974 | 0.558 | 0.566 | 0.983 |
| | O = 4 | 1.239 | 2.189 | 0.908 | 0.978 | 1.003 | 0.970 | 1.391 | 1.407 | 0.962 | 0.980 | 0.985 | 0.971 |
| | O = 8 | 2.133 | 2.957 | 0.833 | 1.37 | 1.389 | 0.963 | 1.671 | 1.683 | 0.946 | 1.290 | 1.294 | 0.968 |
| | O = 16 | 2.548 | 3.556 | 0.758 | 1.696 | 1.722 | 0.943 | 1.813 | 1.833 | 0.935 | 1.410 | 1.420 | 0.961 |
| H7-2 | O = 1 | 2.053 | 2.912 | 0.843 | 0.942 | 0.956 | 0.983 | 1.085 | 1.099 | 0.977 | 0.799 | 0.808 | 0.987 |
| | O = 4 | 1.940 | 3.485 | 0.775 | 1.202 | 1.224 | 0.972 | 1.569 | 1.585 | 0.953 | 1.195 | 1.201 | 0.973 |
| | O = 8 | 2.681 | 4.371 | 0.646 | 1.345 | 1.366 | 0.965 | 1.651 | 1.664 | 0.948 | 1.285 | 1.290 | 0.969 |
| | O = 16 | 3.195 | 5.049 | 0.526 | 1.758 | 1.785 | 0.940 | 1.679 | 1.703 | 0.946 | 1.395 | 1.406 | 0.963 |
| M2-37 | O = 1 | 0.669 | 0.711 | 0.959 | 0.401 | 0.614 | 0.969 | 0.637 | 0.952 | 0.926 | 0.394 | 0.554 | 0.975 |
| | O = 4 | 0.614 | 0.632 | 0.967 | 0.565 | 0.995 | 0.920 | 0.940 | 1.298 | 0.864 | 0.487 | 0.609 | 0.970 |
| | O = 8 | 0.658 | 0.699 | 0.960 | 0.819 | 1.189 | 0.886 | 0.961 | 1.288 | 0.866 | 0.538 | 0.649 | 0.966 |
| | O = 16 | 0.703 | 0.748 | 0.955 | 0.789 | 1.340 | 0.856 | 0.888 | 1.429 | 0.836 | 0.526 | 0.847 | 0.942 |
| M2-38 | O = 1 | 1.132 | 1.305 | 0.851 | 0.586 | 1.080 | 0.898 | 0.75 | 1.337 | 0.844 | 0.493 | 0.969 | 0.918 |
| | O = 4 | 0.869 | 1.097 | 0.894 | 0.593 | 1.158 | 0.883 | 0.746 | 1.29 | 0.854 | 0.364 | 0.791 | 0.945 |
| | O = 8 | 1.060 | 1.221 | 0.871 | 0.758 | 1.438 | 0.821 | 0.834 | 1.508 | 0.803 | 0.497 | 0.985 | 0.916 |
| | O = 16 | 1.110 | 1.252 | 0.865 | 0.951 | 1.563 | 0.790 | 0.945 | 1.621 | 0.775 | 0.700 | 1.189 | 0.878 |
| X4-1 | O = 1 | 1.406 | 1.829 | 0.845 | 0.762 | 0.962 | 0.957 | 0.912 | 1.132 | 0.940 | 0.599 | 0.721 | 0.975 |
| | O = 4 | 1.441 | 1.828 | 0.845 | 0.891 | 1.074 | 0.946 | 1.036 | 1.212 | 0.932 | 0.756 | 0.800 | 0.970 |
| | O = 8 | 1.439 | 1.910 | 0.830 | 0.783 | 1.094 | 0.944 | 0.945 | 1.221 | 0.930 | 0.737 | 0.858 | 0.965 |
| | O = 16 | 1.966 | 2.433 | 0.723 | 0.963 | 1.351 | 0.914 | 1.094 | 1.467 | 0.899 | 0.679 | 0.920 | 0.960 |
| X4-2 | O = 1 | 0.916 | 1.113 | 0.931 | 0.863 | 1.253 | 0.912 | 1.024 | 1.454 | 0.882 | 0.677 | 0.919 | 0.952 |
| | O = 4 | 0.811 | 1.291 | 0.907 | 0.597 | 1.052 | 0.938 | 0.778 | 1.222 | 0.916 | 0.906 | 0.988 | 0.945 |
| | O = 8 | 0.899 | 1.597 | 0.857 | 0.768 | 1.287 | 0.907 | 0.756 | 1.347 | 0.898 | 0.774 | 1.025 | 0.941 |
| | O = 16 | 1.105 | 2.585 | 0.625 | 1.108 | 1.835 | 0.811 | 1.245 | 1.948 | 0.787 | 0.797 | 1.260 | 0.911 |
| Average value | | 1.401 | 2.016 | 0.839 | 0.926 | 1.228 | 0.919 | 1.106 | 1.413 | 0.899 | 0.785 | 0.961 | 0.954 |

**Table 6 Number of parameters in different models.**
| Model | Transformer | DLiner | PatchTST | xPatch |
| --- | --- | --- | --- | --- |
| O = 1 | 19633 | 62 | 13441 | 8816 |
| O = 4 | 19633 | 248 | 13540 | 9615 |
| O = 8 | 19633 | 496 | 13672 | 10875 |
| O = 16 | 19633 | 992 | 13936 | 13067 |
| Average parameters | 19633 | 450 | 13648 | 10594 |
| CES | 0 | 3.214 | 1.885 | 3.471 |

Based on the SOH prediction results shown in the above figures and tables, the following conclusions can be drawn:
1. As can be seen from the SOH prediction curve in Fig. 8, the Transformer model performs the worst overall under different SOH output lengths. This is primarily because the Transformer model’s global attention focuses on the overall degradation trend of the battery while ignoring certain local degradation trend features, leading to poor SOH prediction performance across different lengths. The DLiner model abandons the attention structure and introduces a linear layer decomposition strategy to decompose the sequence into trend components and periodic components, simultaneously focusing on both the overall degradation trend and local details of LIBs. This improves the accuracy of SOH prediction compared to the Transformer model. The PatchTST model performs patch operations on the sequence and uses only the Transformer encoder to extract features, enabling it to focus on local degradation trends of LIBs while reducing error accumulation, thereby improving prediction performance compared to the Transformer model. The xPatch model performs best overall across different LIBs data. By applying sequence patching and decomposition strategies, it effectively extracts trend and periodic components from the LIBs degradation model, significantly improving the model’s SOH prediction accuracy.
2. As shown in Fig. 9(a) and (b), the xPatch model has the smallest MAE and RMSE area in six test data sets, while the \(R^{2}\) area shown in Fig. 9(c)has the largest area. This indicates that the xPatch model adopted in this paper demonstrates outstanding performance in SOH prediction.
3. The evaluation metrics for different SOH output lengths in Table 5 show that as the output length increases, the MAE and RMSE of the model tend to rise, while the \(R^{2}\) tends to decrease. However, the model adopted in this paper achieves the best performance across the three evaluation metrics, with an average MAE of 0.785 %, an average RMSE of 0.961 %, and an average \(R^{2}\) of 0.954 across different datasets and output lengths.
4. Combining the prediction results of the above models as shown in the number of model parameters in Table 6, compared to the Transformer and PatchTST models, the xPatch model used in this paper achieves better performance with fewer parameters. Although the DLiner model has fewer parameters than the xPatch model, a linear model composed solely of MLPs cannot effectively capture the nonlinear features exhibited during the degradation process of LIBs. The xPatch model not only uses MLPs but also employs CNNs, which, although increasing model complexity, improves prediction performance. By balancing the trade-off between model performance and computational complexity, the xPatch model achieves good prediction performance while maintaining model complexity. The CES index calculated using the above Eq. (34) that the Transformer model performed the worst across all standardized metrics, with its CES value being the smallest at 0, signifying the poorest overall performance. Among the four models, the xPatch model achieved the highest CES value of 3.471, demonstrating its exceptional capability in balancing model parameters and SOH prediction performance.

### 4.3. Comparison of different strategies
In this section, to evaluate the generalization capability and effectiveness of the TL prediction strategy in estimating SOH under different operating conditions or with different battery materials, we compared it with two benchmark strategies: direct training (DT) and standard pre-training (PT). Specifically, when implementing the TL strategy (covering all stages in the proposed framework in Fig. 4), we first pre-trained the xPatch model using the PT data in Table 2 to fully learn its underlying features. The loss function curve of different output lengths in PT process is shown in Fig. 10. Subsequently, based on the model obtained from this PT, we conducted transfer learning and performance evaluation on test sets representing different aging mechanisms and material characteristics. The test sets include the first batch of data Nos. 1–4 from the HUST data set, which are named H1-1, H1-2, H1-3, and H1-4; the first batch of data Nos. 1, 2, 3, and 5 from the MIT data set, named M1-1, M1-2, M1-3, and M1-5, respectively; and the first batch of data Nos. 1–4 from the XJTU data set, named X6-1, X6-2, X6-3, and X6-4, respectively. In the DT prediction strategy, the PT phase is completely omitted, and to ensure the fairness and comparability of experimental results, the data division is fully consistent with TL. In the PT prediction strategy, the model trained using PT data is directly applied to estimate the SOH of the test set, and no further fine-tuning of the model using other data is performed. The SOH curves for different prediction strategies on the HUST, MIT, and XJTU test datasets are shown in Figs. 11–13, respectively. The corresponding evaluation metrics are shown in Table 7, Tables 8, and Table 9. The performance of different prediction strategies is demonstrated using violin plots in Fig. 14. Fig. 15 shows the relationship between output length and MAE for the TL prediction strategy on three different test datasets using a heat map.

**Table 7 Evaluation metrics for SOH prediction using different prediction strategies on HUST data.**
| Tactics | | PT | | | DT | | | TL | | |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Evaluation indicators | | MAE (%) | RMSE (%) | \(R^2\) | MAE (%) | RMSE (%) | \(R^2\) | MAE (%) | RMSE (%) | \(R^2\) |
| H1-1 | O = 1 | 1.568 | 1.709 | 0.945 | 1.061 | 1.068 | 0.978 | 0.676 | 0.677 | 0.991 |
| | O = 4 | 1.853 | 1.878 | 0.934 | 1.333 | 1.343 | 0.966 | 0.958 | 0.961 | 0.982 |
| | O = 8 | 1.870 | 1.892 | 0.933 | 1.390 | 1.400 | 0.963 | 1.026 | 1.028 | 0.980 |
| | O = 16 | 1.932 | 1.953 | 0.928 | 1.435 | 1.449 | 0.960 | 1.096 | 1.100 | 0.977 |
| H1-2 | O = 1 | 1.222 | 1.262 | 0.975 | 1.106 | 1.107 | 0.981 | 0.797 | 0.798 | 0.990 |
| | O = 4 | 1.667 | 1.671 | 0.957 | 1.242 | 1.245 | 0.976 | 0.920 | 0.921 | 0.987 |
| | O = 8 | 1.699 | 1.704 | 0.955 | 1.298 | 1.300 | 0.974 | 0.998 | 0.999 | 0.984 |
| | O = 16 | 1.761 | 1.767 | 0.952 | 1.317 | 1.321 | 0.973 | 1.050 | 1.052 | 0.983 |
| H1-3 | O = 1 | 1.483 | 1.593 | 0.957 | 1.175 | 1.177 | 0.976 | 0.814 | 0.815 | 0.988 |
| | O = 4 | 1.722 | 1.734 | 0.949 | 1.239 | 1.243 | 0.974 | 0.881 | 0.882 | 0.986 |
| | O = 8 | 1.873 | 1.891 | 0.939 | 1.420 | 1.430 | 0.965 | 1.077 | 1.081 | 0.980 |
| | O = 16 | 1.945 | 1.962 | 0.935 | 1.457 | 1.470 | 0.963 | 1.144 | 1.149 | 0.977 |
| H1-4 | O = 1 | 1.693 | 1.855 | 0.944 | 1.241 | 1.246 | 0.975 | 0.840 | 0.841 | 0.988 |
| | O = 4 | 1.551 | 1.583 | 0.959 | 1.318 | 1.326 | 0.971 | 0.931 | 0.933 | 0.986 |
| | O = 8 | 2.025 | 2.059 | 0.932 | 1.530 | 1.548 | 0.961 | 1.151 | 1.158 | 0.978 |
| | O = 16 | 2.111 | 2.139 | 0.926 | 1.580 | 1.604 | 0.958 | 1.230 | 1.239 | 0.975 |
| Average value | | 1.748 | 1.790 | 0.945 | 1.321 | 1.329 | 0.969 | 0.974 | 0.977 | 0.983 |

**Table 8 Evaluation metrics for SOH prediction using different prediction strategies on MIT data.**
| | | Tactics Evaluation indicators | | PT | | | DT | | | TL | | |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| | | MAE (%) | RMSE (%) | \(R^2\) | MAE (%) | RMSE (%) | \(R^2\) | MAE (%) | RMSE (%) | \(R^2\) |
| M1-1 | O = 1 | 1.872 | 2.725 | 0.014 | 0.403 | 0.613 | 0.808 | 0.313 | 0.548 | 0.846 |
| | O = 4 | 1.077 | 1.509 | 0.153 | 0.355 | 0.569 | 0.834 | 0.310 | 0.545 | 0.848 |
| | O = 8 | 0.622 | 0.880 | 0.600 | 0.278 | 0.506 | 0.868 | 0.275 | 0.505 | 0.868 |
| | O = 16 | 0.522 | 0.771 | 0.690 | 0.307 | 0.537 | 0.849 | 0.304 | 0.541 | 0.847 |
| M1-2 | O = 1 | 0.271 | 0.299 | 0.934 | 0.134 | 0.139 | 0.985 | 0.122 | 0.127 | 0.988 |
| | O = 4 | 0.315 | 0.323 | 0.923 | 0.236 | 0.241 | 0.957 | 0.149 | 0.158 | 0.981 |
| | O = 8 | 0.354 | 0.358 | 0.905 | 0.260 | 0.264 | 0.948 | 0.187 | 0.194 | 0.972 |
| | O = 16 | 0.385 | 0.390 | 0.887 | 0.274 | 0.279 | 0.942 | 0.198 | 0.207 | 0.968 |
| M1-3 | O = 1 | 0.240 | 0.267 | 0.946 | 0.184 | 0.189 | 0.973 | 0.143 | 0.149 | 0.983 |
| | O = 4 | 0.361 | 0.367 | 0.899 | 0.248 | 0.252 | 0.952 | 0.192 | 0.198 | 0.970 |
| | O = 8 | 0.420 | 0.425 | 0.865 | 0.279 | 0.284 | 0.939 | 0.235 | 0.241 | 0.956 |
| | O = 16 | 0.398 | 0.405 | 0.876 | 0.263 | 0.268 | 0.945 | 0.215 | 0.222 | 0.962 |
| M1-5 | O = 1 | 0.526 | 0.789 | 0.894 | 0.316 | 0.339 | 0.980 | 0.224 | 0.235 | 0.990 |
| | O = 4 | 0.785 | 0.831 | 0.883 | 0.430 | 0.458 | 0.964 | 0.298 | 0.305 | 0.984 |
| | O = 8 | 0.809 | 0.869 | 0.871 | 0.476 | 0.532 | 0.951 | 0.365 | 0.385 | 0.974 |
| | O = 16 | 0.878 | 0.936 | 0.851 | 0.544 | 0.613 | 0.936 | 0.431 | 0.451 | 0.965 |
| Average value | | 0.614 | 0.759 | 0.761 | 0.311 | 0.380 | 0.926 | 0.247 | 0.313 | 0.943 |

# 续表9及后续完整内容
**Table 9 Evaluation metrics for SOH prediction using different prediction strategies on XJTU data.**
|  |  | Tactics Evaluation indicators |  | PT |  |  | DT |  |  | TL |  |  |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|  |  | MAE (%) | RMSE (%) | \(R^2\) | MAE (%) | RMSE (%) | \(R^2\) | MAE (%) | RMSE (%) | \(R^2\) |
| X6-1 | O = 1 | 1.598 | 2.844 | 0.599 | 0.491 | 0.757 | 0.971 | 0.376 | 0.553 | 0.984 |
|  | O = 4 | 1.611 | 1.993 | 0.802 | 0.757 | 0.981 | 0.952 | 0.571 | 0.678 | 0.977 |
|  | O = 8 | 1.717 | 2.013 | 0.799 | 0.815 | 1.065 | 0.943 | 0.665 | 0.805 | 0.967 |
|  | O = 16 | 1.850 | 2.146 | 0.771 | 0.861 | 1.323 | 0.913 | 0.874 | 1.032 | 0.947 |
| X6-2 | O = 1 | 1.084 | 1.861 | 0.751 | 0.532 | 0.637 | 0.970 | 0.413 | 0.477 | 0.983 |
|  | O = 4 | 1.657 | 1.775 | 0.773 | 0.738 | 0.813 | 0.952 | 0.485 | 0.532 | 0.979 |
|  | O = 8 | 1.630 | 1.778 | 0.771 | 0.724 | 0.887 | 0.943 | 0.647 | 0.764 | 0.957 |
|  | O = 16 | 1.648 | 1.804 | 0.763 | 0.828 | 1.078 | 0.915 | 0.735 | 0.868 | 0.945 |
| X6-3 | O = 1 | 1.609 | 3.231 | 0.401 | 0.599 | 0.813 | 0.962 | 0.435 | 0.583 | 0.980 |
|  | O = 4 | 1.966 | 2.314 | 0.693 | 0.800 | 0.992 | 0.943 | 0.669 | 0.736 | 0.968 |
|  | O = 8 | 1.978 | 2.371 | 0.675 | 0.710 | 1.152 | 0.923 | 0.521 | 0.844 | 0.958 |
|  | O = 16 | 1.907 | 2.313 | 0.688 | 0.991 | 1.591 | 0.852 | 0.583 | 0.958 | 0.946 |
| X6-4 | O = 1 | 1.638 | 2.835 | 0.614 | 0.678 | 0.799 | 0.969 | 0.512 | 0.581 | 0.983 |
|  | O = 4 | 1.889 | 2.107 | 0.786 | 0.938 | 1.036 | 0.948 | 0.606 | 0.644 | 0.980 |
|  | O = 8 | 1.809 | 2.080 | 0.791 | 0.920 | 1.175 | 0.933 | 0.631 | 0.818 | 0.967 |
|  | O = 16 | 1.848 | 2.131 | 0.780 | 0.947 | 1.383 | 0.907 | 0.691 | 0.906 | 0.960 |
| Average value |  | 1.714 | 2.224 | 0.716 | 0.770 | 1.030 | 0.937 | 0.588 | 0.736 | 0.967 |

Based on the SOH prediction results shown in the above figures and tables, the following conclusions can be drawn:
1. As can be seen from the training loss function in Fig. 9, the MSE loss shows an overall downward trend at different output lengths, indicating that the SSL method we designed based on reconstruction-denoising-prediction can learn battery aging patterns.
2. From the SOH prediction curves in Figs. 10–12, it can be observed that the PT prediction strategy shows the largest discrepancy from the test values. This is primarily because the pre-trained model, which is obtained solely from PT data, does not include feature information from the test data, resulting in significant discrepancies in SOH prediction performance. The DT prediction strategy utilizes the degradation feature information of batteries from the same batch and model, thereby improving the prediction accuracy of SOH under similar degradation conditions. The TL prediction strategy demonstrates the best overall performance in SOH prediction, as the pre-trained model, which has mastered the basic aging patterns of batteries through feature information extraction from a large amount of LIB aging data, can be fine-tuned using target domain data to effectively enhance the SOH prediction performance.
3. As shown in the evaluation metrics in Tables 7–9, the TL prediction strategy achieves the best average performance across all evaluation metrics on the three battery test datasets. The average MAE for SOH is 0.603, the average RMSE is 0.676, and the \(R^{2}\) value reaches 0.964. Compared to the DT prediction strategy, the MAE decreases by 24.6 %, the RMSE decreases by 26.0 %, and the \(R^{2}\) increases by 2.1 %. This demonstrates that the proposed TL prediction method based on the SSL pre-training structure of reconstruction-denoising-prediction achieves improved performance in battery SOH prediction.
4. As shown in the violin plot in Fig. 13, among the three prediction strategies, TL has the shortest length across different evaluation metrics, occupies a lower position in MAE and RMSE metrics, and a higher position in the \(R^{2}\) metric. This indicates that the TL prediction strategy has better robustness and excellent prediction performance.
5. As shown in the heat map in Fig. 14, the MAE value increases with the increase in SOH prediction length for most test data. This phenomenon suggests that as the prediction sequence length increases, the cumulative error of the model may gradually amplify, posing challenges for longer SOH multi-step predictions.

## 4.4. Comparison under different noise conditions
In this section, to validate the superior sensitivity and stability of the designed SOH estimation method regarding noise, we introduced four different signal-to-noise ratios \((SNR=25 / 50 / 75 / 100)\) into the H1-2, M1-2, and X6-2 test datasets. It is worth noting that, apart from adding noise to the test data, all other aspects align with the TL estimation strategy described in Section 4.3. Fig. 16 displays the SOH curves under different noise conditions for the H1-2, M1-2, and X6-2 test datasets, with their corresponding evaluation metrics detailed in Table 10.

**Table 10 Evaluation metrics for SOH prediction on different SNR.**
| Tactics |  | SNR = 25 |  |  | SNR = 50 |  |  | SNR = 75 |  |  | SNR = 100 |  |  |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Evaluation indicators |  | MAE (%) | RMSE (%) | \(R^2\) | MAE (%) | RMSE (%) | \(R^2\) | MAE (%) | RMSE (%) | \(R^2\) | MAE (%) | RMSE (%) | \(R^2\) |
| H1-2 | O = 1 | 1.158 | 1.443 | 0.968 | 1.110 | 1.274 | 0.975 | 0.898 | 0.899 | 0.987 |
|  | O = 4 | 1.175 | 1.467 | 0.967 | 1.172 | 1.173 | 0.979 | 0.969 | 0.970 | 0.985 |
|  | O = 8 | 1.216 | 1.506 | 0.965 | 1.196 | 1.197 | 0.978 | 0.999 | 1.001 | 0.984 |
|  | O = 16 | 1.251 | 1.544 | 0.963 | 1.250 | 1.251 | 0.976 | 1.042 | 1.044 | 0.983 |
| M1-2 | O = 1 | 0.890 | 1.137 | 0.060 | 0.167 | 0.171 | 0.978 | 0.144 | 0.148 | 0.983 |
|  | O = 4 | 0.893 | 1.091 | 0.127 | 0.173 | 0.180 | 0.976 | 0.149 | 0.158 | 0.981 |
|  | O = 8 | 0.876 | 1.048 | 0.195 | 0.192 | 0.198 | 0.971 | 0.163 | 0.170 | 0.978 |
|  | O = 16 | 0.918 | 1.106 | 0.097 | 0.198 | 0.207 | 0.968 | 0.174 | 0.184 | 0.975 |
| X6-2 | O = 1 | 1.158 | 1.474 | 0.843 | 0.511 | 0.557 | 0.977 | 0.456 | 0.516 | 0.980 |
|  | O = 4 | 1.057 | 1.292 | 0.880 | 0.770 | 0.802 | 0.953 | 0.681 | 0.716 | 0.963 |
|  | O = 8 | 1.095 | 1.352 | 0.867 | 0.792 | 0.894 | 0.942 | 0.696 | 0.807 | 0.952 |
|  | O = 16 | 1.179 | 1.478 | 0.841 | 0.903 | 1.020 | 0.924 | 0.782 | 0.910 | 0.939 |
| Average value |  | 1.072 | 1.328 | 0.648 | 0.774 | 0.827 | 0.958 | 0.703 | 0.730 | 0.967 | 0.596 | 0.627 | 0.974 |

Based on the SOH prediction results presented above, the following conclusions can be drawn:
1. As shown in the prediction curves in Fig. 16, at an SNR of 100, the model’s prediction results closely match the actual values, with a smooth curve closely following the actual degradation trajectory. However, when the SNR drops to 25, the prediction curve exhibits significant fluctuations, and the deviation from the actual values increases. This phenomenon indicates that as noise intensity increases, the model’s ability to estimate SOH gradually deteriorates, demonstrating that noise negatively impacts prediction accuracy.
2. As shown by the prediction performance metrics in Table 10, the model demonstrates superior predictive capability when SNR is 50 or higher. The maximum average values for MAE and RMSE are 0.774 % and 0.827 %, respectively, while the average \(R^{2}\) consistently remains above 0.95. This indicates high accuracy and stability under high signal-to-noise ratio conditions. However, when SNR drops to 25, model performance deteriorates significantly. The average values of MAE, RMSE, and \(R^{2}\) become 1.072 %, 1.328 %, and 0.648 %, respectively, indicating a decline in model performance under strong noise conditions.

## 5. Conclusion
Battery SOH is a fundamental parameter that is critical to the safe operation and energy management of energy storage systems. This paper proposes an xPatch model-based self-supervised transfer learning method for multi-step battery SOH prediction. The xPatch model, which uses CNN and MLP as its backbone, employs a dual-stream mechanism to reduce computational costs while effectively capturing the long-term trends and cyclic characteristics of LIB degradation. To adapt the model to differences in battery aging models across various materials and usage conditions, we designed an SSL method based on reconstruction-denoising-prediction to characterize LIB degradation patterns, thereby enhancing the model’s feature learning capability and generalization ability. Additionally, to address the diverse requirements of battery management, we performed multi-step SOH prediction across four different time steps. We validated the superiority of the xPatch model and transfer learning strategy on three battery degradation datasets. Through extensive experimental analysis, we reached the following conclusions:
1. Compared with other advanced models, the xPatch model adopted in this study achieved the best overall prediction results across different SOH strides. The xPatch model effectively captures the nonlinear relationship between LIBs degradation patterns and health features while reducing the number of computational parameters.
2. The loss function of the SSL method based on reconstruction-denoising-prediction exhibits a decreasing trend across different output lengths, effectively characterizing LIB aging patterns. Based on the pre-trained models obtained from the aforementioned SSL method, the TL prediction strategy achieved the best average rating metrics across all test datasets. The average MAE for SOH was 0.603 %, the average RMSE was 0.676 %, and the \(R^{2}\) value reached 0.964. Compared to the DT prediction strategy, the MAE decreased by 24.6 %, the RMSE decreased by 26.0 %, and the \(R^{2}\) increased by 2.1 %. This demonstrates good SOH prediction accuracy.
3. As the length of the SOH output increases, the accuracy of the SOH multi-step prediction method designed in this paper decreases. Since the cumulative error may gradually amplify, posing challenges for SOH multi-step predictions with higher output length requirements.
4. As the intensity of noise interference increases, the accuracy of the designed SOH prediction method decreases. When the SNR exceeds 50 (i.e., noise interference intensity is low), the model exhibits minimal noise impact and maintains good stability. Conversely, at an SNR of 25 (i.e., high noise interference intensity), the model becomes susceptible to noise effects, leading to degraded performance.

In the future, research will focus on methods to reduce the accumulation of errors in multi-step SOH predictions that lead to a decline in multi-step prediction accuracy, and will also achieve the integration of SOH and remaining useful life, thereby expanding the implementation of the proposed method in battery state detection.

## CRediT authorship contribution statement
Zhu Yuan: Writing – original draft, Visualization, Validation, Software, Resources, Methodology, Investigation, Conceptualization.
Zhongwei Deng: Writing – review & editing, Validation, Supervision, Resources, Project administration, Investigation, Funding acquisition, Conceptualization.
Yvxin He: Visualization, Validation, Software, Methodology, Conceptualization.
Zhansheng Ning: Writing – review & editing, Validation, Supervision, Methodology.
Jincheng Liu: Validation, Software, Resources, Project administration, Data curation, Conceptualization.

## Declaration of competing interest
The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

## Acknowledgement
This work is supported in part by the National Natural Science Foundation of China (Grant No. 52472401), Sichuan Science and Technology Program (Grant No. 2024NSFSC0938), and Natural Science Foundation of Xinjiang Uygur Autonomous Region (Grant No. 2024D01C14). The authors gratefully acknowledge the great help of the fund.

## Data availability
Data will be made available on request.

## References
[1] Zhang K, Wang X. Joint estimation of lithium-ion battery health status and remaining service life by transfer learning based on PatchTST and dynamic weighted MSE loss function. Energy Sci Eng 2025;13(9):4371–86.
[2] Li Z, Li L, Chen J, Wang D. A multi-head attention mechanism aided hybrid network for identifying batteries’ state of charge. Energy 2024;286:129504.
[3] Chen G, Zhong S, Yang Y, Zhang X, Deng W, Liu J. A lithium-ion battery health state assessment and remaining useful life prediction method based on multi slope features. J Energy Storage 2025;130:117324.
[4] Deng Z, Xu L, Liu H, Hu X, Wang B, Zhou J. Rapid health estimation of in-service battery packs based on limited labels and domain adaptation. J Energy Chem 2024; 89:345–54.
[5] Pandit R, Ahlawat N. A standardized comparative framework for machine learning techniques in lithium-ion battery state of health estimation. Future Batteries 2025; 7:100099.
[6] Li Y, Gao G, Chen K, He S, Liu K, Xin D, et al. State-of-health prediction of lithium-ion batteries using feature fusion and a hybrid neural network model. Energy 2025; 319:135163.
[7] Zhang Y, Li Z, Kong L, Xu H, Shen H, Chen M. Multi-step state of health prediction of lithium-ion batteries based on multi-feature extraction and improved transformer. J Energy Storage 2025;105:114538.
[8] Chen K, Li J, Liu K, Bai C, Zhu J, Gao G, et al. State of health estimation for lithium-ion battery based on particle swarm optimization algorithm and extreme learning machine. Green Energy and Intelligent Transportation 2024;3(1):100151.
[9] Li Z, Yang Y, Li L, Wang D. A weighted pearson correlation coefficient based multi-fault comprehensive diagnosis for battery circuits. J Energy Storage 2023;60: 106584.
[10] Liu Z, Wang H, Zhou X, Chen H, Duan H, Liang K, et al. State of health prediction of lithium-ion batteries based on incremental capacity analysis and adaptive genetic algorithm optimized Elman neural network model. Energy 2025;335:137955.
[11] S V, Che HS, Selvaraj J, Tey KS, Lee JW, Shareef H, et al. State of Health (SoH) estimation methods for second life lithium-ion battery—Review and challenges. Appl Energy 2024;369:123542.
[12] Wang Y, Guo S, Cui Y, Deng L, Zhao L, Li J, et al. A comprehensive review of machine learning-based state of health estimation for lithium-ion batteries: data, features, algorithms, and future challenges. Renew Sustain Energy Rev 2025;224: 116125.
[13] Chen K, Luo Y, Long Z, Li Y, Nie G, Liu K, et al. Big data-driven prognostics and health management of lithium-ion batteries:a review. Renew Sustain Energy Rev 2025;214:115522.
[14] Ren J, Ma J, Wang H, Yu T, Wang K. A comprehensive review on research methods for lithium-ion battery of state of health estimation and end of life prediction: methods, properties, and prospects. Protection and Control of Modern Power Systems 2025;10(3):146–65.
[15] Sun J, Liu Y, Kainz J. A comparative study of parameter identification methods for equivalent circuit models for lithium-ion batteries and their application to state of health estimation. J Energy Storage 2025;114:115707.
[16] Zarei-Jelyani M, Esmaeilzadeh F. A semi-empirical and multi-variable model for prediction of capacity loss in lithium-ion batteries: considering cycling and performance time degradations. J Power Sources 2024;602:234377.
[17] Jahangir H, Zahirinia H, Tayebnia M, Yavarinasab M, Enferadi J, Nodehi M, et al. Electrochemical modeling in lithium batteries: pathways to next-generation power sources. J Power Sources 2025;654:237833.
[18] Park J, Jin Y, Kam W, Han S. A practical semi-empirical model for predicting the SoH of lithium-ion battery: a novel perspective on short-term rest. J Energy Storage 2024;96:112659.
[19] Laribi S, Zohra Arama F, Mammar K, Aoun N, Ghaitaoui T, Hamouda M. State-of-health diagnosis of lithium-ion batteries using the fractional-order electrochemical impedance model. Measurement 2023;211:112653.
[20] Deng Z, Xu L, Liu H, Hu X, Duan Z, Xu Y. Prognostics of battery capacity based on charging data and data-driven methods for on-road vehicles. Appl Energy 2023; 339:120954.
[21] Peng S, Wang Y, Tang A, Jiang Y, Kan J, Pecht M. State of health estimation joint improved grey wolf optimization algorithm and LSTM using partial discharging health features for lithium-ion batteries. Energy 2025;315:134293.
[22] Xiao F, Yang W, Ding Y, Li X, Zhang K, Liu J. A CNN-LSTM method based on voltage deviation for predicting the state of health of lithium-ion batteries. Battery Energy 2025;4(3):e20240036.
[23] Cui S, Joe I. A dynamic spatial-temporal attention-based GRU model with healthy features for state-of-health estimation of lithium-ion batteries. IEEE Access 2021;9: 27374–88.
[24] Rao KD, Anand NV, Pandraju TKS, Alsaif F, Ustun TS. Optimally tuned gated recurrent unit neural network-based state of health estimation scheme for lithium ion batteries. IEEE Access 2024;12:58597–607.
[25] Dai Z, Li A, Sun W, Zhang S, Zhou H, Rao R, et al. Estimation and prediction method of lithium battery state of health based on ridge regression and gated recurrent unit. IET Energy Systems Integration 2024;6(S1):739–53.
[26] Zhao J, Guo W, Pan H, Gao Q, Shi P, Min Y. Lithium-ion battery state-of-health estimation based on TVFEMD and BiLSTM-Attention. Energy 2025;332:137172.
[27] Quan R, Zhou Y, Li W, Wan H. A hybrid data-driven approach for SOH estimation of lithium-ion batteries based on health index extraction and QHDBO-BiTCN- BiGRU. J Energy Storage 2025;125:116788.
[28] Luo K, Zheng H, Shi Z. A simple feature extraction method for estimating the whole life cycle state of health of lithium-ion batteries using transformer-based neural network. J Power Sources 2023;576:233139.
[29] Chen T, Zhang C, Jing W, Foo EYS, Lai X, Zeng N. State of health estimation for lithium-ion batteries using separable LogSparse self-attention transformer. IEEE Trans Instrum Meas 2025;74:1–13.
[30] Wang L, Zhang W, Li W, Ke X. DGAT: dynamic graph attention-transformer network for battery state of health multi-step prediction. Energy 2025;330:136876.
[31] Huang D, Qin M, Liu D, Sun Q, Hu S, Zhang Y. Multi-step ahead SOH prediction for vehicle batteries based on multimodal feature fusion and spatio-temporal attention neural network. J Energy Storage 2025;124:116837.
[32] Chen K, Luo Y, Long Z, Wang H, Li Y, Gao G, et al. Battery state of health estimation using deep transfer learning on short-term charging data. Measurement 2025;256: 118233.
[33] Wang T, Ma Z, Zou S, Chen Z, Wang P. Lithium-ion battery state-of-health estimation: a self-supervised framework incorporating weak labels. Appl Energy 2024;355:122332.
[34] Che Y, Zheng Y, Wu Y, Sui X, Bharadwaj P, Stroe D-I, et al. Data efficient health prognostic for batteries based on sequential information-driven probabilistic neural network. Appl Energy 2022;323:119663.
[35] Li S, He H, Zhao P, Cheng S. Health-conscious vehicle battery state estimation based on deep transfer learning. Appl Energy 2022;316:119120.
[36] Che Y, Zheng Y, Sui X, Teodorescu R. Boosting battery state of health estimation based on self-supervised learning. J Energy Chem 2023;84:335–46.
[37] Fan G, Li J, Sun Z, Liu Y, Zhang X. Battery capacity estimation based on a co-learning framework with few-labeled and noisy data. J Power Sources 2024;600: 234263.
[38] Wang L, Gao K, Han J, Zhao X, Liu L, Pan C, et al. Battery pack SOC estimation by noise matrix self adjustment-extended Kalman filter algorithm based on cloud data. J Energy Storage 2024;84:110706.
[39] Wu C, Zhang Y, Liu P, Huang J, Meng J, Lu Y. Overcoming Non-Gaussian noise in battery state of charge estimation: a hybrid fractional-order and maximum correntropy Kalman filter approach. J Energy Storage 2025;140:118968.
[40] Li J, Wang X, Tian D, Ye M, Niu Y. A deep learning method based on transfer learning and noise-resistant hybrid neural network for lithium-ion battery state of health and state of charge estimation. Electrochim Acta 2025;543:147577.
[41] Ma G, Xu S, Jiang B, Cheng C, Yang X, Shen Y, et al. Real-time personalized health status prediction of lithium-ion batteries using deep transfer learning. Energy Environ Sci 2022;15(10):4083–94.
[42] Severson KA, Attia PM, Jin N, Perkins N, Jiang B, Yang Z, et al. Data-driven prediction of battery cycle life before capacity degradation. Nat Energy 2019;4(5): 383–91.
[43] Wang F, Zhai Z, Zhao Z, Di Y, Chen X. Physics-informed neural network for lithium-ion battery degradation stable modeling and prognosis. Nat Commun 2024;15(1): 4332.
[44] Nie Y, Nguyen NH, Sinthong P, Kalagnanam J. A time series is worth 64 words: long-term forecasting with transformers. arXiv e-prints 2022:14730. arXiv:2211.
[45] Stitsyuk A, Choi J. xPatch: dual-stream time series forecasting with exponential seasonal-trend decomposition. arXiv e-prints 2024:17323. arXiv:2412.
[46] Yao B, Tiwari P, Li Q. Self-supervised pre-trained neural network for quantum natural language processing. Neural Netw 2025;184:107004.
[47] Zhang J, Wu X, Liu S, Fan Y, Chen Y, Lyu G, et al. Adaptive batch-fusion self-supervised learning for ultrasound image pretraining. Comput Med Imag Graph 2025;124:102599.
[48] Chen J, Kollmeyer P, Ahmed R, Emadi A. Battery state-of-health estimation using CNNs with transfer learning and multi-modal fusion of partial voltage profiles and histogram data. Appl Energy 2025;391:125923.
[49] Vaswani A, Shazeer N, Parmar N, Uszkoreit J, Jones L, Gomez AN, et al. Attention is all you need. arXiv e-prints 2017:03762. arXiv:1706.
[50] Zeng A, Chen M, Zhang L, Xu Q. Are transformers effective for time series forecasting? arXiv e-prints. 2022, 13504. arXiv:2205.

