\# Multimodal Learning for Apparent Geothermal Gradient Estimation\
\
This repository implements a multimodal deep learning framework for estimating the apparent geothermal gradient (AGG) in Colombia. The model integrates satellite imagery, numerical geoscientific predictors, and lithological information to investigate how complementary data sources can improve geothermal gradient estimation.\
\
The framework combines a pretrained geospatial foundation model with two independent cross-attention mechanisms and a density-weighted regression objective to address the imbalanced distribution of observed gradients.\
\
\## Dataset\
\
The experiment uses 4,423 well samples, with three input modalities:\
\
\| Modality | Description |\
\| --- | --- |\
\| Satellite imagery | Landsat 7 ETM+ GeoTIFFs; six optical bands, processed at 224 × 224 pixels. |\
\| Tabular data | 19 numerical geoscientific predictors. |\
\| Lithology | 43 lithological categories represented through one-hot encoding. |\
\
The prediction target is the apparent geothermal gradient, expressed in °C/km. The original training, validation, and test partitions are retained throughout the experiment.\
\
\| Partition | Samples | Proportion |\
\| --- | ---: | ---: |\
\| Training | 3,317 | 75% |\
\| Validation | 553 | 12.5% |\
\| Test | 553 | 12.5% |\
\
\## Methodology\
\
The visual encoder is [Prithvi-EO-2.0 Tiny-TL]\(https\://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-tiny-TL), kept frozen during training. Spatial attention and a Transformer encoder refine the visual representation. Separate cross-attention modules use the tabular and lithological embeddings as queries over the visual tokens. The resulting representations are combined by a regression head.\
\
The training procedure incorporates:\
\
\- Logarithmic transformation and standardization of the target variable.\
\- Huber loss weighted by the inverse density of training gradients, estimated using Gaussian kernel density estimation (KDE).\
\- Proximal L1 regularization of the lithological projection to encourage sparsity.\
\- Early stopping and checkpoint selection based on unweighted validation loss.\
\
The raw sample weights are defined as\
\
$$\
w_i^{\mathrm{raw}} = \left(\hat{p}(y_i)+\varepsilon\right)^{-\alpha}.\
$$\
\
Weights are capped before being normalized to unit mean. The notebook uses $\alpha = 0.86979$, $\varepsilon = 10^{-8}$, and a raw weight cap of 10. The KDE is fitted exclusively on training observations in their original units.\
\
\## Repository structure\
\
\`\`\`text\
Geothermal-Gradient-Multimodal/\
├── Optuna/                         # Tuning with Optuna\
│   ├── Step_1_tune_hyperparameters.py     # Optuna objective and search space script\
│   ├── Step_2_tune_regularization.py      # With best hyperparameters found during tuning, search the best regularization\
│   └── Step_3_tune_alpha.py               # With best hyperparameters and regularization, search the best alpha\
├── Weighted_model.ipynb            # Main training and evaluation notebook\
├── lithology_categories.csv        # Lithological category information\
└── README.md\
\`\`\`\
\
\## Running the experiment\
\
The implementation was developed for Kaggle with GPU acceleration. The notebooks include dependency setup and configuration for PyTorch, TerraTorch, NumPy, SciPy, scikit-learn, Rasterio, and pandas.

The source code and Optuna optimization scripts are provided to document the proposed methodology, model architecture, training procedure, and hyperparameter optimization strategy.

Data availability and confidentiality: The well-level dataset, associated satellite imagery, and preprocessing artifacts used in this study are not publicly available due to confidentiality restrictions. Consequently, the experiments cannot be reproduced directly from the repository without access to the original data and preprocessing resources.

Users can inspect and adapt the implementation to their own datasets, provided that the required input modalities, preprocessing procedures, and model configurations are preserved.
\
\## Results\
\
The following values correspond to the executed experiment stored in \`Weighted_model.ipynb\`:\
\
\| Partition | RMSE (°C/km) | MAE (°C/km) | R² |\
\| --- | ---: | ---: | ---: |\
\| Training | 3.4157 | 2.2967 | 0.5694 |\
\| Validation | 3.8201 | 2.5119 | 0.4224 |\
\| Test | 3.9060 | 2.6080 | 0.4607 |\
\
All metrics are evaluated without sample weighting and are calculated from predictions converted back to the original target units. The test set is held out from model optimization and checkpoint selection. These results characterize performance on the retained split; independent spatial validation is needed to assess geographic transferability.\
\
