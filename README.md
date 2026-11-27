## Running the experiment

The implementation was developed for Kaggle with GPU acceleration. The notebooks include dependency setup and configuration for PyTorch, TerraTorch, NumPy, SciPy, scikit-learn, Rasterio, and pandas.

The source code and Optuna optimization scripts are provided to document the proposed methodology, model architecture, training procedure, and hyperparameter optimization strategy.

**Data availability and confidentiality:** The well-level dataset, associated satellite imagery, and preprocessing artifacts used in this study are not publicly available due to confidentiality restrictions. Consequently, the experiments cannot be reproduced directly from the repository without access to the original data and preprocessing resources.

Users can inspect and adapt the implementation to their own datasets, provided that the required input modalities, preprocessing procedures, and model configurations are preserved.

To explore the implementation:

1. Clone the repository:

   ```bash
   git clone https://github.com/CarlosMontillaM/Geothermal-Gradient-Multimodal.git
   cd Geothermal-Gradient-Multimodal
   ```

2. Review `Weighted_model.ipynb` for the multimodal training and evaluation pipeline.
3. Explore the `Optuna/` directory for the hyperparameter, regularization, and sample-weighting optimization procedures.
4. To adapt the framework to another dataset, configure the input paths and preprocessing artifacts according to the requirements of the model.

## Results

The following values correspond to the executed experiment stored in `Weighted_model.ipynb`:

| Partition | RMSE (°C/km) | MAE (°C/km) | R² |
| --- | ---: | ---: | ---: |
| Training | 3.4157 | 2.2967 | 0.5694 |
| Validation | 3.8201 | 2.5119 | 0.4225 |
| Test | 3.9060 | 2.6080 | 0.4606 |

All metrics are evaluated without sample weighting and are calculated from predictions converted back to the original target units. The test set is held out from model optimization and checkpoint selection. These results characterize performance on the retained split; independent spatial validation is needed to assess geographic transferability.

## Model outputs and analysis

The training pipeline supports the generation of model checkpoints, configuration files, preprocessing artifacts, predictions, evaluation metrics, and training histories. Additional analyses include attention visualizations, lithological weight analysis, and prediction diagnostics.

These outputs were generated as part of the original experiments and are not distributed with the public repository. The repository is intended to provide transparency regarding the implemented methodology and computational procedures rather than a directly executable reproduction package.

The framework can be adapted to other datasets with compatible satellite imagery, numerical geoscientific predictors, and lithological information. Such adaptations require appropriate preprocessing, model training, and independent evaluation.
