---
reading_time: true
complexity: intermediate
description: "GEMSEO's machine learning capabilities,
  covering clustering, classification, and regression models,
  along with quality assessment, data transformation techniques, and model selection and calibration methods."
tags: ['user_guide']
search:
  boost: 2
---

<!--
 Copyright 2021 IRT Saint Exupéry, https://www.irt-saintexupery.com

 This work is licensed under the Creative Commons Attribution-ShareAlike 4.0
 International License. To view a copy of this license, visit
 http://creativecommons.org/licenses/by-sa/4.0/ or send a letter to Creative
 Commons, PO Box 1866, Mountain View, CA 94042, USA.
-->

# Machine learning

## Introduction

Machine learning (ML) is the art of building models from data.
In GEMSEO, these models are called *ML models*.
A typical application of ML is
the construction of surrogate models to replace costly disciplines,
as explained in [this page][needs-surrogate-modelling].

The data consist of $n$ samples:

$$\mathcal{L}=\left(p^{(i)}\right)_{1 \leq i \leq n},$$

describing $d$ properties of interest $p=(p_1,\ldots,p_d)$,
which can sometimes be organized into groups
such as inputs, outputs, or categories.
They are given to an ML model at instantiation
in the form of a [Dataset][gemseo.dataset.dataset.Dataset].

The ML model is fitted to the data
using the [learn()][gemseo.machine_learning.core.model.base_ml_model.BaseMLModel.learn] method;
it is then said to be *trained*.
Its quality can be assessed using specific mesures.

??? abstract "API"

    - [BaseMLModel][gemseo.machine_learning.core.model.base_ml_model.BaseMLModel]
      is the base class for ML models.
    - [BaseMLModelQuality][gemseo.machine_learning.core.quality.base_ml_model_quality.BaseMLModelQuality]
      is the base class for quality measures.

## ML models

### Clustering

In the absence of groups,
the data can be analyzed through a study of commonalities,
leading to $m$ plausible clusters $C_1,\ldots,C_m$,
with $C_i \subset \mathcal{L}$ and $C_i \cap C_j = \emptyset$.
This is referred to as *clustering*,
a branch of *unsupervised learning*
dedicated to the detection of patterns in unlabeled data.
A clustering model is also called a *clusterer*.
Once trained,
each training sample is assigned a category in $\{1,\ldots,m\}$
and most clusterers $\hat{f}$ can
[predict()][gemseo.machine_learning.clustering.core.base_predictive_clusterer.BasePredictiveClusterer.predict]
the category $c$ corresponding to new property values $x$,
i.e. $c \leftarrow \hat{f}(x)$.

he available clusterers are:

| Description      | Based on     | Class                                                                                                                                                                                                    |
|------------------|--------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| k-means          | scikit-learn | [KMeans][gemseo.machine_learning.clustering.model.kmeans.KMeans] ([settings][gemseo.machine_learning.clustering.model.kmeans_settings.KMeans_Settings])                                                |
| Gaussian mixture | scikit-learn | [GaussianMixture][gemseo.machine_learning.clustering.model.gaussian_mixture.GaussianMixture] ([settings][gemseo.machine_learning.clustering.model.gaussian_mixture_settings.GaussianMixture_Settings]) |

!!! how-to

    - [Create a clustering model][create-a-clustering-model]

??? abstract "API"

    - [BaseMLUnsupervisedModel][gemseo.machine_learning.core.model.base_unsupervised.BaseMLUnsupervisedModel]
      is the base class for unsupervised ML models.
    - [BaseClusterer][gemseo.machine_learning.clustering.core.base_clusterer.BaseClusterer]
      is the base class for clustering models.

### Classification

When data can be separated into $m>2$ categories,
the purpose is to model the relations
between some properties of interest $x=(x_1,\ldots,x_d)$ and these categories $c\in\{1,\ldots,m\}$:

$$\mathcal{L}=\left(x^{(i)},c^{(i)}\right)_{1 \leq i \leq n}.$$

This is referred to as *classification*,
a branch of *supervised learning*.
In GEMSEO,
a classification model is also called a *classifier*
and the data must be passed to it in the form of an [IODataset][gemseo.dataset.io_dataset.IODataset].
Once trained,
a classifier $\hat{f}$ can
[predict()][gemseo.machine_learning.classification.core.base_classifier.BaseClassifier.predict]
the category $c$ corresponding to new property values $x$,
i.e. $c \leftarrow \hat{f}(x)$.

The available classifiers are:

| Description                  | Based on     | Class                                                                                                                                                                                                                        |
|------------------------------|--------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| k-nearest neighbors (k-NN)   | scikit-learn | [KNNClassifier][gemseo.machine_learning.classification.model.knn.KNNClassifier] ([settings][gemseo.machine_learning.classification.model.knn_settings.KNNClassifier_Settings])                                             |
| Random forest                | scikit-learn | [PolynomialRegressor][gemseo.machine_learning.classification.model.random_forest.RandomForestClassifier] ([settings][gemseo.machine_learning.classification.model.random_forest_settings.RandomForestClassifier_Settings]) |
| Support vector machine (SVM) | scikit-learn | [PolynomialRegressor][gemseo.machine_learning.classification.model.svm.SVMClassifier] ([settings][gemseo.machine_learning.classification.model.svm_settings.SVMClassifier_Settings])                                       |

!!! how-to

    - [Create a classification model][create-a-classification-model]

??? abstract "API"

    - [BaseMLSupervisedModel][gemseo.machine_learning.core.model.base_supervised.BaseMLSupervisedModel]
      is the base class for supervised ML model.
    - [BaseClassifier][gemseo.machine_learning.classification.core.base_classifier.BaseClassifier]
      is the base class for classification models.

### Regression

When the distinction between $d$ inputs $x=(x_1,\ldots,x_d)$ and $p$ outputs $y=(y_1,\ldots,y_p)$ can be made among the
properties,
i.e.:

$$\mathcal{L}=\left(x^{(i)},y^{(i)}\right)_{1 \leq i \leq n},$$

another branch of supervised learning can be considered,
namely *regression*.
In GEMSEO,
a regression model is also called a *regressor*
and the data must be passed to it in the form of an [IODataset][gemseo.dataset.io_dataset.IODataset].
Once trained,
a regressor $\hat{f}$ can
[predict()][gemseo.machine_learning.regression.core.base_regressor.BaseRegressor.predict]
the outputs $y$ corresponding to new inputs values $x$,
i.e. $y \leftarrow \hat{f}(x)$.
Most of the regressors can also
[predict_jacobian()][gemseo.machine_learning.regression.core.base_regressor.BaseRegressor.predict_jacobian],
i.e. $y' \leftarrow \nabla\hat{f}(x)=(\frac{\partial \hat{f}(x)}{\partial x_1},\ldots,\frac{\partial \hat{f}(x)}{\partial x_d})$.

The available regressors are:

| Description                      | Based on                   | Class                                                                                                                                                                                                                                    |
|----------------------------------|----------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Linear                           | scikit-learn               | [LinearRegressor][gemseo.machine_learning.regression.model.linreg.LinearRegressor] ([settings][gemseo.machine_learning.regression.model.linreg_settings.LinearRegressor_Settings])                                                     |
| Polynomial                       | scikit-learn               | [PolynomialRegressor][gemseo.machine_learning.regression.model.polyreg.PolynomialRegressor] ([settings][gemseo.machine_learning.regression.model.polyreg_settings.PolynomialRegressor_Settings])                                       |
| Radial basis function (RBF)      | SciPy                      | [RBFRegressor][gemseo.machine_learning.regression.model.rbf.RBFRegressor] ([settings][gemseo.machine_learning.regression.model.rbf_settings.RBFRegressor_Settings])                                                                    |
| Thin plate spline (TPS)          | SciPy                      | [TPSRegressor][gemseo.machine_learning.regression.model.tps.TPSRegressor] ([settings][gemseo.machine_learning.regression.model.tps_settings.TPSRegressor_Settings])                                                                    |
| Gaussian process (GP)            | scikit-learn               | [GaussianProcessRegressor][gemseo.machine_learning.regression.model.gpr.GaussianProcessRegressor] ([settings][gemseo.machine_learning.regression.model.gpr_settings.GaussianProcessRegressor_Settings])                                |
| Gaussian process (GP)            | OpenTURNS                  | [OTGaussianProcessRegressor][gemseo.machine_learning.regression.model.ot_gpr.OTGaussianProcessRegressor] ([settings][gemseo.machine_learning.regression.model.ot_gpr_settings.OTGaussianProcessRegressor_Settings])                    |
| Functional chaos expansion (FCE) | OpenTURNS and scikit-learn | [FCERegressor][gemseo.machine_learning.regression.model.fce.FCERegressor] ([settings][gemseo.machine_learning.regression.model.fce_settings.FCERegressor_Settings])                                                                    |
| Polynomial chaos expansion (PCE) | OpenTURNS                  | [PCERegressor][gemseo.machine_learning.regression.model.pce.PCERegressor] ([settings][gemseo.machine_learning.regression.model.pce_settings.PCERegressor_Settings])                                                                    |
| Multi-layer perceptron (MLP)     | scikit-learn               | [MLPRegressor][gemseo.machine_learning.regression.model.mlp.MLPRegressor] ([settings][gemseo.machine_learning.regression.model.mlp_settings.MLPRegressor_Settings])                                                                    |
| Support vector machine (SVM)     | scikit-learn               | [SVMRegressor][gemseo.machine_learning.regression.model.svm.SVMRegressor] ([settings][gemseo.machine_learning.regression.model.svm_settings.SVMRegressor_Settings])                                                                    |
| Gradient boosting                | scikit-learn               | [GradientBoostingRegressor][gemseo.machine_learning.regression.model.gradient_boosting.GradientBoostingRegressor] ([settings][gemseo.machine_learning.regression.model.gradient_boosting_settings.GradientBoostingRegressor_Settings]) |
| Random forest                    | scikit-learn               | [RandomForestRegressor][gemseo.machine_learning.regression.model.random_forest.RandomForestRegressor] ([settings][gemseo.machine_learning.regression.model.random_forest_settings.RandomForestRegressor_Settings])                     |

In addition,
regressors can be chained using the
[RegressorChain][gemseo.machine_learning.regression.model.regressor_chain.RegressorChain] regressor
([settings][gemseo.machine_learning.regression.model.regressor_chain_settings.RegressorChain_Settings]).
The idea is that the first regressor models the output
and each subsequent regressor models the error of the previous one.

Lastly,
GEMSEO implements the mixture-of-experts (MOE) algorithm
through the [MOERegressor][gemseo.machine_learning.regression.model.moe.MOERegressor] class
([settings][gemseo.machine_learning.regression.model.moe_settings.MOERegressor_Settings]).
The idea is to
split the training dataset into clusters,
then identify the relationship between the input variables and the clusters
and train local regressors onto these clusters.
Once trained,
given an new input point,
the MOE can either
predict the cluster and use the corresponding local regressor to predict the output value,
or predict the output value according to the different local regressors and average the predictions.

#### Categorical inputs { #machine-learning-categorical-inputs }

A supervised model can have
[categorical input variables][gemseo.space.variable.categorical.CategoricalVariable],
e.g. materials,
when the input space stored in `misc["input_space"]` of its training dataset defines them.
This is the case of a dataset exported from a DOE.
The model works with the positions of the labels, $0,\ldots,m-1$ for $m$ labels,
and its prediction methods accept either the labels or their positions.
A transformer of the whole group of input variables,
e.g. the default scaler of a regressor,
applies to the numeric input variables only,
while a categorical input variable cannot have a transformer.
The derivatives of a regressor with respect to a categorical input variable are zero
by convention, since its labels have no order,
and a [SurrogateDiscipline][gemseo.discipline.surrogate.SurrogateDiscipline]
is not differentiated with respect to its categorical input variables.
Most of the regressors treat these positions as numbers,
which assumes an order of the labels that may not exist.

[OTGaussianProcessRegressor][gemseo.machine_learning.regression.model.ot_gpr.OTGaussianProcessRegressor]
does not:
it maps each label to a point of a latent space,
learnt with the other hyperparameters,
and measures the correlation between two labels from the distance between their points [@Zhang2020].
Its covariance model is the product of a single covariance model over all the numeric input variables,
whatever their order in the input names,
and of an OpenTURNS `LatentVariableModel` per categorical input variable.
The dimension of the latent space is set by the setting `latent_dimension`,
capped at $m-1$,
since $m-1$ dimensions are enough to hold any configuration of $m$ points.
This regressor supports categorical input variables with a single output only;
use one regressor per output component otherwise.
[MOERegressor][gemseo.machine_learning.regression.model.moe.MOERegressor]
does not support categorical input variables.

See [how to train a surrogate model with categorical inputs](../../generated/examples/howtos/machine_learning/models/plot_howto_categorical_inputs.md).

??? abstract "API"

    [BaseRegressor][gemseo.machine_learning.regression.core.base_regressor.BaseRegressor]
    is the base class for regression models.

## Quality assessment

In unsupervised learning,
the quality of a clusterer can represent the robustness of clusters definition
while in supervised learning,
the quality of an ML model can be interpreted as an error,
whether it is a misclassification in the case of the classifier
or a difference in value in the case of the regressor.

The quality of an ML model can be assessed in different ways.
Firstly,
in relation to the training dataset $\mathcal{L}$,
to determine whether this model has learned these data well.
Secondly,
in relation to a test dataset $\mathcal{T}$ (also called validation dataset),
to determine whether this model can generalize what it has learned to other data.
Then,
the challenge is to avoid over-learning the learning data
and thus lose in generality.
This problem is called *overfitting*.
In order to build ML models
that are not overly dependent on training data,
it is important to optimize both the learning and generalization qualities.

Since providing test data can be costly,
it is possible to approximate the generalization quality
by resampling the training dataset $\mathcal{L}$,
using techniques such as cross-validation and bootstrap.

The available quality measures are:

- for regression:

    | Description                    | Class                                                                              |
    |--------------------------------|------------------------------------------------------------------------------------|
    | Maximum error (ME)             | [MEMeasure][gemseo.machine_learning.regression.quality.me_measure.MEMeasure]       |
    | Mean absolute error (MAE)      | [MAEMeasure][gemseo.machine_learning.regression.quality.mae_measure.MAEMeasure]    |
    | Mean squared error (MSE)       | [MSEMeasure][gemseo.machine_learning.regression.quality.mse_measure.MSEMeasure]    |
    | Root mean squared error (RMSE) | [RMSEMeasure][gemseo.machine_learning.regression.quality.rmse_measure.RMSEMeasure] |
    | R² score                       | [R2Measure][gemseo.machine_learning.regression.quality.r2_measure.R2Measure]       |

- for classification

    | Description         | Class                                                                            |
    |---------------------|----------------------------------------------------------------------------------|
    | F1 score error (ME) | [MEMeasure][gemseo.machine_learning.classification.quality.f1_measure.F1Measure] |

- for clustering

    | Description            | Class                                                                                                |
    |------------------------|------------------------------------------------------------------------------------------------------|
    | Silhouette coefficient | [SilhouetteMeasure][gemseo.machine_learning.clustering.quality.silhouette_measure.SilhouetteMeasure] |

!!! tutorial

    - [Assess the quality of an ML model][assess-the-quality-of-an-ml-model].

!!! how-to

    - [Get the resampling result][get-the-resampling-result]
    - [Change the number of cross-validation folds][change-the-number-of-cross-validation-folds]
    - [Disable sample shuffling prior to cross validation][disable-sample-shuffling-prior-to-cross-validation]
    - [Make cross-validation and bootstrap reproducible][make-cross-validation-and-bootstrap-reproducible]

??? abstract "API"

    - [BaseMLModelQuality][gemseo.machine_learning.core.quality.base_ml_model_quality]
      is the base class for quality measures dedicated to regressors.
    - [BaseClustererQuality][gemseo.machine_learning.clustering.core.base_clusterer_quality.BaseClustererQuality]
      is the base class for quality measures dedicated to clusterers.
    - [BasePredictiveClustererQuality][gemseo.machine_learning.clustering.core.base_predictive_clusterer_quality.BasePredictiveClustererQuality]
      is the base class for quality measures dedicated to predictive clusterers.
    - [BaseClassifierQuality][gemseo.machine_learning.classification.core.base_classifier_quality.BaseClassifierQuality]
      is the base class for quality measures dedicated to classifiers.
    - [BaseRegressorQuality][gemseo.machine_learning.regression.core.base_regressor_quality.BaseRegressorQuality]
      is the base class for quality measures dedicated to regressors.

    ```mermaid
    classDiagram
        class BaseMLModelQuality {
            model
            compute_cross_validation_measure()
            compute_leave_one_out_measure()
            compute_test_measure()
            compute_learning_measure()
            is_better()
            smaller_is_better
        }
        class BaseMLModel {
            sampling_results
        }
        BaseMLModelQuality *-- BaseMLModel
    ```

## Data transformation

The quality of an ML model can often be improved
by transforming the input data and/or the output data.

### Scaling

Scaling data around zero is important to avoid numerical issues
when fitting a machine learning model.
This is all the more true as
the variables have different ranges
or the fitting relies on numerical optimization techniques.

The available data scalers are

| Description                                         | Class                                                                                 |
|-----------------------------------------------------|---------------------------------------------------------------------------------------|
| Scaling data into $[0,1]$ using minimum and maximum | [MinMaxScaler][gemseo.machine_learning.transformer.scaler.min_max_scaler.MinMaxScaler]      |
| Making data zero-mean and unit-variance             | [StandardScaler][gemseo.machine_learning.transformer.scaler.standard_scaler.StandardScaler] |

!!! how-to

    - [Scale data before training an ML model][scale-data-before-training-an-ml-model]

### Dimension reduction

With a constant budget,
the quality of ML models often decreases
when the input or output dimension increases,
because the number of parameters relative to the number of samples continues to grow,
which can lead to overfitting.
Furthermore,
some learning algorithms do not scale well with the input dimension.
Training the ML models using lower-dimensional data may then be appropriate.

The available data dimension techniques are

| Description                        | Based on     | Class                                                                  |
|------------------------------------|--------------|------------------------------------------------------------------------|
| Principal component analysis (PCA) | scikit-learn | [PCA][gemseo.machine_learning.transformer.dimension_reduction.pca.PCA]       |
| Kernel PCA (kPCA)                  | scikit-learn | [KPCA][gemseo.machine_learning.transformer.dimension_reduction.kpca.KPCA]    |
| Partial least squares (PLS)        | scikit-learn | [PLS][gemseo.machine_learning.transformer.dimension_reduction.pls.PLS]       |
| Karhunen-Loève SVD (KLSVD)         | OpenTURNS    | [KLSVD][gemseo.machine_learning.transformer.dimension_reduction.klsvd.KLSVD] |

!!! how-to

    - [Reduce the data dimension before training an ML model][reduce-the-data-dimension-before-training-an-ml-model]

### Reshaping

There are also power transformers for making the data more normally distributed:

| Description                      | Based on       | Class                                                                        |
|----------------------------------|----------------|------------------------------------------------------------------------------|
| Box-Cox power transformation     | scikit-learn   | [BoxCox][gemseo.machine_learning.transformer.power.boxcox.BoxCox]                  |
| Yeo-Johnson power transformation | scikit-learn   | [YeoJohnson][gemseo.machine_learning.transformer.power.yeo_johnson.YeoJohnson] |

### Chaining

Data transformations can be chained using a [Pipeline][gemseo.machine_learning.transformer.pipeline.Pipeline].

!!! how-to

    - [Chain data transformation][chain-data-transformations]

??? abstract "API"

    - [BaseTransformer][gemseo.machine_learning.transformer.core.base_transformer.BaseTransformer]
      is the base class for data transformers.
    - [Scaler][gemseo.machine_learning.transformer.scaler.scaler.Scaler]
      is the base class for data scalers.
    - [BaseDimensionReduction][gemseo.machine_learning.transformer.dimension_reduction.base_dimension_reduction.BaseDimensionReduction]
      is the base class for data dimension reduction technique.
    - [Power][gemseo.machine_learning.transformer.power.power.Power]
      is the base class for power transformers.

## Selection and fine-tuning

A ML model often depends on hyperparameters
to be carefully tuned in order to maximize the generalization quality of the model.
For example,
a polynomial regressor depends on the polynomial degree.
The [MLModelCalibration][gemseo.machine_learning.calibration.MLModelCalibration] class addresses this calibration problem,
either using a grid search on the hyperparameters values or an optimization from a calibration space.
In addition,
several ML models can be trained at the same time
to keep only the best,
using the [MLModelSelection][gemseo.machine_learning.selection.MLModelSelection] class.

!!! how-to

    - [Select an ML model][select-an-ml-model]
    - [Calibrate an ML model][calibrate-an-ml-model]
