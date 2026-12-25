<!-- Text of the Phase 2 report. Phase2_Report.docx and Phase2_Report.pdf are built from this file. -->

**Classification of Dermoscopic Skin Lesions on HAM10000**
Clustering, non-linear reduction, and metaheuristic tuning of neural and neuro-fuzzy models
AID427 New Trends in Data Science, Phase 2 Project Report

**Team (Section 1):** Nasser Hossam, Mariam Shawky, Ammar Yasser

# 1. Introduction

Skin cancer is common, and finding melanoma early strongly affects the outcome. Doctors look at a magnified photo of the lesion (dermoscopy), but reading it takes experience. This project studies how well machine learning can name the type of a lesion from such a photo and a few facts about the patient.

The work was done in two phases on the HAM10000 dataset [1].

- **Phase 1** covered data analysis, linear and non-linear dimensionality reduction on raw pixels, 47 interpretable features, feature selection (filter, wrapper, embedded, genetic algorithm) and five standard classifiers.
- **Phase 2** adds five clustering methods, the non-linear reductions on the interpretable features, and five models written from scratch: an RBF network and an LVQ network tuned by metaheuristics, feedforward and feedback MLPs, and ANFIS.

The question for Phase 2 is: *can tuned neural and neuro-fuzzy models on 47 interpretable features beat the Phase 1 classifiers under the same strict test?*

**Main results**

- The RBF network tuned by particle swarm optimisation (PSO) is the best of the five neural and neuro-fuzzy models: test macro-F1 **0.556** against 0.463 for the final Phase 1 model, and 0.568 against 0.509 in cross-validation.
- A support vector machine (SVM) tuned in the same way scores slightly higher, **0.580**. The difference is not certain on our test set.
- Tuning gives most of the gain: random search alone reaches more than 90% of it. For the RBF network, PSO, the genetic algorithm and the grey wolf optimiser add a small but significant improvement.
- No clustering method recovers the diagnoses (best adjusted Rand index 0.11).
- Melanoma recall did not improve: 0.50 against 0.51 in Phase 1.

# 2. Dataset and preprocessing

HAM10000 contains **10,015 dermoscopic images of 7,470 lesions** with the diagnosis, age, sex and body location. There are seven classes.

| Class | Meaning | Images | Share | Test images |
|---|---|---|---|---|
| nv | melanocytic nevus (mole) | 6,705 | 67.0% | 1,337 |
| mel | melanoma | 1,113 | 11.1% | 218 |
| bkl | benign keratosis-like lesion | 1,099 | 11.0% | 218 |
| bcc | basal cell carcinoma | 514 | 5.1% | 100 |
| akiec | actinic keratosis or intraepithelial carcinoma | 327 | 3.3% | 62 |
| vasc | vascular lesion | 142 | 1.4% | 32 |
| df | dermatofibroma | 115 | 1.1% | 28 |

Table: The seven diagnoses. Melanoma, bcc and akiec are malignant or pre-malignant.

![Class sizes in HAM10000. Two thirds of the images are moles.](../../figures/eda_class_dist.png)

**Why the dataset is difficult**

- *Uneven classes.* There are 58 times more nevi than dermatofibromas.
- *Repeated photos.* 1,956 lesions have more than one photo, so a random split by image would put the same lesion in training and test.
- *Noise.* Hairs, black corners and different lighting; age is missing for 57 images.
- *Look-alikes.* Melanoma, nevus and benign keratosis often look the same at low resolution.

**Preprocessing.** Images are resized to 128 x 128 pixels. Missing age is filled with the training median. All features are standardised with training statistics.

**The 47 interpretable features**

- *28 image features:* mean, spread and skewness of the colour channels, colour of the lesion centre and border and their difference, texture and edge strength, and grey-level entropy.
- *19 metadata features:* age, sex (3 columns) and body location (15 columns).

# 3. Evaluation protocol

| Rule | Reason |
|---|---|
| 80/20 split by lesion: 8,020 training and 1,995 test images | No lesion appears on both sides |
| Scaling, imputation, feature ranking and tuning use training images only | Otherwise the test score is too optimistic |
| Models are chosen by lesion-grouped cross-validation | The test set stays an honest final check |
| Macro-F1 is the main measure | Always answering "nevus" gives 67% accuracy but only 0.115 macro-F1 |
| Differences below about 0.03 macro-F1 count as noise | The four rare classes have only 28 to 100 test images |

Table: The rules used for every experiment in both phases.

# 4. Summary of Phase 1

The full details are in the Phase 1 report. This section gives the results that Phase 2 builds on.

## 4.1 Reduction of raw pixels

PCA, LDA, SVD and four non-linear methods were tested on raw pixels with the same logistic regression.

| Method | Train macro-F1 | Test macro-F1 | Test acc |
|---|---|---|---|
| Raw (784 px) | 0.535 | 0.222 | 0.427 |
| PCA (50) | 0.265 | 0.241 | 0.368 |
| LDA (6) | 0.465 | 0.206 | 0.422 |
| SVD (50) | 0.262 | 0.238 | 0.354 |
| Kernel PCA (RBF) | 0.220 | 0.224 | 0.323 |
| Isomap | 0.212 | 0.208 | 0.293 |
| LLE | 0.202 | 0.202 | 0.304 |
| UMAP | 0.208 | 0.196 | 0.264 |

Table: Phase 1: logistic regression on raw-pixel representations, 80/20 test set.

All of them stop at 0.20 to 0.24 macro-F1. Raw pixels mostly describe brightness and skin colour, not the diagnosis. K-means on the PCA space gave an adjusted Rand index of only 0.006.

## 4.2 Feature selection

| Method | # features | Train macro-F1 | Test macro-F1 | Test acc |
|---|---|---|---|---|
| Filter: ANOVA-F top-30 | 30 | 0.972 | 0.477 | 0.749 |
| Embedded: Elastic Net (C=0.002) | 26 | 0.969 | 0.463 | 0.749 |
| All features | 47 | 0.974 | 0.457 | 0.749 |
| Wrapper: backward (15) | 15 | 0.968 | 0.440 | 0.731 |
| Metaheuristic: GA (21) | 21 | 0.969 | 0.438 | 0.753 |
| Embedded: L1 (C=0.002) | 12 | 0.941 | 0.427 | 0.727 |
| Wrapper: forward (15) | 15 | 0.957 | 0.422 | 0.739 |
| Filter: MI top-15 | 15 | 0.960 | 0.414 | 0.724 |
| Embedded: L2 top-12 | 12 | 0.970 | 0.388 | 0.718 |
| Filter: ANOVA-F top-5 | 5 | 0.860 | 0.283 | 0.648 |

Table: Phase 1: feature selection, every subset scored with the same Random Forest (selected rows of 18).

The interpretable features double the score (0.457 against about 0.22). No selection method clearly beats all 47 features; smaller sets mainly give a simpler model. The genetic algorithm keeps 21 features.

## 4.3 Final Phase 1 models

| Features | Model | Test acc | Test macro-F1 | ROC-AUC | CV macro-F1 | Train macro-F1 |
|---|---|---|---|---|---|---|
| All (47) | Logistic Regression | 0.660 | 0.462 | 0.902 | 0.470 | 0.513 |
| All (47) | KNN (k=15) | 0.733 | 0.337 | 0.837 | 0.351 | 1.000 |
| All (47) | SVM (RBF) | 0.670 | 0.474 | 0.923 | 0.478 | 0.660 |
| All (47) | Random Forest | 0.713 | 0.484 | 0.902 | 0.467 | 0.839 |
| All (47) | HistGradientBoosting | 0.744 | 0.506 | 0.918 | 0.502 | 0.944 |
| GA (21) | Logistic Regression | 0.625 | 0.417 | 0.892 | 0.424 | 0.455 |
| GA (21) | KNN (k=15) | 0.742 | 0.379 | 0.836 | 0.352 | 1.000 |
| GA (21) | SVM (RBF) | 0.647 | 0.438 | 0.919 | 0.453 | 0.598 |
| GA (21) | Random Forest | 0.723 | 0.464 | 0.898 | 0.461 | 0.836 |
| **GA (21)** | **HistGradientBoosting** | **0.723** | **0.463** | **0.906** | **0.509** | **0.925** |

Table: Phase 1: final models on all 47 features and on the 21 GA features. The chosen model is in bold.

Gradient boosting on the 21 GA features was chosen because it has the best cross-validated score.

**Note on the two Random Forests.** Phase 1 uses two Random Forests on purpose. The selection study scores every subset with one fixed, lightly regularised forest (`min_samples_leaf=3`, no depth limit), so that the selection methods are compared fairly with each other. The final models use a more regularised forest (`min_samples_leaf=5`, `max_depth=12`). The same 21 features therefore score 0.438 in the selection table and 0.464 in the final table: only the forest settings differ. Phase 2 models are compared with the final table.

# 5. Clustering

**Setup.** Clustering never sees the diagnosis. We used one photo per training lesion (5,976 lesions), because repeated photos would form small clusters of their own. Two feature spaces were compared: image features plus age (29) and all 47 features. The number of clusters is 7, the number of diagnoses. DBSCAN chooses its own number. Fuzzy c-means [2] and the self-organizing map [3] were written from scratch.

**Measures**

- *Silhouette* (-1 to 1): how compact and separate the clusters are.
- *ARI* and *NMI*: agreement with the diagnoses. ARI is about 0 for random groups and 1 for a perfect match.
- *Purity*: share of lesions that have the most common diagnosis of their cluster. Nevi alone already give 0.723.
- *Test macro-F1*: each cluster is named after its most common diagnosis and used as a classifier. Always answering "nevus" gives 0.115.

| Method | Setting | Clusters | Largest | Silhouette | ARI | NMI | Purity | Test macro-F1 |
|---|---|---|---|---|---|---|---|---|
| Agglomerative | Ward | 7 | 28% | 0.086 | 0.076 | 0.120 | 0.723 | 0.115 |
| Agglomerative | average linkage | 7 | 95% | 0.146 | 0.030 | 0.021 | 0.724 | 0.116 |
| Agglomerative | complete linkage | 7 | 48% | 0.110 | 0.019 | 0.033 | 0.724 | 0.133 |
| Agglomerative | single linkage | 7 | 99.8% | 0.479 | 0.000 | 0.002 | 0.724 | 0.115 |
| K-means | k = 7 | 7 | 21% | 0.147 | 0.050 | 0.098 | 0.723 | 0.115 |
| Fuzzy c-means | m = 1.1 | 7 | 21% | 0.148 | 0.054 | 0.101 | 0.723 | 0.115 |
| Fuzzy c-means | m = 2.0 | 7 | 47% | -0.034 | 0.023 | 0.037 | 0.724 | 0.121 |
| SOM | 12 x 12 units, 7 groups | 7 | 24% | 0.094 | 0.029 | 0.111 | 0.723 | 0.115 |
| SOM | 144 units | 144 | 2% | 0.018 | 0.003 | 0.111 | 0.743 | 0.230 |
| DBSCAN | eps = 2.25, 29% noise | 5 | 70% | 0.002 | 0.112 | 0.034 | 0.724 | 0.115 |

Table: Clustering of 5,976 training lesions on image features and age (29 features).

| Method | Setting | Clusters | Largest | Silhouette | ARI | NMI | Purity | Test macro-F1 |
|---|---|---|---|---|---|---|---|---|
| Agglomerative | Ward | 7 | 34% | 0.071 | 0.086 | 0.110 | 0.732 | 0.170 |
| Agglomerative | average linkage | 7 | 98% | 0.451 | -0.001 | 0.010 | 0.724 | 0.116 |
| Agglomerative | complete linkage | 7 | 67% | 0.120 | -0.031 | 0.021 | 0.723 | 0.115 |
| Agglomerative | single linkage | 7 | 96% | 0.367 | 0.022 | 0.018 | 0.723 | 0.115 |
| K-means | k = 7 | 7 | 23% | 0.087 | 0.072 | 0.115 | 0.723 | 0.115 |
| Fuzzy c-means | m = 1.1 | 7 | 21% | 0.081 | 0.065 | 0.111 | 0.723 | 0.115 |
| Fuzzy c-means | m = 2.0 | 6 | 52% | -0.159 | 0.003 | 0.027 | 0.724 | 0.116 |
| SOM | 12 x 12 units, 7 groups | 7 | 31% | 0.052 | 0.036 | 0.093 | 0.723 | 0.115 |
| SOM | 144 units | 123 | 2% | 0.065 | 0.004 | 0.112 | 0.749 | 0.227 |
| DBSCAN | eps = 4.79, 3% noise | 10 | 86% | 0.168 | 0.036 | 0.030 | 0.725 | 0.130 |

Table: The same methods on all 47 features.

![Before and after clustering, on the first two principal components.](../../figures/p2_clusters_before_after.png)

![Choosing the number of clusters for K-means, and the radius for DBSCAN.](../../figures/p2_cluster_selection.png)

![Dendrogram of the agglomerative (Ward) clustering.](../../figures/p2_dendrogram.png)

![Diagnoses inside each cluster.](../../figures/p2_cluster_composition.png)

![Self-organizing map: 12 x 12 units.](../../figures/p2_som.png)

**Interpretation**

1. **No method recovers the diagnoses.** The best ARI is 0.11 and purity stays at the share of nevi. Nevus is the most common diagnosis in nearly every cluster, so the clusters do not work as a classifier.
2. **The data is one dense cloud, not separate groups.** For DBSCAN [4] a smaller radius calls 45 to 65% of the lesions noise, and a larger one merges everything. The K-means silhouette is best at 2 clusters, so 7 is not a natural number.
3. **A high silhouette can mislead.** Single linkage has the best silhouette (0.479) because it puts 99.8% of the lesions in one cluster.
4. **The clusters still carry risk information.** Three Ward clusters are 92 to 95% nevi. Two others hold 28% of the lesions but about 57% of the malignant and pre-malignant ones. Clustering separates "almost certainly a mole" from "mixed", not one disease from another.
5. **Fuzzy c-means needs a small fuzzifier here.** With the usual m = 2 every lesion belongs almost equally to all clusters (entropy 0.99 of 1). With m = 1.1 it behaves like K-means.

# 6. Non-linear reduction on the interpretable features

The eight methods of Phase 1 were repeated on the 47 features with the same settings: fitted on 3,000 training images, plotted on 1,500.

| Method | Trust, pixels | Trust, features | F1, pixels (logistic) | F1, features (logistic) | F1, features (kNN) |
|---|---|---|---|---|---|
| Kernel PCA (RBF) | 0.807 | 0.749 | 0.224 | 0.332 | 0.314 |
| Isomap | 0.896 | 0.751 | 0.208 | 0.284 | 0.297 |
| LLE | 0.811 | 0.687 | 0.202 | 0.136 | 0.242 |
| UMAP | 0.906 | 0.967 | 0.196 | 0.113 | 0.292 |
| t-SNE | 0.951 | 0.980 | - | - | - |
| SNE | 0.900 | 0.872 | - | - | - |
| Metric MDS | 0.853 | 0.761 | - | - | - |
| Non-metric MDS | 0.854 | 0.781 | - | - | - |

Table: Eight non-linear methods on raw pixels (Phase 1) and on the 47 features (Phase 2). Trust = trustworthiness of the 2-D map; F1 = test macro-F1 of a classifier on the 10-dimensional output. t-SNE, SNE and MDS cannot place new images.

![The eight non-linear maps of the 47 features.](../../figures/p2_nonlinear_features.png)

**Interpretation**

1. **Interpretable features beat raw pixels for two of the four methods.** Kernel PCA rises from 0.224 to 0.332 and Isomap from 0.208 to 0.284.
2. **A faithful map is not a good classifier.** UMAP keeps neighbours best of the four (0.97) but scores only 0.113 with a linear classifier, because its map is made of separate islands. Nearest neighbours on the same output reach 0.292.
3. **LLE collapses onto a line.** The sex and location columns split the data into disconnected groups, which breaks the assumption of one connected surface.
4. **No method beats using the 47 features directly** (0.46 to 0.51 in Phase 1). Here these methods are useful for pictures, not for accuracy.

# 7. Tuning RBF and LVQ with metaheuristics

## 7.1 Models and search

**RBF network** [5]. Gaussian units are placed on K-means centres. The output weights are solved directly by weighted ridge regression.

**LVQ** [3]. Each class has a few labelled prototypes. For each training image the nearest prototype wins: it moves closer if its class is right and away if it is wrong (competitive learning).

| RBF setting | Range | LVQ setting | Range |
|---|---|---|---|
| number of centres | 10 to 300 | prototypes per class | 1 to 12 |
| width factor | 0.3 to 4 | learning rate | 0.005 to 0.5 |
| ridge strength | 0.0001 to 100 | learning-rate decay | 0.80 to 1 |
| class-weight exponent (tau) | 0 to 1 | class-weight exponent (tau) | 0 to 1 |
| weight of sex and location columns | 0 to 1 | weight of sex and location columns | 0 to 1 |

Table: The search space. Five settings per model.

The last row matters for models based on distances: after scaling, a rare body location becomes a very large value and dominates the distance.

**Optimisers.** Genetic algorithm (GA), particle swarm optimisation (PSO) [6], differential evolution (DE) [7] and grey wolf optimiser (GWO) [8], with random search as the control. Each gets exactly 120 evaluations and is repeated with 3 seeds. For our research paper we later extended the study to 10 seeds (Section 7.3). The goal is the macro-F1 of a 3-fold, lesion-grouped cross-validation inside the training set.

## 7.2 Results of the first three repeats

| Model | Algorithm | CV mean | CV best | Test mean | Test std | Test AUC | Melanoma recall |
|---|---|---|---|---|---|---|---|
| RBF | Random search | 0.539 | 0.549 | 0.509 | 0.016 | 0.905 | 0.442 |
| RBF | GA | 0.562 | 0.572 | 0.524 | 0.022 | 0.908 | 0.466 |
| RBF | PSO | 0.574 | 0.579 | 0.553 | 0.006 | 0.907 | 0.486 |
| RBF | DE | 0.536 | 0.563 | 0.521 | 0.024 | 0.895 | 0.491 |
| RBF | GWO | 0.565 | 0.568 | 0.540 | 0.012 | 0.908 | 0.489 |
| RBF | none (lab settings) | 0.227 | 0.227 | 0.250 | - | - | - |
| LVQ | Random search | 0.427 | 0.432 | 0.424 | 0.003 | 0.855 | 0.347 |
| LVQ | GA | 0.444 | 0.450 | 0.444 | 0.010 | 0.860 | 0.321 |
| LVQ | PSO | 0.446 | 0.451 | 0.421 | 0.004 | 0.854 | 0.349 |
| LVQ | DE | 0.437 | 0.442 | 0.427 | 0.015 | 0.853 | 0.332 |
| LVQ | GWO | 0.442 | 0.444 | 0.441 | 0.012 | 0.853 | 0.349 |
| LVQ | none (lab settings) | 0.203 | 0.203 | 0.312 | - | - | - |

Table: Macro-F1 after tuning: mean of three repeats with 120 evaluations each.

![Best score found so far during the search.](../../figures/p2_tuning_convergence.png)

![Test macro-F1 of the tuned models: one point per repeat, and their mean.](../../figures/p2_tuning_test.png)

| Setting put back to its lab value | Tuned | Lab | CV macro-F1 | Loss |
|---|---|---|---|---|
| number of centres | 300 | 40 | 0.393 | 0.186 |
| width factor | 4 | 1 | 0.438 | 0.141 |
| class-weight exponent (tau) | 0.528 | 0 | 0.449 | 0.130 |
| weight of sex and location columns | 0.233 | 1 | 0.535 | 0.044 |
| ridge strength | 0.0001 | 0.001 | 0.558 | 0.021 |

Table: What each setting contributes to the best RBF network (cross-validated macro-F1 0.579).

**Interpretation**

1. **Tuning matters far more than the choice of algorithm.** Cross-validated macro-F1 rises from 0.227 to 0.54-0.57 for RBF and from 0.203 to 0.43-0.45 for LVQ, with every algorithm including random search.
2. **GA, PSO and GWO beat random search in all three repeats**, on average by 0.02 to 0.035 for RBF and by 0.015 to 0.02 for LVQ. DE does so for LVQ but not for RBF. With three repeats a Friedman test is **not significant** (p = 0.082 for RBF, 0.155 for LVQ). Three repeats are too few to decide this question, so we added more (Section 7.3).
3. **Three settings carry the RBF gain:** the number of centres, the width and the class weighting.
4. **The best RBF setting lies at the edge of the range** (300 centres, width 4, ridge 0.0001). We tried 600 and 1,000 centres and width 8 afterwards; the score stayed between 0.54 and 0.58, so a wider range would not have helped much.
5. **For LVQ a better cross-validated score did not mean a better test score** (correlation 0.19 over 15 runs, against 0.85 for RBF).

## 7.3 Ten repeats

For the research paper we ran seven more repeats with the same code, budget and folds, which gives 100 searches in total. Each algorithm is compared with random search repeat by repeat (Wilcoxon signed-rank test, with Holm correction for the four comparisons).

| Model | Algorithm | CV mean | CV best | Test mean | CV wins | CV p | Test wins | Test p |
|---|---|---|---|---|---|---|---|---|
| RBF | Random search | 0.540 | 0.556 | 0.511 | - | - | - | - |
| RBF | GA | 0.564 | 0.575 | 0.530 | 10 of 10 | 0.008 | 10 of 10 | 0.008 |
| RBF | PSO | 0.569 | 0.579 | 0.541 | 10 of 10 | 0.008 | 9 of 10 | 0.008 |
| RBF | DE | 0.550 | 0.566 | 0.525 | 6 of 10 | 0.250 | 7 of 10 | 0.098 |
| RBF | GWO | 0.569 | 0.574 | 0.532 | 10 of 10 | 0.008 | 10 of 10 | 0.008 |
| LVQ | Random search | 0.430 | 0.438 | 0.423 | - | - | - | - |
| LVQ | GA | 0.440 | 0.450 | 0.432 | 9 of 10 | 0.010 | 9 of 10 | 0.336 |
| LVQ | PSO | 0.445 | 0.454 | 0.418 | 10 of 10 | 0.008 | 2 of 10 | 0.580 |
| LVQ | DE | 0.438 | 0.447 | 0.424 | 10 of 10 | 0.008 | 6 of 10 | 1.000 |
| LVQ | GWO | 0.443 | 0.455 | 0.428 | 10 of 10 | 0.008 | 6 of 10 | 0.750 |

Table: Macro-F1 over ten repeats. Wins = repeats in which the algorithm beats random search; p = corrected p-value of that comparison.

**Interpretation**

1. **For the RBF network, GA, PSO and GWO are better than random search**, in cross-validation (by 0.024 to 0.029) and on the test set (by 0.019 to 0.030). Both differences are significant (p = 0.008). DE is not significantly better, and we found no reliable difference among the other three.
2. **For LVQ the gain does not reach the test set.** All four algorithms beat random search in cross-validation (by 0.008 to 0.015), but none does so significantly on the test images. Over the 50 runs the correlation between the two scores is -0.18 for LVQ and 0.78 for RBF.
3. **Tuning still matters more than the algorithm.** Random search alone reaches 92% (RBF) and 94% (LVQ) of the best average gain in cross-validation.
4. **The best RBF setting is still the one from the first three repeats.** For LVQ a slightly better setting was found in cross-validation (0.455 instead of 0.451); its test score is 0.413 instead of 0.417. The tables of Sections 8.1 to 8.4 use the first one.

# 8. MLP, RBF, LVQ and ANFIS compared

## 8.1 The models

- **MLP feedforward:** one hidden layer of tanh units and a softmax output, trained by back-propagation with Adam.
- **MLP feedback (Elman type [9]):** the same network, but the hidden layer is fed back to itself for 2 to 5 steps before the output is read.
- **RBF network** and **LVQ:** the best settings from Section 7.
- **ANFIS** [10]: first-order Takagi-Sugeno fuzzy rules with Gaussian memberships. A full grid of rules would be far too large (2 memberships on 10 inputs already need 1,024 rules), so the rules are placed on clusters. Rule outputs are solved by least squares and memberships are moved by gradient descent.

All five were written from scratch in NumPy. The gradients of the MLPs and ANFIS were checked against numerical derivatives. The MLPs and ANFIS were tuned by random search with 40 evaluations.

| Model | Untuned settings | Tuned settings |
|---|---|---|
| MLP feedforward | 32 hidden units, tau 0 | 105 hidden units, learning rate 0.004, tau 0.41 |
| MLP feedback | 32 hidden units, 3 steps, tau 0 | 77 hidden units, 3 steps, learning rate 0.0016, tau 0.34 |
| RBF network | 40 centres, width 1, tau 0 | 300 centres, width 4, ridge 0.0001, tau 0.53, metadata weight 0.23 |
| LVQ | 2 prototypes per class, learning rate 0.1 | 3 prototypes per class, learning rate 0.005, metadata weight 0.39 |
| ANFIS | 5 rules on 8 features, tau 0 | 10 rules on 19 features, tau 0.43 |

Table: Main settings before and after tuning. The untuned RBF and LVQ settings are those of the course labs. Tau sets how strongly rare classes are weighted (0 = not at all, 1 = fully balanced).

## 8.2 Results on the test set

| Model | Setting | Accuracy | Error rate | Precision | Recall | F-measure | ROC-AUC | Melanoma recall |
|---|---|---|---|---|---|---|---|---|
| MLP feedforward | untuned | 0.773 | 0.227 | 0.598 | 0.461 | 0.500 | 0.923 | 0.362 |
| MLP feedforward | tuned | 0.731 | 0.269 | 0.479 | 0.527 | 0.498 | 0.917 | 0.381 |
| MLP feedback | untuned | 0.767 | 0.233 | 0.569 | 0.489 | 0.518 | 0.925 | 0.413 |
| MLP feedback | tuned | 0.753 | 0.247 | 0.507 | 0.525 | 0.511 | 0.925 | 0.399 |
| RBF network | untuned | 0.716 | 0.284 | 0.311 | 0.237 | 0.250 | 0.848 | 0.170 |
| **RBF network** | **tuned** | **0.766** | **0.234** | **0.569** | **0.556** | **0.556** | **0.909** | **0.495** |
| LVQ | untuned | 0.712 | 0.288 | 0.431 | 0.274 | 0.312 | 0.774 | 0.234 |
| LVQ | tuned | 0.734 | 0.266 | 0.455 | 0.397 | 0.417 | 0.851 | 0.344 |
| ANFIS | untuned | 0.722 | 0.278 | 0.344 | 0.270 | 0.289 | 0.867 | 0.275 |
| ANFIS | tuned | 0.751 | 0.249 | 0.494 | 0.469 | 0.473 | 0.909 | 0.450 |

Table: 80/20 test set, 1,995 images. Precision, recall and F-measure are macro averages.

| Model | Test macro-F1 | 95% range | RBF lead | 95% range of the lead | RBF better in |
|---|---|---|---|---|---|
| MLP feedforward | 0.498 | 0.449 to 0.543 | 0.058 | 0.017 to 0.102 | 99.7% |
| MLP feedback | 0.511 | 0.461 to 0.558 | 0.045 | 0.005 to 0.084 | 98.3% |
| RBF network | 0.556 | 0.505 to 0.603 | - | - | - |
| LVQ | 0.417 | 0.375 to 0.461 | 0.139 | 0.092 to 0.187 | 100.0% |
| ANFIS | 0.473 | 0.426 to 0.516 | 0.084 | 0.045 to 0.122 | 100.0% |

Table: How sure the ranking is: whole test lesions drawn again 2,000 times.

## 8.3 Cross-validation, overfitting and underfitting

| Model | Setting | CV accuracy | CV macro-F1 | Train F1 | Test F1 | Gap | Verdict |
|---|---|---|---|---|---|---|---|
| MLP feedforward | untuned | 0.760 ± 0.008 | 0.502 ± 0.019 | 0.573 | 0.500 | 0.073 | balanced |
| MLP feedforward | tuned | 0.742 ± 0.009 | 0.539 ± 0.022 | 0.813 | 0.498 | 0.315 | overfits |
| MLP feedback | untuned | 0.763 ± 0.003 | 0.520 ± 0.013 | 0.634 | 0.518 | 0.116 | balanced |
| MLP feedback | tuned | 0.752 ± 0.010 | 0.555 ± 0.026 | 0.765 | 0.511 | 0.254 | overfits |
| RBF network | untuned | 0.704 ± 0.004 | 0.236 ± 0.012 | 0.253 | 0.250 | 0.002 | underfits |
| **RBF network** | **tuned** | **0.763 ± 0.016** | **0.568 ± 0.022** | **0.642** | **0.556** | **0.085** | **balanced** |
| LVQ | untuned | 0.695 ± 0.006 | 0.237 ± 0.029 | 0.305 | 0.312 | -0.007 | underfits |
| LVQ | tuned | 0.723 ± 0.004 | 0.420 ± 0.028 | 0.517 | 0.417 | 0.100 | underfits |
| ANFIS | untuned | 0.718 ± 0.007 | 0.285 ± 0.017 | 0.298 | 0.289 | 0.009 | underfits |
| ANFIS | tuned | 0.755 ± 0.010 | 0.516 ± 0.017 | 0.610 | 0.473 | 0.138 | balanced |

Table: Lesion-grouped 5-fold cross-validation (average ± standard deviation), and training against test macro-F1.

Rule for the verdict: a gap above 0.15 is overfitting; a training score below 0.55 with a small gap is underfitting.

![Training, cross-validated and test macro-F1 of every model.](../../figures/p2_model_comparison.png)

![Training loss of the two MLPs and ANFIS, the models trained step by step.](../../figures/p2_loss_curves.png)

## 8.4 Confusion matrices and ROC curves

![Test confusion matrices of the tuned models.](../../figures/p2_confusion.png)

![ROC curves. Left: melanoma against the rest, all tuned models. Right: every class for the feedback MLP, the tuned model with the highest ROC-AUC.](../../figures/p2_roc.png)

| Class | Test images | RBF network | MLP feedback | MLP feedforward | ANFIS | LVQ |
|---|---|---|---|---|---|---|
| akiec | 62 | 0.53 | 0.45 | 0.43 | 0.44 | 0.41 |
| bcc | 100 | 0.57 | 0.56 | 0.50 | 0.46 | 0.34 |
| bkl | 218 | 0.50 | 0.53 | 0.48 | 0.52 | 0.42 |
| df | 28 | 0.45 | 0.37 | 0.42 | 0.14 | 0.12 |
| mel | 218 | 0.50 | 0.41 | 0.38 | 0.47 | 0.42 |
| nv | 1,337 | 0.90 | 0.89 | 0.88 | 0.89 | 0.87 |
| vasc | 32 | 0.45 | 0.36 | 0.39 | 0.40 | 0.33 |

Table: F1 per class for the tuned models on the test set.

## 8.5 Interpretation

1. **The tuned RBF network is the best of the five models** in cross-validation (0.568) and on the test set (0.556). It beats each of the other four tuned models in at least 98% of the resamples. It is also above the final Phase 1 model (0.463), the best Phase 1 test score (0.506, gradient boosting on all 47 features) and both Random Forests (0.438 and 0.464 on the 21 GA features). The Phase 1 models were not tuned with the same effort; Section 8.6 closes this gap.
2. **The MLP is the best of the five without tuning** (0.50 to 0.52). Tuning raised its cross-validated score but not its test score, and it now **overfits**: 0.81 in training against 0.50 in the test for the feedforward network, 0.76 against 0.51 for the feedback network. With a larger search the feedforward network does better (Section 8.6).
3. **Feedback helps little.** The feedback MLP is only 0.01 to 0.02 higher, which is within noise. The inputs are not a sequence, so the feedback has no time structure to use.
4. **Untuned RBF, LVQ and ANFIS underfit.** They miss most images of the rare classes. Tuned LVQ still underfits: a few prototypes per class are too simple for these features.
5. **ANFIS (0.473) is close to the MLP** with only 10 rules on 19 features.
6. **Accuracy hides the differences.** The untuned MLP has the highest accuracy (0.773) but finds only 36% of the melanomas.
7. **Melanoma is still the weak point.** The RBF network finds 108 of 218 melanoma images. Of the missed ones, 48 are called nevus and 43 benign keratosis. This is not good enough for medical use. The melanoma ROC-AUC of 0.85 shows that the network does rank melanomas fairly well, so a lower decision threshold for melanoma could find more of them at the cost of more false alarms.

## 8.6 Check with models tuned in the same way

So far the RBF network had an advantage: it was tuned with 120 evaluations per search, the MLPs with 40, and the Phase 1 models kept fixed settings. For the research paper we therefore gave the feedforward MLP, an SVM with a Gaussian kernel and gradient boosting the same budget of 120 evaluations per search, on the same 47 features and folds. As before, the setting with the best cross-validated score is used.

| Tuned model | Accuracy | Test macro-F1 | CV macro-F1 | ROC-AUC | Gap | Melanoma recall | RBF lead | 95% range of the lead |
|---|---|---|---|---|---|---|---|---|
| SVM | 0.791 | 0.580 | 0.584 | 0.887 | 0.146 | 0.413 | -0.024 | -0.065 to 0.014 |
| **RBF network** | 0.766 | 0.556 | 0.568 | 0.909 | 0.085 | 0.495 | - | - |
| MLP feedforward | 0.763 | 0.525 | 0.546 | 0.935 | 0.112 | 0.431 | 0.031 | -0.014 to 0.071 |
| Gradient boosting | 0.759 | 0.504 | 0.537 | 0.920 | 0.473 | 0.477 | 0.052 | 0.005 to 0.097 |
| LVQ | 0.726 | 0.413 | 0.438 | 0.844 | 0.094 | 0.321 | 0.144 | 0.101 to 0.188 |

Table: All models tuned with 120 evaluations per search. Gap = training minus test macro-F1. The last two columns compare the RBF network with each model on 2,000 redraws of the test lesions.

**Interpretation**

1. **The SVM is slightly ahead of the RBF network**: 0.580 against 0.556 on the test set and 0.584 against 0.568 in cross-validation. The 95% range of the difference includes zero, so the test set alone does not prove it. With the same settings on ten other 80/20 splits by lesion the SVM won nine times, on average 0.595 against 0.568.
2. **The RBF network is ahead of gradient boosting and LVQ.** Its lead over the better tuned MLP (0.525) is no longer certain.
3. **The RBF network keeps other advantages.** It finds 50% of the melanomas against 41% for the SVM, has a smaller gap between training and test, and stores 300 centres instead of 3,443 support vectors.
4. **Baselines need the same tuning.** In Phase 1 the SVM on 47 features reached only 0.474 with fixed settings. Without this check we would have called the RBF network the best model.

# 9. Comparison with other studies

| Study | Data and classes | Method | Split | Reported result |
|---|---|---|---|---|
| Ahmed et al. 2023 [11] | HAM10000, 7 | MobileNet and handcrafted features, neural network | 80/20; grouping of photos by lesion not mentioned | accuracy 98.4%, AUC 97.5% |
| Ayoade et al. 2026 [12] | 2,700 DermNet photos, 9 balanced classes (the abstract says HAM10000) | colour and texture features, SVM tuned by Aquila and Harris Hawks optimisers | 90/10 with 10-fold cross-validation | 98.45% and 98.67%, averages of per-class accuracies |
| Khaleghpour and McKinney 2024 [13] | ISIC, 560 images, malignant or benign | neuro-fuzzy model with colonial competition | not stated in the abstract | accuracy 94% |
| Abhishek et al. 2025 [14] | DermaMNIST (made from HAM10000), 7 | ResNet-18 and ResNet-50 | corrected, no shared lesions | accuracy 84.7%, AUC 95% |
| Ours, Phase 1 reference | HAM10000, 7 | ResNet18 with metadata | 70/15/15 by lesion | macro-F1 0.615, accuracy 74.3% |
| Ours, Phase 1 | HAM10000, 7 | gradient boosting, 21 features | 80/20 by lesion | macro-F1 0.463, accuracy 72.3% |
| **Ours, Phase 2** | HAM10000, 7 | **RBF network tuned by PSO, 47 features** | 80/20 by lesion | **macro-F1 0.556, accuracy 76.6%** |
| Ours, research paper | HAM10000, 7 | SVM tuned by PSO, 47 features | 80/20 by lesion | macro-F1 0.580, accuracy 79.1% |

Table: Related studies next to our results.

Two studies report about 98%. These numbers cannot be compared directly with ours, for three reasons.

1. **Split.** From the counts of Abhishek et al. [14], 1,006 of the 7,470 lesions (13.5%) appear in more than one part of the original DermaMNIST split. A test is easier when it contains photos of lesions seen in training. Ahmed et al. do not say how they handled repeated photos; we do not claim that their result has this problem.
2. **Data.** Ayoade et al. use balanced classes from a different photo collection, not the uneven classes of HAM10000.
3. **Measure.** An average of per-class accuracies is much higher than plain accuracy. Our RBF network would read 93.3% that way instead of 76.6%.

The fairest comparison is with the corrected DermaMNIST results of Abhishek et al.: deep networks that see the full image reach 84.7% accuracy, above our 76.6% (RBF network) and 79.1% (SVM). This agrees with our own Phase 1 reference, where a deep network with metadata is also ahead.

# 10. Limitations and future work

- **Few rare images.** The rarest classes have 28 to 62 test images, so one more correct answer changes their recall by 2 to 4 points.
- **One split and one training seed.** The bootstrap covers the choice of test lesions, not the choice of training data. The ten extra splits of Section 8.6 reduce this problem for the main comparison.
- **Unequal numbers of searches in Section 8.6.** The best of 50 searches is kept for RBF and LVQ, of 10 for the MLP and of 3 for the SVM and gradient boosting. This favours RBF and LVQ.
- **Tuned scores are slightly optimistic.** The settings were chosen by cross-validation on the same training images. The test set was not used for any choice.
- **Small images.** Features come from 128 x 128 pixels, so fine structures such as pigment networks are lost.
- **Limited population.** HAM10000 comes from two sites and mostly light skin.
- **Not a medical device.** This is a course project.

**Next steps:** a goal that rewards melanoma recall, segmentation and shape features, and features from a pretrained network as input to the tuned RBF network and SVM.

# 11. Conclusion

We compared clustering, non-linear reduction and five neural and neuro-fuzzy models on 47 interpretable features, with every split made by lesion. A tuned RBF network with many wide units and half-balanced class weights reaches 0.556 test macro-F1. It is the best of our five models and beats the final Phase 1 model on the same test images. An SVM tuned with the same effort is slightly ahead with 0.580, but it finds fewer melanomas. Most of the gain comes from tuning at all: random search reaches more than 90% of it. With ten repeats, PSO, the genetic algorithm and the grey wolf optimiser add a small, significant gain for the RBF network, but not for LVQ on the test images. Clustering and the non-linear maps show why the task is hard: the diagnoses overlap in one continuous cloud. Half of the melanomas are still missed, so finding melanoma is the most important goal for further work.

# Code and files

- Notebook with both phases: `notebooks/Data_Science_Phase1_Phase2.ipynb`
- Phase 2 scripts: `scripts/08_clustering.py`, `09_nonlinear_features.py`, `10_tune_rbf_lvq.py`, `11_neural_models.py`
- Scripts of the research paper (Sections 7.3 and 8.6): `scripts/12_optimizer_study.py`, `13_paper_evaluation.py`, `14_paper_assets.py`
- Models and optimisers written from scratch: `src/ham10000/neural.py`, `clustering.py`, `tuning.py`
- Result tables: `results/p2_*.csv`, for the paper `results/paper_*.csv`. Figures: `figures/p2_*.png`

# References

[1] P. Tschandl, C. Rosendahl and H. Kittler, "The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions," *Scientific Data*, vol. 5, 180161, 2018.

[2] J. C. Bezdek, *Pattern Recognition with Fuzzy Objective Function Algorithms*. New York: Plenum Press, 1981.

[3] T. Kohonen, "The self-organizing map," *Proceedings of the IEEE*, vol. 78, no. 9, pp. 1464-1480, 1990.

[4] M. Ester, H.-P. Kriegel, J. Sander and X. Xu, "A density-based algorithm for discovering clusters in large spatial databases with noise," in *Proc. KDD*, 1996, pp. 226-231.

[5] D. S. Broomhead and D. Lowe, "Multivariable functional interpolation and adaptive networks," *Complex Systems*, vol. 2, pp. 321-355, 1988.

[6] J. Kennedy and R. Eberhart, "Particle swarm optimization," in *Proc. IEEE Int. Conf. Neural Networks*, vol. 4, 1995, pp. 1942-1948.

[7] R. Storn and K. Price, "Differential evolution: a simple and efficient heuristic for global optimization over continuous spaces," *Journal of Global Optimization*, vol. 11, pp. 341-359, 1997.

[8] S. Mirjalili, S. M. Mirjalili and A. Lewis, "Grey wolf optimizer," *Advances in Engineering Software*, vol. 69, pp. 46-61, 2014.

[9] J. L. Elman, "Finding structure in time," *Cognitive Science*, vol. 14, no. 2, pp. 179-211, 1990.

[10] J.-S. R. Jang, "ANFIS: adaptive-network-based fuzzy inference system," *IEEE Transactions on Systems, Man, and Cybernetics*, vol. 23, no. 3, pp. 665-685, 1993.

[11] I. A. Ahmed, E. M. Senan, H. S. A. Shatnawi, Z. M. Alkhraisha and M. M. A. Al-Azzam, "Multi-models of analyzing dermoscopy images for early detection of multi-class skin lesions based on fused features," *Processes*, vol. 11, no. 3, 910, 2023.

[12] O. B. Ayoade et al., "An intelligent dermoscopic image analysis framework for skin cancer detection using enhanced metaheuristic-optimised support vector machines," *LAUTECH Journal of Computing and Informatics*, vol. 5, no. 1, pp. 117-152, 2026.

[13] H. Khaleghpour and B. McKinney, "Optimizing neuro-fuzzy and colonial competition algorithms for skin cancer diagnosis in dermatoscopic images," arXiv:2505.08886.

[14] K. Abhishek, A. Jain and G. Hamarneh, "Investigating the quality of DermaMNIST and Fitzpatrick17k dermatological image datasets," *Scientific Data*, vol. 12, 196, 2025.
