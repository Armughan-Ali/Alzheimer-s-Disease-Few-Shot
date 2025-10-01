from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import EditedNearestNeighbors
from imblearn.pipeline import Pipeline

def apply_smote_enn(X_train, y_train):
    """
    Applies SMOTE-ENN (Synthetic Minority Over-sampling Technique combined with Edited Nearest Neighbor) 
    to balance the dataset.

    Parameters:
    X_train (ndarray): Feature matrix for training data.
    y_train (ndarray): Class labels for the training data.

    Returns:
    ndarray, ndarray: Resampled feature matrix and labels.
    """
    smote = SMOTE(sampling_strategy='auto')
    enn = EditedNearestNeighbors(sampling_strategy='auto')
    pipeline = Pipeline(steps=[('smote', smote), ('enn', enn)])
    X_resampled, y_resampled = pipeline.fit_resample(X_train, y_train)
    return X_resampled, y_resampled

# Example usage with synthetic data
from sklearn.datasets import make_classification
X_train, y_train = make_classification(n_samples=1000, n_features=20, n_classes=3, n_clusters_per_class=1,
                                       weights=[0.5, 0.3, 0.2], random_state=42)
X_resampled, y_resampled = apply_smote_enn(X_train, y_train)
