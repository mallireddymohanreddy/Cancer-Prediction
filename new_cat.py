import os
import pandas as pd
import numpy as np
from Bio import SeqIO
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report, roc_auc_score, roc_curve, accuracy_score
from imblearn.over_sampling import SMOTE
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, StackingClassifier
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from collections import Counter
import joblib
import matplotlib.pyplot as plt
import tensorflow as tf

# Disable oneDNN warnings
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'


# Function to count and load FASTA records
def load_fasta(path, fasta_type):
    try:
        records = list(SeqIO.parse(path, "fasta"))
        if not records:
            raise ValueError(f"Empty FASTA file: {path}")
        print(f"{fasta_type}: {len(records)} samples")
        return records
    except Exception as e:
        raise ValueError(f"Error reading {fasta_type} FASTA file {path}: {e}")


# Function to compute k-mer frequencies
def kmer_frequency(sequence, k):
    return pd.Series(Counter([sequence[i:i + k] for i in range(len(sequence) - k + 1)]))


# Function to compute amino acid composition
def amino_acid_composition(sequence):
    return pd.Series(Counter(sequence))


# Physicochemical properties for amino acids
aa_properties = {
    'A': {'hydrophobicity': 1.8, 'charge': 0}, 'R': {'hydrophobicity': -4.5, 'charge': 1},
    'N': {'hydrophobicity': -3.5, 'charge': 0}, 'D': {'hydrophobicity': -3.5, 'charge': -1},
    'C': {'hydrophobicity': 2.5, 'charge': 0}, 'Q': {'hydrophobicity': -3.5, 'charge': 0},
    'E': {'hydrophobicity': -3.5, 'charge': -1}, 'G': {'hydrophobicity': -0.4, 'charge': 0},
    'H': {'hydrophobicity': -3.2, 'charge': 0}, 'I': {'hydrophobicity': 4.5, 'charge': 0},
    'L': {'hydrophobicity': 3.8, 'charge': 0}, 'K': {'hydrophobicity': -3.9, 'charge': 1},
    'M': {'hydrophobicity': 1.9, 'charge': 0}, 'F': {'hydrophobicity': 2.8, 'charge': 0},
    'P': {'hydrophobicity': -1.6, 'charge': 0}, 'S': {'hydrophobicity': -0.8, 'charge': 0},
    'T': {'hydrophobicity': -0.7, 'charge': 0}, 'W': {'hydrophobicity': -0.9, 'charge': 0},
    'Y': {'hydrophobicity': -1.3, 'charge': 0}, 'V': {'hydrophobicity': 4.2, 'charge': 0}
}


def physicochemical_features(sequence):
    hydro = sum(aa_properties.get(aa, {'hydrophobicity': 0})['hydrophobicity'] for aa in sequence) / len(sequence)
    charge = sum(aa_properties.get(aa, {'charge': 0})['charge'] for aa in sequence) / len(sequence)
    return pd.Series({'hydrophobicity': hydro, 'charge': charge})


# Extract features
def extract_features(nucleotide_records, protein_records, k_values=[3, 4]):
    features = []
    for nuc, prot in zip(nucleotide_records, protein_records):
        nuc_seq = str(nuc.seq).upper()
        prot_seq = str(prot.seq).upper()
        if not nuc_seq or not prot_seq:
            continue
        nuc_feats = [kmer_frequency(nuc_seq, k) for k in k_values]
        prot_feat = amino_acid_composition(prot_seq)
        physico_feat = physicochemical_features(prot_seq)
        combined = pd.concat(nuc_feats + [prot_feat, physico_feat])
        features.append(combined)
    return pd.DataFrame(features).fillna(0)


# Prediction function for fasta files
def predict_from_fasta(nuc_path, prot_path):
    if not os.path.isfile(nuc_path) or not os.path.isfile(prot_path):
        raise ValueError("One or both input files are not valid")

    # Load fasta files directly
    nuc_records = load_fasta(nuc_path, "Nucleotide")
    prot_records = load_fasta(prot_path, "Protein")

    if len(nuc_records) == 0 or len(prot_records) == 0:
        raise ValueError("One or both fasta files are empty")
    if len(nuc_records) != len(prot_records):
        raise ValueError(
            f"Mismatch in sample count: {len(nuc_records)} nucleotide vs {len(prot_records)} protein samples")

    print(f"New data: {len(nuc_records)} samples")
    new_data = extract_features(nuc_records, prot_records)
    if new_data.empty:
        raise ValueError("Feature extraction failed for new data")

    # Load preprocessing and models
    scaler = joblib.load('scaler.pkl')
    selector = joblib.load('selector.pkl')
    stacked_model = joblib.load('stacked_model.pkl')
    nn_model = tf.keras.models.load_model('nn_model.keras')
    original_columns = new_data.columns
    selected_features = selector.get_feature_names_out()

    new_data = new_data.reindex(columns=original_columns, fill_value=0)[selected_features]
    new_scaled = scaler.transform(new_data.to_numpy())

    # Predict
    stacked_threshold = 0.5
    nn_threshold = 0.30000000000000004
    stacked_preds = (stacked_model.predict_proba(new_scaled)[:, 1] >= stacked_threshold).astype(int)
    nn_probs = nn_model.predict(new_scaled, verbose=0).flatten()
    nn_preds = (nn_probs >= nn_threshold).astype(int)

    # Format predictions
    predictions = [
        {
            'sample': i + 1,
            'stacked': 'Cancer' if stacked_preds[i] else 'No Cancer',
            'neural_network': 'Cancer' if nn_preds[i] else 'No Cancer'
        }
        for i in range(len(nuc_records))
    ]
    return predictions


if __name__ == '__main__':
    # Define paths to training data
    base_dir = "C:/Users/User/OneDrive/Desktop/cancer project/data"
    cancer_nucleotide_path = os.path.join(base_dir, "combined.fasta")
    cancer_protein_path = os.path.join(base_dir, "combined pro.fasta")
    non_cancer_nucleotide_path = os.path.join(base_dir, "nucleo.fasta")
    non_cancer_protein_path = os.path.join(base_dir, "protine.fasta")

    # Validate file existence
    for path in [cancer_nucleotide_path, cancer_protein_path, non_cancer_nucleotide_path, non_cancer_protein_path]:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"File not found: {path}")

    # Load and count samples
    cancer_nucleotide = load_fasta(cancer_nucleotide_path, "Cancer nucleotide")
    cancer_protein = load_fasta(cancer_protein_path, "Cancer protein")
    non_cancer_nucleotide = load_fasta(non_cancer_nucleotide_path, "Non-cancer nucleotide")
    non_cancer_protein = load_fasta(non_cancer_protein_path, "Non-cancer protein")

    # Validate data consistency
    if len(cancer_nucleotide) != len(cancer_protein):
        raise ValueError(
            f"Cancer data mismatch: {len(cancer_nucleotide)} nucleotide vs {len(cancer_protein)} protein samples")
    if len(non_cancer_nucleotide) != len(non_cancer_protein):
        raise ValueError(
            f"Non-cancer data mismatch: {len(non_cancer_nucleotide)} vs {len(non_cancer_protein)} protein samples")
    if len(non_cancer_nucleotide) != 8:
        print(f"Warning: Expected 8 non-cancer samples, found {len(non_cancer_nucleotide)}")

    # Create DataFrames
    X_cancer = extract_features(cancer_nucleotide, cancer_protein)
    X_non_cancer = extract_features(non_cancer_nucleotide, non_cancer_protein)

    # Validate non-empty DataFrames
    if X_cancer.empty or X_non_cancer.empty:
        raise ValueError("Feature extraction failed: Empty DataFrame")

    # Assign labels
    X_cancer['label'] = 1
    X_non_cancer['label'] = 0

    # Combine data
    X = pd.concat([X_cancer, X_non_cancer], axis=0).drop('label', axis=1)
    y = pd.concat([X_cancer['label'], X_non_cancer['label']], axis=0)

    # Print total samples
    print(f"Total samples: {len(X)} (Cancer: {sum(y)}, Non-cancer: {len(y) - sum(y)})")

    # Initialize cross-validation
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    stacked_accuracies, nn_accuracies = [], []
    stacked_roc_aucs, nn_roc_aucs = [], []
    stacked_fpr, stacked_tpr, nn_fpr, nn_tpr = [], [], [], []

    # Store original columns
    original_columns = X.columns

    # Cross-validation loop
    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y)):
        print(f"Fold {fold + 1}")
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        # Handle constant features
        X_train = X_train.loc[:, X_train.nunique() > 1]
        X_test = X_test[X_train.columns]

        # Apply SMOTE
        smote = SMOTE(random_state=42, k_neighbors=3)
        X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
        print("Class distribution after SMOTE:", Counter(y_train_resampled))

        # Feature selection (150 features)
        selector = SelectKBest(f_classif, k=150)
        X_train_selected = selector.fit_transform(X_train_resampled, y_train_resampled)
        selected_features = X_train.columns[selector.get_support()]
        X_test_selected = X_test[selected_features]

        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_selected)
        X_test_scaled = scaler.transform(X_test_selected)

        # Train Stacked Model
        base_models = [
            ('rf', RandomForestClassifier(n_estimators=200, max_depth=7, random_state=42, class_weight='balanced')),
            ('gb', GradientBoostingClassifier(n_estimators=200, learning_rate=0.1, max_depth=5, random_state=42)),
            ('catboost', CatBoostClassifier(iterations=300, depth=6, learning_rate=0.05, verbose=0))
        ]
        stacked_model = StackingClassifier(
            estimators=base_models,
            final_estimator=CatBoostClassifier(iterations=150, depth=4, verbose=0),
            cv=3
        )
        stacked_model.fit(X_train_scaled, y_train_resampled)

        # Evaluate Stacked Model
        stacked_threshold = 0.5
        y_pred_proba = stacked_model.predict_proba(X_test_scaled)[:, 1]
        y_pred = (y_pred_proba >= stacked_threshold).astype(int)
        print("Stacked Model Performance:")
        print(f"Threshold: {stacked_threshold}")
        report = classification_report(y_test, y_pred, zero_division=0)
        print(report)
        train_pred = stacked_model.predict(X_train_scaled)
        train_accuracy = accuracy_score(y_train_resampled, train_pred)
        print(f"Training Accuracy: {train_accuracy:.2f}")
        test_accuracy = accuracy_score(y_test, y_pred)
        stacked_accuracies.append(test_accuracy)
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        stacked_roc_aucs.append(roc_auc)
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        stacked_fpr.append(fpr)
        stacked_tpr.append(tpr)

        # Train Neural Network
        nn_model = Sequential([
            Input(shape=(X_train_scaled.shape[1],)),
            Dense(128, activation='relu'),
            Dropout(0.5),
            Dense(64, activation='relu'),
            Dropout(0.5),
            Dense(16, activation='relu'),
            Dropout(0.3),
            Dense(1, activation='sigmoid')
        ])
        nn_model.compile(optimizer=Adam(0.001), loss='binary_crossentropy', metrics=['accuracy'])
        early_stopping = EarlyStopping(monitor='val_accuracy', patience=20, restore_best_weights=True)
        nn_model.fit(
            X_train_scaled, y_train_resampled,
            epochs=200, batch_size=16, validation_split=0.2,
            callbacks=[early_stopping], verbose=0
        )

        # Evaluate Neural Network
        nn_threshold = 0.30000000000000004
        nn_probs = nn_model.predict(X_test_scaled, verbose=0).flatten()
        y_pred_nn = (nn_probs >= nn_threshold).astype(int)
        print("Neural Network Performance:")
        print(f"Threshold: {nn_threshold}")
        report = classification_report(y_test, y_pred_nn, zero_division=0)
        print(report)
        train_pred_nn = (nn_model.predict(X_train_scaled, verbose=0).flatten() >= nn_threshold).astype(int)
        train_accuracy = accuracy_score(y_train_resampled, train_pred_nn)
        print(f"Training Accuracy: {train_accuracy:.2f}")
        test_accuracy = accuracy_score(y_test, y_pred_nn)
        nn_accuracies.append(test_accuracy)
        roc_auc = roc_auc_score(y_test, nn_probs)
        nn_roc_aucs.append(roc_auc)
        fpr, tpr, _ = roc_curve(y_test, nn_probs)
        nn_fpr.append(fpr)
        nn_tpr.append(tpr)

    # Summarize cross-validation results
    print("Cross-Validation Summary:")
    print(f"Stacked Model Accuracy: {np.mean(stacked_accuracies):.2f} ± {np.std(stacked_accuracies):.2f}")
    print(f"Stacked Model ROC-AUC: {np.mean(stacked_roc_aucs):.2f} ± {np.std(stacked_roc_aucs):.2f}")
    print(f"Neural Network Accuracy: {np.mean(nn_accuracies):.2f} ± {np.std(nn_accuracies):.2f}")
    print(f"Neural Network ROC-AUC: {np.mean(nn_roc_aucs):.2f} ± {np.std(nn_roc_aucs):.2f}")

    # Plot ROC curves
    plt.figure()
    for i in range(len(stacked_fpr)):
        plt.plot(stacked_fpr[i], stacked_tpr[i], alpha=0.3, color='blue',
                 label='Stacked Model (Folds)' if i == 0 else "")
        plt.plot(nn_fpr[i], nn_tpr[i], alpha=0.3, color='orange', label='Neural Network (Folds)' if i == 0 else "")
    plt.plot([0, 1], [0, 1], 'k--', label="Random Guess")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve (Cross-Validation Folds)")
    plt.legend()
    plt.savefig('roc_curve.png')
    plt.close()

    # Train final models on all data
    X = X.loc[:, X.nunique() > 1]
    smote = SMOTE(random_state=42, k_neighbors=3)
    X_resampled, y_resampled = smote.fit_resample(X, y)
    selector = SelectKBest(f_classif, k=150)
    X_selected = selector.fit_transform(X_resampled, y_resampled)
    selected_features = X.columns[selector.get_support()]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_selected)

    # Final Stacked Model
    stacked_model = StackingClassifier(
        estimators=base_models,
        final_estimator=CatBoostClassifier(iterations=150, depth=4, verbose=0),
        cv=3
    )
    stacked_model.fit(X_scaled, y_resampled)

    # Final Neural Network
    nn_model = Sequential([
        Input(shape=(X_scaled.shape[1],)),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(64, activation='relu'),
        Dropout(0.5),
        Dense(16, activation='relu'),
        Dropout(0.3),
        Dense(1, activation='sigmoid')
    ])
    nn_model.compile(optimizer=Adam(0.001), loss='binary_crossentropy', metrics=['accuracy'])
    nn_model.fit(X_scaled, y_resampled, epochs=200, batch_size=16, callbacks=[early_stopping], verbose=0)

    # Save models and preprocessing
    joblib.dump(scaler, 'scaler.pkl')
    joblib.dump(selector, 'selector.pkl')
    joblib.dump(stacked_model, 'stacked_model.pkl')
    nn_model.save('nn_model.keras')