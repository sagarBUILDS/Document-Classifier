import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class MLPriorityTrainer:
    """
    Machine Learning model trainer for priority classification using the synapse datasets.
    Now supports multiple datasets for improved training performance.
    """
    
    def __init__(self, csv_paths=['synapse_priority_dataset.csv', 'synapse_priority_dataset_2.csv']):
        self.csv_paths = csv_paths if isinstance(csv_paths, list) else [csv_paths]
        self.df = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.best_model = None
        self.models = {}
        
        # Priority mapping - you can adjust this based on domain knowledge
        self.priority_mapping = {
            'LOW': [1, 2, 3, 4],
            'MEDIUM': [5, 6, 7], 
            'HIGH': [8, 9, 10]
        }
    
    def load_and_preprocess_data(self):
        """Load and preprocess multiple datasets"""
        print("Loading datasets...")
        
        dataframes = []
        for i, csv_path in enumerate(self.csv_paths):
            if os.path.exists(csv_path):
                df_temp = pd.read_csv(csv_path)
                df_temp['dataset_source'] = i + 1  # Add source identifier
                dataframes.append(df_temp)
                print(f"Loaded {csv_path}: {df_temp.shape[0]} records")
            else:
                print(f"Warning: {csv_path} not found, skipping...")
        
        if not dataframes:
            raise FileNotFoundError("No valid datasets found!")
        
        # Combine all datasets
        self.df = pd.concat(dataframes, ignore_index=True)
        print(f"\nCombined dataset shape: {self.df.shape}")
        
        # Remove any duplicates
        initial_size = len(self.df)
        self.df = self.df.drop_duplicates()
        final_size = len(self.df)
        if initial_size != final_size:
            print(f"Removed {initial_size - final_size} duplicate records")
        
        print(f"Final dataset shape: {self.df.shape}")
        print(f"Priority distribution in combined dataset:")
        print(self.df['priority'].value_counts().sort_index())
        
        # Map numeric priorities to categories
        def map_priority_to_category(priority):
            if priority in self.priority_mapping['HIGH']:
                return 'HIGH'
            elif priority in self.priority_mapping['MEDIUM']:
                return 'MEDIUM'
            else:
                return 'LOW'
        
        self.df['priority_category'] = self.df['priority'].apply(map_priority_to_category)
        
        print(f"\nPriority category distribution:")
        print(self.df['priority_category'].value_counts())
        
        # Prepare features
        self.prepare_features()
    
    def prepare_features(self):
        """Prepare features for training"""
        print("\nPreparing features...")
        
        # Select numeric features
        numeric_features = [
            'engine_temp', 'rpm', 'rpm_expected', 'tire_pressure_diff',
            'battery_voltage', 'speed_kmh', 'accel_g', 'packet_size_kb',
            'signal_strength_db', 'location_mobility', 'time_since_last_packet_ms'
        ]
        
        # One-hot encode event_type
        event_dummies = pd.get_dummies(self.df['event_type'], prefix='event')
        
        # Extract time features from timestamp
        self.df['timestamp'] = pd.to_datetime(self.df['timestamp'])
        self.df['hour'] = self.df['timestamp'].dt.hour
        self.df['minute'] = self.df['timestamp'].dt.minute
        self.df['second'] = self.df['timestamp'].dt.second
        
        # Create derived features
        self.df['rpm_diff'] = self.df['rpm'] - self.df['rpm_expected']
        self.df['rpm_ratio'] = self.df['rpm'] / (self.df['rpm_expected'] + 1e-6)
        self.df['speed_accel_ratio'] = self.df['speed_kmh'] / (self.df['accel_g'] + 1e-6)
        
        # Add dataset source as a feature
        dataset_dummies = pd.get_dummies(self.df['dataset_source'], prefix='dataset')
        
        # Combine all features
        feature_columns = numeric_features + ['hour', 'minute', 'second', 'rpm_diff', 'rpm_ratio', 'speed_accel_ratio']
        X_numeric = self.df[feature_columns]
        
        # Combine with categorical features
        X = pd.concat([X_numeric, event_dummies, dataset_dummies], axis=1)
        y = self.df['priority_category']
        
        print(f"Feature matrix shape: {X.shape}")
        print(f"Features: {list(X.columns)}")
        
        # Split the data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Scale the features
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        print(f"Training set shape: {self.X_train.shape}")
        print(f"Test set shape: {self.X_test.shape}")
    
    def train_models(self):
        """Train multiple models and compare their performance"""
        print("\nTraining models...")
        
        # Define models to train
        models_to_train = {
            'RandomForest': RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=42,
                n_jobs=-1
            ),
            'GradientBoosting': GradientBoostingClassifier(
                n_estimators=100,
                max_depth=6,
                random_state=42
            ),
            'SVM': SVC(
                kernel='rbf',
                C=1.0,
                random_state=42,
                probability=True
            )
        }
        
        results = {}
        
        for name, model in models_to_train.items():
            print(f"\nTraining {name}...")
            
            # For SVM, use scaled data
            if name == 'SVM':
                X_train_use = self.X_train_scaled
                X_test_use = self.X_test_scaled
            else:
                X_train_use = self.X_train
                X_test_use = self.X_test
            
            # Train the model
            model.fit(X_train_use, self.y_train)
            
            # Make predictions
            y_pred = model.predict(X_test_use)
            y_pred_proba = model.predict_proba(X_test_use)
            
            # Calculate metrics
            accuracy = accuracy_score(self.y_test, y_pred)
            
            # Cross-validation score
            cv_scores = cross_val_score(model, X_train_use, self.y_train, cv=5)
            
            results[name] = {
                'model': model,
                'accuracy': accuracy,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'predictions': y_pred,
                'probabilities': y_pred_proba
            }
            
            print(f"{name} - Accuracy: {accuracy:.4f}")
            print(f"{name} - CV Score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
            print(f"\nClassification Report for {name}:")
            print(classification_report(self.y_test, y_pred))
        
        # Select best model
        best_model_name = max(results.keys(), key=lambda k: results[k]['cv_mean'])
        self.best_model = results[best_model_name]['model']
        self.best_model_name = best_model_name
        self.models = results
        
        print(f"\nBest model: {best_model_name} with CV score: {results[best_model_name]['cv_mean']:.4f}")
        
        return results
    
    def optimize_best_model(self):
        """Optimize hyperparameters of the best model"""
        print(f"\nOptimizing {self.best_model_name}...")
        
        if self.best_model_name == 'RandomForest':
            param_grid = {
                'n_estimators': [100, 200],
                'max_depth': [8, 10, 12],
                'min_samples_split': [2, 5],
                'min_samples_leaf': [1, 2]
            }
            base_model = RandomForestClassifier(random_state=42, n_jobs=-1)
            X_use = self.X_train
            
        elif self.best_model_name == 'GradientBoosting':
            param_grid = {
                'n_estimators': [100, 150],
                'max_depth': [4, 6, 8],
                'learning_rate': [0.1, 0.05],
                'min_samples_split': [2, 5]
            }
            base_model = GradientBoostingClassifier(random_state=42)
            X_use = self.X_train
            
        elif self.best_model_name == 'SVM':
            param_grid = {
                'C': [0.1, 1, 10],
                'kernel': ['rbf', 'linear'],
                'gamma': ['scale', 'auto']
            }
            base_model = SVC(random_state=42, probability=True)
            X_use = self.X_train_scaled
        
        # Grid search
        grid_search = GridSearchCV(
            base_model, param_grid, cv=5, 
            scoring='accuracy', n_jobs=-1, verbose=1
        )
        
        grid_search.fit(X_use, self.y_train)
        
        self.best_model = grid_search.best_estimator_
        
        print(f"Best parameters: {grid_search.best_params_}")
        print(f"Best CV score: {grid_search.best_score_:.4f}")
        
        # Test the optimized model
        if self.best_model_name == 'SVM':
            y_pred = self.best_model.predict(self.X_test_scaled)
        else:
            y_pred = self.best_model.predict(self.X_test)
        
        test_accuracy = accuracy_score(self.y_test, y_pred)
        print(f"Optimized model test accuracy: {test_accuracy:.4f}")
    
    def save_model(self, model_path='models/priority_classifier.joblib', 
                   scaler_path='models/scaler.joblib'):
        """Save the trained model and scaler"""
        import os
        os.makedirs('models', exist_ok=True)
        
        # Save model
        joblib.dump(self.best_model, model_path)
        print(f"Model saved to {model_path}")
        
        # Save scaler
        joblib.dump(self.scaler, scaler_path)
        print(f"Scaler saved to {scaler_path}")
        
        # Save feature columns
        feature_info = {
            'feature_columns': list(self.X_train.columns),
            'model_type': self.best_model_name,
            'priority_mapping': self.priority_mapping,
            'datasets_used': self.csv_paths,
            'total_training_samples': len(self.df),
            'dataset_distribution': self.df['dataset_source'].value_counts().to_dict(),
            'trained_on': datetime.now().isoformat(),
            'model_version': '2.0'
        }
        
        joblib.dump(feature_info, 'models/feature_info.joblib')
        print("Feature info saved to models/feature_info.joblib")
    
    def plot_feature_importance(self):
        """Plot feature importance for tree-based models"""
        if hasattr(self.best_model, 'feature_importances_'):
            plt.figure(figsize=(12, 8))
            
            feature_importance = pd.DataFrame({
                'feature': self.X_train.columns,
                'importance': self.best_model.feature_importances_
            }).sort_values('importance', ascending=True)
            
            # Plot top 20 features
            top_features = feature_importance.tail(20)
            plt.barh(range(len(top_features)), top_features['importance'])
            plt.yticks(range(len(top_features)), top_features['feature'])
            plt.xlabel('Feature Importance')
            plt.title(f'Top 20 Feature Importances - {self.best_model_name}')
            plt.tight_layout()
            plt.savefig('models/feature_importance.png', dpi=300, bbox_inches='tight')
            plt.show()
            print("Feature importance plot saved to models/feature_importance.png")
        else:
            print("Feature importance not available for this model type")
    
    def evaluate_model(self):
        """Comprehensive model evaluation"""
        print("\n" + "="*50)
        print("FINAL MODEL EVALUATION")
        print("="*50)
        
        # Make predictions
        if self.best_model_name == 'SVM':
            y_pred = self.best_model.predict(self.X_test_scaled)
            y_pred_proba = self.best_model.predict_proba(self.X_test_scaled)
        else:
            y_pred = self.best_model.predict(self.X_test)
            y_pred_proba = self.best_model.predict_proba(self.X_test)
        
        # Accuracy
        accuracy = accuracy_score(self.y_test, y_pred)
        print(f"Final Test Accuracy: {accuracy:.4f}")
        
        # Classification report
        print("\nClassification Report:")
        print(classification_report(self.y_test, y_pred))
        
        # Confusion matrix
        print("\nConfusion Matrix:")
        cm = confusion_matrix(self.y_test, y_pred)
        print(cm)
        
        # Plot confusion matrix
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['HIGH', 'LOW', 'MEDIUM'],
                   yticklabels=['HIGH', 'LOW', 'MEDIUM'])
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.title(f'Confusion Matrix - {self.best_model_name}')
        plt.tight_layout()
        plt.savefig('models/confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
        print("Confusion matrix plot saved to models/confusion_matrix.png")

def main():
    """Main training pipeline with multiple datasets"""
    print("="*60)
    print("SYNAPSE PRIORITY CLASSIFICATION MODEL TRAINER v2.0")
    print("Training on Multiple Datasets for Improved Performance")
    print("="*60)
    
    # Initialize trainer with both datasets
    trainer = MLPriorityTrainer([
        'synapse_priority_dataset.csv',
        'synapse_priority_dataset_2.csv'
    ])
    
    # Load and preprocess data
    trainer.load_and_preprocess_data()
    
    # Train models
    results = trainer.train_models()
    
    # Optimize best model
    trainer.optimize_best_model()
    
    # Evaluate model
    trainer.evaluate_model()
    
    # Plot feature importance
    trainer.plot_feature_importance()
    
    # Save model
    trainer.save_model()
    
    print("\n" + "="*60)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("="*60)
    print(f"Best model: {trainer.best_model_name}")
    print(f"Training data size: {trainer.df.shape[0]:,} records")
    print(f"Features used: {len(trainer.X_train.columns)}")
    print("Model files saved in 'models/' directory")
    print("You can now use the improved trained model in your Flask application")

if __name__ == "__main__":
    main()