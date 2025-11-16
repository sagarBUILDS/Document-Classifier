import os
import re
import random
import joblib
import numpy as np
import pandas as pd
from typing import Tuple, Dict, Any
import mimetypes
from datetime import datetime
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MLDocumentClassifier:
    """
    Advanced document classifier that uses ML models trained on sensor data
    and falls back to keyword-based classification when ML model is not available.
    """
    
    def __init__(self, model_path='models/priority_classifier.joblib',
                 scaler_path='models/scaler.joblib',
                 feature_info_path='models/feature_info.joblib'):
        
        self.model_path = model_path
        self.scaler_path = scaler_path
        self.feature_info_path = feature_info_path
        
        # Initialize components
        self.ml_model = None
        self.scaler = None
        self.feature_info = None
        self.use_ml = False
        
        # Try to load ML model
        self.load_ml_model()
        
        # Fallback keyword-based classifier
        self.setup_keyword_classifier()
        
    def load_ml_model(self):
        """Load the trained ML model if available"""
        try:
            if (os.path.exists(self.model_path) and 
                os.path.exists(self.scaler_path) and 
                os.path.exists(self.feature_info_path)):
                
                self.ml_model = joblib.load(self.model_path)
                self.scaler = joblib.load(self.scaler_path)
                self.feature_info = joblib.load(self.feature_info_path)
                self.use_ml = True
                
                logger.info(f"ML model loaded successfully: {self.feature_info.get('model_type', 'Unknown')}")
                logger.info(f"Model trained on: {self.feature_info.get('trained_on', 'Unknown')}")
                
            else:
                logger.warning("ML model files not found. Using keyword-based classification.")
                self.use_ml = False
                
        except Exception as e:
            logger.error(f"Error loading ML model: {e}")
            self.use_ml = False
    
    def setup_keyword_classifier(self):
        """Set up the fallback keyword-based classifier"""
        self.high_priority_keywords = [
            'urgent', 'critical', 'emergency', 'asap', 'immediate', 'deadline',
            'important', 'priority', 'crisis', 'escalation', 'alert', 'warning',
            'contract', 'legal', 'compliance', 'audit', 'security', 'breach',
            'confidential', 'sensitive', 'classified', 'brake_failure', 
            'engine_temp_spike', 'battery_warning'
        ]
        
        self.medium_priority_keywords = [
            'meeting', 'schedule', 'appointment', 'review', 'update', 'report',
            'proposal', 'project', 'plan', 'strategy', 'budget', 'invoice',
            'payment', 'order', 'request', 'application', 'form', 'camera_frame',
            'manual_flag', 'gps_loss'
        ]
        
        self.low_priority_keywords = [
            'newsletter', 'announcement', 'memo', 'notification', 'info',
            'general', 'routine', 'standard', 'regular', 'normal', 'fyi',
            'reference', 'archive', 'backup', 'template', 'normal_update',
            'lap_marker', 'sensor_noise'
        ]
        
        # File type priority modifiers
        self.high_priority_extensions = ['.pdf', '.docx', '.doc']
        self.medium_priority_extensions = ['.txt', '.rtf']
    
    def extract_features_from_text(self, text: str, file_path: str) -> pd.DataFrame:
        """
        Extract features from text to simulate sensor data for ML model.
        This is a creative mapping from document characteristics to sensor-like features.
        """
        # Basic text characteristics
        text_length = len(text)
        word_count = len(text.split())
        char_count = len(text)
        
        # Get file info
        file_size = os.path.getsize(file_path) if os.path.exists(file_path) else 0
        filename = os.path.basename(file_path)
        
        # Extract time features (current time as simulation)
        now = datetime.now()
        
        # Simulate sensor data based on text characteristics
        # This is a creative interpretation - in real scenario, you'd have actual sensor data
        features = {
            # Simulate engine/system health based on text urgency
            'engine_temp': 85 + (text.lower().count('urgent') + text.lower().count('critical')) * 10,
            
            # Simulate RPM based on text complexity
            'rpm': min(15000, max(3000, word_count * 50)),
            'rpm_expected': min(15000, max(3000, word_count * 45)),
            
            # Simulate pressure based on text pressure indicators
            'tire_pressure_diff': 0.1 + 0.5 * (text.lower().count('pressure') + text.lower().count('stress')),
            
            # Simulate battery based on file size (larger files = more "energy")
            'battery_voltage': 11.5 + min(2.0, file_size / (1024 * 1024)),
            
            # Simulate speed based on urgency keywords
            'speed_kmh': 50 + min(150, (text.lower().count('fast') + text.lower().count('quick') + 
                                       text.lower().count('immediate')) * 30),
            
            # Simulate acceleration based on action words
            'accel_g': 0.1 + min(1.0, (text.lower().count('action') + text.lower().count('do') + 
                                      text.lower().count('now')) * 0.3),
            
            # File size as packet size
            'packet_size_kb': min(100, file_size / 1024),
            
            # Signal strength based on text clarity (fewer special chars = better signal)
            'signal_strength_db': -90 + min(40, max(0, 40 - len(re.findall(r'[^a-zA-Z0-9\s]', text[:1000])) * 2)),
            
            # Location mobility (random for simulation)
            'location_mobility': random.randint(0, 1),
            
            # Time since last packet (random simulation)
            'time_since_last_packet_ms': random.randint(10, 1000),
            
            # Time features
            'hour': now.hour,
            'minute': now.minute,
            'second': now.second,
        }
        
        # Calculate derived features
        features['rpm_diff'] = features['rpm'] - features['rpm_expected']
        features['rpm_ratio'] = features['rpm'] / (features['rpm_expected'] + 1e-6)
        features['speed_accel_ratio'] = features['speed_kmh'] / (features['accel_g'] + 1e-6)
        
        # Event type classification based on text content
        event_types = {
            'event_battery_warning': int('battery' in text.lower() or 'power' in text.lower()),
            'event_brake_failure': int('brake' in text.lower() or 'stop' in text.lower()),
            'event_camera_frame': int('image' in text.lower() or 'photo' in text.lower() or 'video' in text.lower()),
            'event_engine_temp_spike': int('hot' in text.lower() or 'heat' in text.lower() or 'temperature' in text.lower()),
            'event_gps_loss': int('location' in text.lower() or 'gps' in text.lower() or 'position' in text.lower()),
            'event_lap_marker': int('lap' in text.lower() or 'round' in text.lower() or 'cycle' in text.lower()),
            'event_manual_flag': int('manual' in text.lower() or 'flag' in text.lower()),
            'event_normal_update': int(not any([
                'urgent' in text.lower(), 'critical' in text.lower(), 
                'emergency' in text.lower(), 'warning' in text.lower()
            ])),
            'event_sensor_noise': int('noise' in text.lower() or 'interference' in text.lower()),
            'event_tire_pressure_drop': int('tire' in text.lower() or 'pressure' in text.lower())
        }
        
        # Combine all features
        all_features = {**features, **event_types}
        
        # Create DataFrame with expected feature order
        if self.feature_info and 'feature_columns' in self.feature_info:
            # Use the exact feature order from training
            df = pd.DataFrame([all_features])
            # Reorder columns to match training data
            df = df.reindex(columns=self.feature_info['feature_columns'], fill_value=0)
        else:
            df = pd.DataFrame([all_features])
        
        return df
    
    def extract_text_from_file(self, file_path: str) -> str:
        """Extract text content from various file types"""
        file_extension = os.path.splitext(file_path)[1].lower()
        
        try:
            if file_extension == '.txt':
                with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                    return f.read()
            
            elif file_extension == '.pdf':
                try:
                    import PyPDF2
                    with open(file_path, 'rb') as f:
                        reader = PyPDF2.PdfReader(f)
                        text = ""
                        for page in reader.pages:
                            text += page.extract_text()
                        return text
                except ImportError:
                    filename = os.path.basename(file_path)
                    return f"PDF document: {filename}"
            
            elif file_extension in ['.doc', '.docx']:
                try:
                    from docx import Document
                    doc = Document(file_path)
                    text = ""
                    for paragraph in doc.paragraphs:
                        text += paragraph.text + "\n"
                    return text
                except ImportError:
                    filename = os.path.basename(file_path)
                    return f"Word document: {filename}"
            
            elif file_extension == '.rtf':
                with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                    content = f.read()
                    text = re.sub(r'\\[a-z]+\d*\s?', '', content)
                    text = re.sub(r'[{}]', '', text)
                    return text
            
            else:
                with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                    return f.read()
                    
        except Exception as e:
            logger.warning(f"Error reading file {file_path}: {e}")
            filename = os.path.basename(file_path)
            return f"Unable to read file content: {filename}"
    
    def classify_with_ml(self, text: str, file_path: str) -> Tuple[str, float]:
        """Classify using the trained ML model"""
        try:
            # Extract features
            features_df = self.extract_features_from_text(text, file_path)
            
            # Scale features
            features_scaled = self.scaler.transform(features_df)
            
            # Make prediction
            prediction = self.ml_model.predict(features_scaled)[0]
            probabilities = self.ml_model.predict_proba(features_scaled)[0]
            
            # Get confidence (maximum probability)
            confidence = max(probabilities)
            
            logger.info(f"ML prediction: {prediction}, confidence: {confidence:.2f}")
            return prediction, float(confidence)
            
        except Exception as e:
            logger.error(f"Error in ML classification: {e}")
            # Fall back to keyword-based classification
            return self.classify_with_keywords(text, file_path)
    
    def classify_with_keywords(self, text: str, file_path: str) -> Tuple[str, float]:
        """Classify using keyword-based approach"""
        text_lower = text.lower()
        
        # Count keyword occurrences
        high_count = sum(1 for keyword in self.high_priority_keywords if keyword in text_lower)
        medium_count = sum(1 for keyword in self.medium_priority_keywords if keyword in text_lower)
        low_count = sum(1 for keyword in self.low_priority_keywords if keyword in text_lower)
        
        # Calculate scores
        total_keywords = high_count + medium_count + low_count
        
        if total_keywords == 0:
            return 'MEDIUM', 0.3
        
        high_score = high_count * 3
        medium_score = medium_count * 2
        low_score = low_count * 1
        
        total_score = high_score + medium_score + low_score
        
        # Determine priority
        if high_score >= medium_score and high_score >= low_score:
            priority = 'HIGH'
            confidence = min(0.9, high_score / total_score * (total_keywords / 10))
        elif medium_score >= low_score:
            priority = 'MEDIUM'
            confidence = min(0.8, medium_score / total_score * (total_keywords / 10))
        else:
            priority = 'LOW'
            confidence = min(0.7, low_score / total_score * (total_keywords / 10))
        
        # Apply file metadata modifier
        metadata_modifier = self.analyze_file_metadata(file_path)
        confidence = min(1.0, max(0.1, confidence + metadata_modifier))
        
        return priority, round(confidence, 2)
    
    def analyze_file_metadata(self, file_path: str) -> float:
        """Analyze file metadata for additional priority hints"""
        filename = os.path.basename(file_path).lower()
        file_extension = os.path.splitext(file_path)[1].lower()
        
        modifier = 0.0
        
        # File extension modifier
        if file_extension in self.high_priority_extensions:
            modifier += 0.1
        elif file_extension in self.medium_priority_extensions:
            modifier += 0.05
        
        # Filename analysis
        urgent_in_name = any(keyword in filename for keyword in ['urgent', 'important', 'critical'])
        if urgent_in_name:
            modifier += 0.2
        
        # File size consideration
        try:
            file_size = os.path.getsize(file_path)
            if file_size > 1024 * 1024:  # > 1MB
                modifier += 0.05
        except:
            pass
        
        return modifier
    
    def classify_document(self, file_path: str) -> Tuple[str, float]:
        """
        Main method to classify a document and return priority with confidence.
        
        Args:
            file_path (str): Path to the document file
            
        Returns:
            Tuple[str, float]: Priority level ('HIGH', 'MEDIUM', 'LOW') and confidence score
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        
        # Extract text content
        text_content = self.extract_text_from_file(file_path)
        
        # Choose classification method
        if self.use_ml and self.ml_model is not None:
            logger.info("Using ML-based classification")
            priority, confidence = self.classify_with_ml(text_content, file_path)
        else:
            logger.info("Using keyword-based classification")
            priority, confidence = self.classify_with_keywords(text_content, file_path)
        
        return priority, round(confidence, 2)
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the current classification method"""
        if self.use_ml and self.feature_info:
            return {
                'method': 'ML',
                'model_type': self.feature_info.get('model_type', 'Unknown'),
                'trained_on': self.feature_info.get('trained_on', 'Unknown'),
                'features_count': len(self.feature_info.get('feature_columns', [])),
                'priority_mapping': self.feature_info.get('priority_mapping', {})
            }
        else:
            return {
                'method': 'Keywords',
                'high_keywords_count': len(self.high_priority_keywords),
                'medium_keywords_count': len(self.medium_priority_keywords),
                'low_keywords_count': len(self.low_priority_keywords)
            }

# Create alias for backward compatibility
DocumentClassifier = MLDocumentClassifier

# Example usage and testing
if __name__ == "__main__":
    classifier = MLDocumentClassifier()
    
    print("Model Info:")
    model_info = classifier.get_model_info()
    for key, value in model_info.items():
        print(f"  {key}: {value}")
    
    # Test with sample text
    sample_texts = [
        "This is an urgent contract that requires immediate attention. Critical deadline approaching.",
        "Monthly newsletter with general updates and announcements for your information.",
        "Meeting agenda for next week's project review and budget discussion."
    ]
    
    print("\nTesting classification:")
    for i, text in enumerate(sample_texts):
        # Create temporary file for testing
        temp_file = f"temp_test_{i}.txt"
        try:
            with open(temp_file, 'w', encoding='utf-8') as f:
                f.write(text)
            
            priority, confidence = classifier.classify_document(temp_file)
            print(f"Sample {i+1}: Priority={priority}, Confidence={confidence}")
            
        finally:
            if os.path.exists(temp_file):
                os.remove(temp_file)