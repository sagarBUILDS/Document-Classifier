import os
import re
import random
from typing import Tuple
import mimetypes

class DocumentClassifier:
    """
    A document classifier that assigns priority labels based on document content analysis.
    This is a simplified implementation - in production, you'd use ML models.
    """
    
    def __init__(self):
        # Keywords that indicate different priority levels
        self.high_priority_keywords = [
            'urgent', 'critical', 'emergency', 'asap', 'immediate', 'deadline',
            'important', 'priority', 'crisis', 'escalation', 'alert', 'warning',
            'contract', 'legal', 'compliance', 'audit', 'security', 'breach',
            'confidential', 'sensitive', 'classified'
        ]
        
        self.medium_priority_keywords = [
            'meeting', 'schedule', 'appointment', 'review', 'update', 'report',
            'proposal', 'project', 'plan', 'strategy', 'budget', 'invoice',
            'payment', 'order', 'request', 'application', 'form'
        ]
        
        self.low_priority_keywords = [
            'newsletter', 'announcement', 'memo', 'notification', 'info',
            'general', 'routine', 'standard', 'regular', 'normal', 'fyi',
            'reference', 'archive', 'backup', 'template'
        ]
        
        # File type priority modifiers
        self.high_priority_extensions = ['.pdf', '.docx', '.doc']
        self.medium_priority_extensions = ['.txt', '.rtf']
        
    def extract_text_from_file(self, file_path: str) -> str:
        """
        Extract text content from various file types.
        This is a simplified implementation.
        """
        file_extension = os.path.splitext(file_path)[1].lower()
        
        try:
            if file_extension == '.txt':
                with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                    return f.read()
            
            elif file_extension == '.pdf':
                # For PDF files, we'll use a simple approach
                # In production, use PyPDF2, pdfplumber, or similar
                try:
                    import PyPDF2
                    with open(file_path, 'rb') as f:
                        reader = PyPDF2.PdfReader(f)
                        text = ""
                        for page in reader.pages:
                            text += page.extract_text()
                        return text
                except ImportError:
                    # Fallback: analyze filename and return basic content
                    filename = os.path.basename(file_path)
                    return f"PDF document: {filename}"
            
            elif file_extension in ['.doc', '.docx']:
                # For Word documents
                try:
                    from docx import Document
                    doc = Document(file_path)
                    text = ""
                    for paragraph in doc.paragraphs:
                        text += paragraph.text + "\n"
                    return text
                except ImportError:
                    # Fallback: analyze filename
                    filename = os.path.basename(file_path)
                    return f"Word document: {filename}"
            
            elif file_extension == '.rtf':
                # For RTF files, basic text extraction
                with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                    content = f.read()
                    # Remove RTF formatting codes (basic approach)
                    text = re.sub(r'\\[a-z]+\d*\s?', '', content)
                    text = re.sub(r'[{}]', '', text)
                    return text
            
            else:
                # Unknown file type, try to read as text
                with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                    return f.read()
                    
        except Exception as e:
            # If we can't read the file, use filename for classification
            filename = os.path.basename(file_path)
            return f"Unable to read file content: {filename}"
    
    def analyze_content(self, text: str) -> Tuple[str, float]:
        """
        Analyze text content and determine priority based on keywords.
        Returns priority level and confidence score.
        """
        text_lower = text.lower()
        
        # Count keyword occurrences
        high_count = sum(1 for keyword in self.high_priority_keywords if keyword in text_lower)
        medium_count = sum(1 for keyword in self.medium_priority_keywords if keyword in text_lower)
        low_count = sum(1 for keyword in self.low_priority_keywords if keyword in text_lower)
        
        # Calculate scores
        total_keywords = high_count + medium_count + low_count
        
        if total_keywords == 0:
            # No keywords found, assign medium priority with low confidence
            return 'MEDIUM', 0.3
        
        high_score = high_count * 3  # High priority keywords have more weight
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
        
        # Ensure minimum confidence
        confidence = max(0.1, confidence)
        
        return priority, round(confidence, 2)
    
    def analyze_file_metadata(self, file_path: str) -> float:
        """
        Analyze file metadata (name, size, type) for additional priority hints.
        Returns a modifier score.
        """
        filename = os.path.basename(file_path).lower()
        file_extension = os.path.splitext(file_path)[1].lower()
        file_size = os.path.getsize(file_path)
        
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
        
        # File size consideration (very large files might be important)
        if file_size > 1024 * 1024:  # > 1MB
            modifier += 0.05
        
        return modifier
    
    def classify_document(self, file_path: str) -> Tuple[str, float]:
        """
        Main method to classify a document and return priority with confidence.
        
        Args:
            file_path (str): Path to the document file
            
        Returns:
            Tuple[str, float]: Priority level ('HIGH', 'MEDIUM', 'LOW') and confidence score (0.0-1.0)
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        
        # Extract text content
        text_content = self.extract_text_from_file(file_path)
        
        # Analyze content for priority
        priority, confidence = self.analyze_content(text_content)
        
        # Apply metadata modifier
        metadata_modifier = self.analyze_file_metadata(file_path)
        confidence = min(1.0, confidence + metadata_modifier)
        
        # Add some randomness for demonstration (remove in production)
        if len(text_content) < 50:  # Very short content
            priorities = ['HIGH', 'MEDIUM', 'LOW']
            confidences = [0.6, 0.7, 0.5]
            idx = random.randint(0, 2)
            priority = priorities[idx]
            confidence = confidences[idx]
        
        return priority, round(confidence, 2)
    
    def batch_classify(self, file_paths: list) -> dict:
        """
        Classify multiple documents at once.
        
        Args:
            file_paths (list): List of file paths to classify
            
        Returns:
            dict: Dictionary with file paths as keys and (priority, confidence) tuples as values
        """
        results = {}
        
        for file_path in file_paths:
            try:
                priority, confidence = self.classify_document(file_path)
                results[file_path] = (priority, confidence)
            except Exception as e:
                results[file_path] = ('ERROR', str(e))
        
        return results

# Example usage and testing
if __name__ == "__main__":
    classifier = DocumentClassifier()
    
    # Test with sample text
    sample_texts = [
        "This is an urgent contract that requires immediate attention. Critical deadline approaching.",
        "Monthly newsletter with general updates and announcements for your information.",
        "Meeting agenda for next week's project review and budget discussion."
    ]
    
    for i, text in enumerate(sample_texts):
        priority, confidence = classifier.analyze_content(text)
        print(f"Sample {i+1}: Priority={priority}, Confidence={confidence}")