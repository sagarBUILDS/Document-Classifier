#!/usr/bin/env python3
"""
Test script for the ML Document Classifier
"""

import os
import sys
sys.path.append('.')

from ml_document_classifier import MLDocumentClassifier

def test_classifier():
    """Test the document classifier"""
    print("="*60)
    print("TESTING ML DOCUMENT CLASSIFIER")
    print("="*60)
    
    # Initialize classifier
    classifier = MLDocumentClassifier()
    
    # Get model info
    print("Model Information:")
    model_info = classifier.get_model_info()
    for key, value in model_info.items():
        print(f"  {key}: {value}")
    
    print("\n" + "="*40)
    print("TESTING WITH SAMPLE DOCUMENTS")
    print("="*40)
    
    # Test with sample documents
    sample_docs = [
        'sample_documents/urgent_contract.txt',
        'sample_documents/meeting_agenda.txt', 
        'sample_documents/newsletter.txt'
    ]
    
    for doc_path in sample_docs:
        if os.path.exists(doc_path):
            try:
                print(f"\nClassifying: {doc_path}")
                priority, confidence = classifier.classify_document(doc_path)
                print(f"Result: Priority = {priority}, Confidence = {confidence:.2f}")
                
                # Read first 100 chars of document for context
                with open(doc_path, 'r', encoding='utf-8') as f:
                    content_preview = f.read(100).replace('\n', ' ')
                print(f"Preview: {content_preview}...")
                
            except Exception as e:
                print(f"Error classifying {doc_path}: {e}")
        else:
            print(f"File not found: {doc_path}")
    
    print("\n" + "="*40)
    print("TESTING WITH CUSTOM TEXT")
    print("="*40)
    
    # Test with custom text samples
    test_texts = [
        ("Critical system failure detected! Immediate action required.", "HIGH"),
        ("Weekly team meeting scheduled for next Tuesday at 2 PM.", "MEDIUM"),
        ("General company newsletter with routine updates.", "LOW")
    ]
    
    for i, (text, expected) in enumerate(test_texts):
        temp_file = f"temp_test_{i}.txt"
        try:
            # Create temporary file
            with open(temp_file, 'w', encoding='utf-8') as f:
                f.write(text)
            
            # Classify
            priority, confidence = classifier.classify_document(temp_file)
            status = "✓" if priority == expected else "✗"
            
            print(f"\nTest {i+1} {status}:")
            print(f"  Text: {text}")
            print(f"  Expected: {expected}, Got: {priority} (confidence: {confidence:.2f})")
            
        except Exception as e:
            print(f"Error in test {i+1}: {e}")
            
        finally:
            # Clean up
            if os.path.exists(temp_file):
                os.remove(temp_file)
    
    print("\n" + "="*60)
    print("TESTING COMPLETED")
    print("="*60)

if __name__ == "__main__":
    test_classifier()