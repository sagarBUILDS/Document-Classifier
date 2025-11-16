# Document Priority Classifier with Machine Learning

A Flask web application that classifies uploaded documents into priority levels (High, Medium, Low) using machine learning models trained on sensor telemetry data and keyword-based fallback classification.

## Features

- **ML-Powered Classification**: Uses Random Forest models trained on the synapse priority dataset
- **Intelligent Fallback**: Automatically falls back to keyword-based classification if ML models are unavailable
- **Multiple File Upload**: Upload multiple documents simultaneously
- **Web Interface**: User-friendly interface for uploading and viewing documents
- **REST API**: Complete API endpoints for programmatic access
- **File Format Support**: Supports TXT, PDF, DOC, DOCX, and RTF files
- **Real-time Stats**: Dashboard showing document statistics and priority distribution
- **Model Information**: API endpoints to check which classification method is being used

## Classification Methods

### 1. Machine Learning Classification (Primary)
- **Model Type**: Random Forest Classifier
- **Training Data**: 15,000 sensor telemetry records from synapse_priority_dataset.csv
- **Features**: 27 engineered features including sensor readings, event types, and time-based features
- **Accuracy**: 99.13% on test data
- **Priority Mapping**: 
  - HIGH: Priorities 8-10 from original dataset
  - MEDIUM: Priorities 5-7 from original dataset  
  - LOW: Priorities 1-4 from original dataset

### 2. Keyword-Based Classification (Fallback)
- **High Priority Keywords**: urgent, critical, emergency, contract, legal, etc.
- **Medium Priority Keywords**: meeting, review, project, budget, etc.
- **Low Priority Keywords**: newsletter, announcement, routine, general, etc.

## Architecture

```
┌─────────────────┐    ┌────────────────┐    ┌─────────────────┐
│   Flask App     │────│  ML Classifier │────│  Random Forest  │
│   (app.py)      │    │                │    │     Model       │
└─────────────────┘    └────────────────┘    └─────────────────┘
         │                       │                       │
         │                       │              ┌─────────────────┐
         │                       └──────────────│ Keyword-based   │
         │                                      │  Fallback       │
         │                                      └─────────────────┘
         │
┌─────────────────┐
│   Web Interface │
│   Templates     │
└─────────────────┘
```

## File Upload Limits

The application has been configured with generous upload limits to handle multiple files:

- **Maximum file size**: 20MB per individual file
- **Maximum files per upload**: 10 files simultaneously  
- **Total upload size limit**: 100MB per request
- **Supported formats**: TXT, PDF, DOC, DOCX, RTF

### Error Handling
- Files exceeding individual size limits are rejected with clear error messages
- Too many files result in a 400 error with explanation
- Total request size exceeding 100MB triggers a "Request Entity Too Large" error
- Frontend validation prevents most errors before upload

## Installation and Setup

1. **Clone or download the project**
   ```bash
   cd c:\Trackshift_Hack
   ```

2. **Activate the virtual environment**
   ```bash
   .venv\Scripts\activate.bat
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Train the ML model (optional - pre-trained model included)**
   ```bash
   python train_model.py
   ```

5. **Run the application**
   ```bash
   python app.py
   ```

6. **Access the application**
   Open your browser and go to: `http://localhost:5000`

## Training Your Own Model

The application includes a comprehensive ML training pipeline:

```bash
# Train models using the synapse dataset
python train_model.py
```

This will:
- Load and preprocess the synapse_priority_dataset.csv
- Train multiple ML models (Random Forest, Gradient Boosting, SVM)
- Perform hyperparameter optimization
- Save the best model to the `models/` directory
- Generate feature importance plots and performance metrics

### Training Output
- `models/priority_classifier.joblib` - Trained ML model
- `models/scaler.joblib` - Feature scaler
- `models/feature_info.joblib` - Feature metadata
- `models/feature_importance.png` - Feature importance plot
- `models/confusion_matrix.png` - Model performance visualization

## API Endpoints

### Upload Documents
```
POST /api/upload
Content-Type: multipart/form-data
Body: files[]=(file1), files[]=(file2), ...
```

### Get All Documents
```
GET /api/documents
```

### Get Document by ID
```
GET /api/documents/{document_id}
```

### Get Documents by Priority
```
GET /api/documents/priority/{HIGH|MEDIUM|LOW}
```

### Reclassify Document
```
POST /api/documents/{document_id}/reclassify
```

### Get Model Information
```
GET /api/model/info
```

### Get Statistics
```
GET /api/stats
```

## Classification Logic

The application uses keyword-based classification with the following criteria:

### High Priority Keywords
- urgent, critical, emergency, asap, immediate, deadline
- important, priority, crisis, escalation, alert, warning
- contract, legal, compliance, audit, security, breach
- confidential, sensitive, classified

### Medium Priority Keywords
- meeting, schedule, appointment, review, update, report
- proposal, project, plan, strategy, budget, invoice
- payment, order, request, application, form

### Low Priority Keywords
- newsletter, announcement, memo, notification, info
- general, routine, standard, regular, normal, fyi
- reference, archive, backup, template

## File Structure

```
c:\Trackshift_Hack\
├── app.py                      # Main Flask application
├── ml_document_classifier.py   # ML-powered classification logic
├── document_classifier.py      # Legacy keyword-based classifier
├── train_model.py              # ML model training pipeline
├── test_classifier.py          # Testing and validation script
├── requirements.txt            # Python dependencies
├── README.md                  # This file
├── synapse_priority_dataset.csv # Training dataset
├── templates/                  # HTML templates
│   ├── base.html
│   ├── index.html
│   └── documents.html
├── sample_documents/           # Example documents for testing
│   ├── urgent_contract.txt
│   ├── meeting_agenda.txt
│   └── newsletter.txt
├── uploads/                    # Uploaded files storage
├── data/                       # Application data storage
├── models/                     # Trained ML models
│   ├── priority_classifier.joblib
│   ├── scaler.joblib
│   ├── feature_info.joblib
│   ├── feature_importance.png
│   └── confusion_matrix.png
└── .venv/                     # Virtual environment
```

## Testing the System

### Test the Classifier
```bash
python test_classifier.py
```

This will test both ML and keyword-based classification with sample documents and provide detailed output about model performance.

### Test API Endpoints
```python
import requests

# Get model information
response = requests.get('http://localhost:5000/api/model/info')
print(response.json())

# Upload a file via API
files = {'files[]': open('sample_documents/urgent_contract.txt', 'rb')}
response = requests.post('http://localhost:5000/api/upload', files=files)
print(response.json())
```

### API Usage (Python)
```python
import requests

# Upload files
files = [
    ('files[]', open('document1.txt', 'rb')),
    ('files[]', open('document2.pdf', 'rb'))
]
response = requests.post('http://localhost:5000/api/upload', files=files)
print(response.json())

# Get all documents
response = requests.get('http://localhost:5000/api/documents')
documents = response.json()['documents']

# Get high priority documents only
response = requests.get('http://localhost:5000/api/documents/priority/HIGH')
high_priority_docs = response.json()['documents']
```

### API Usage (cURL)
```bash
# Upload files
curl -X POST -F "files[]=@document1.txt" -F "files[]=@document2.pdf" \
     http://localhost:5000/api/upload

# Get all documents
curl http://localhost:5000/api/documents

# Get statistics
curl http://localhost:5000/api/stats
```

## Development

### Adding New File Types
To support additional file types:
1. Update `ALLOWED_EXTENSIONS` in `app.py`
2. Add processing logic in `document_classifier.py`
3. Update the UI templates if needed

### Improving Classification
The current classifier uses keyword matching. To improve accuracy:
1. Integrate machine learning models (sklearn, transformers)
2. Add more sophisticated text preprocessing
3. Include document metadata analysis
4. Train on domain-specific data

### Production Deployment
For production use:
1. Change the secret key in `app.py`
2. Use a proper database instead of JSON file storage
3. Add user authentication and authorization
4. Configure proper file storage (AWS S3, etc.)
5. Use a production WSGI server (gunicorn)

## Troubleshooting

### Common Issues

1. **Import errors for PyPDF2 or python-docx**
   - Install optional dependencies: `pip install PyPDF2 python-docx`

2. **File upload fails**
   - Check file size (max 16MB)
   - Ensure file type is supported
   - Check disk space in uploads folder

3. **Classification not working**
   - Verify document has readable text content
   - Check if keywords exist in the document

### Logs and Debugging
- Enable debug mode in `app.py` (already enabled)
- Check console output for error messages
- Uploaded files are stored in `uploads/` directory
- Document metadata is stored in `data/documents.json`

## License

This project is created for educational and demonstration purposes.