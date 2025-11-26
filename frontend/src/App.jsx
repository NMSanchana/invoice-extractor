import React, { useState } from 'react';
import { Upload, FileText, Download, X, AlertCircle, Loader } from 'lucide-react';
import './App.css';

function App() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [extractedData, setExtractedData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const handleFileUpload = async (e) => {
    const uploadedFile = e.target.files[0];
    if (!uploadedFile) return;

    const validTypes = ['application/pdf', 'image/png', 'image/jpeg', 'image/jpg'];
    if (!validTypes.includes(uploadedFile.type)) {
      setError('Please upload a valid PDF or image file (PNG, JPG, JPEG)');
      return;
    }

    setFile(uploadedFile);
    setError(null);
    setExtractedData(null);

    // Create preview for images
    if (uploadedFile.type.startsWith('image/')) {
      const reader = new FileReader();
      reader.onload = (e) => setPreview(e.target.result);
      reader.readAsDataURL(uploadedFile);
    } else {
      setPreview(null);
    }

    // Process invoice
    await processInvoice(uploadedFile);
  };

  const processInvoice = async (file) => {
    setLoading(true);
    setError(null);

    try {
      const formData = new FormData();
      formData.append('file', file);

      const response = await fetch('http://localhost:8000/api/extract-invoice', {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) {
        throw new Error('Failed to process invoice');
      }

      const data = await response.json();
      setExtractedData(data);
    } catch (err) {
      setError('Failed to process invoice. Make sure the backend server is running.');
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  const downloadJSON = () => {
    if (!extractedData) return;
    
    const dataStr = JSON.stringify(extractedData, null, 2);
    const dataBlob = new Blob([dataStr], { type: 'application/json' });
    const url = URL.createObjectURL(dataBlob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `invoice_${extractedData.invoice_number || 'data'}.json`;
    link.click();
    URL.revokeObjectURL(url);
  };

  const downloadCSV = () => {
    if (!extractedData) return;
    
    let csv = 'Field,Value\n';
    csv += `Invoice Number,${extractedData.invoice_number || ''}\n`;
    csv += `Invoice Date,${extractedData.invoice_date || ''}\n`;
    csv += `Due Date,${extractedData.due_date || ''}\n`;
    csv += `Payment Terms,${extractedData.payment_terms || ''}\n`;
    csv += `Supplier Name,${extractedData.supplier?.name || ''}\n`;
    csv += `Customer Name,${extractedData.customer?.name || ''}\n`;
    csv += `Subtotal,${extractedData.subtotal || ''}\n`;
    csv += `Tax Amount,${extractedData.tax_amount || ''}\n`;
    csv += `Total Amount,${extractedData.total_amount || ''}\n`;
    
    const blob = new Blob([csv], { type: 'text/csv' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `invoice_${extractedData.invoice_number || 'data'}.csv`;
    link.click();
    URL.revokeObjectURL(url);
  };

  const reset = () => {
    setFile(null);
    setPreview(null);
    setExtractedData(null);
    setError(null);
  };

  return (
    <div className="app">
      <div className="container">
        <div className="card">
          {/* Header */}
          <div className="header">
            <div className="header-content">
              <FileText className="header-icon" />
              <div>
                <h1 className="header-title">AI Invoice Extractor</h1>
                <p className="header-subtitle">Powered by Machine Learning & OCR</p>
              </div>
            </div>
          </div>

          <div className="content">
            {/* Upload Section */}
            {!file && (
              <div className="upload-area">
                <input
                  type="file"
                  id="fileInput"
                  className="file-input"
                  accept=".pdf,.png,.jpg,.jpeg"
                  onChange={handleFileUpload}
                />
                <label htmlFor="fileInput" className="upload-label">
                  <Upload className="upload-icon" />
                  <h3 className="upload-title">Upload Invoice</h3>
                  <p className="upload-text">Drag and drop or click to select</p>
                  <p className="upload-subtext">Supports PDF, PNG, JPG, JPEG</p>
                </label>
              </div>
            )}

            {/* Error Message */}
            {error && (
              <div className="error-message">
                <AlertCircle className="error-icon" />
                <p>{error}</p>
              </div>
            )}

            {/* Loading State */}
            {loading && (
              <div className="loading-state">
                <Loader className="loading-icon" />
                <h3 className="loading-title">Processing Invoice...</h3>
                <p className="loading-text">Applying OCR and ML extraction algorithms</p>
              </div>
            )}

            {/* Results Section */}
            {file && !loading && (
              <div className="results-container">
                {/* Preview Panel */}
                <div className="preview-panel">
                  <div className="panel-header">
                    <h3 className="panel-title">Invoice Preview</h3>
                    <button onClick={reset} className="clear-button">
                      <X className="button-icon" />
                      Clear
                    </button>
                  </div>
                  
                  {preview && (
                    <div className="preview-image-container">
                      <img src={preview} alt="Invoice preview" className="preview-image" />
                    </div>
                  )}
                  
                  {!preview && (
                    <div className="no-preview">
                      <FileText className="no-preview-icon" />
                      <p className="no-preview-text">PDF Preview Not Available</p>
                      <p className="no-preview-subtext">{file.name}</p>
                    </div>
                  )}
                </div>

                {/* Extracted Data Panel */}
                {extractedData && (
                  <div className="data-panel">
                    <div className="panel-header">
                      <h3 className="panel-title">Extracted Data</h3>
                      <div className="download-buttons">
                        <button onClick={downloadJSON} className="download-button json">
                          <Download className="button-icon" />
                          JSON
                        </button>
                        <button onClick={downloadCSV} className="download-button csv">
                          <Download className="button-icon" />
                          CSV
                        </button>
                      </div>
                    </div>

                    {/* Confidence Score */}
                    <div className="confidence-score">
                      <div className="confidence-header">
                        <span className="confidence-label">Extraction Confidence</span>
                        <span className="confidence-value">
                          {extractedData.confidence_scores?.overall || 0}%
                        </span>
                      </div>
                      <div className="confidence-bar-bg">
                        <div
                          className="confidence-bar"
                          style={{ width: `${extractedData.confidence_scores?.overall || 0}%` }}
                        />
                      </div>
                    </div>

                    {/* Warnings */}
                    {extractedData.warnings && extractedData.warnings.length > 0 && (
                      <div className="warnings">
                        <h4 className="warnings-title">
                          <AlertCircle className="warning-icon" />
                          Warnings
                        </h4>
                        {extractedData.warnings.map((warning, idx) => (
                          <p key={idx} className="warning-text">
                            {warning.field}: {warning.message}
                          </p>
                        ))}
                      </div>
                    )}

                    <div className="data-container">
                      {/* Invoice Details */}
                      <div className="data-section">
                        <h4 className="section-title">Invoice Details</h4>
                        <div className="data-rows">
                          <DataRow label="Invoice Number" value={extractedData.invoice_number} />
                          <DataRow label="Invoice Date" value={extractedData.invoice_date} />
                          <DataRow label="Due Date" value={extractedData.due_date} />
                          <DataRow label="Payment Terms" value={extractedData.payment_terms} />
                        </div>
                      </div>

                      {/* Supplier Info */}
                      {extractedData.supplier && (
                        <div className="data-section">
                          <h4 className="section-title">Supplier Information</h4>
                          <div className="data-rows">
                            <DataRow label="Name" value={extractedData.supplier.name} />
                            <DataRow label="Address" value={extractedData.supplier.address?.full_address} />
                            <DataRow label="Phone" value={extractedData.supplier.phone} />
                            <DataRow label="Email" value={extractedData.supplier.email} />
                          </div>
                        </div>
                      )}

                      {/* Customer Info */}
                      {extractedData.customer && (
                        <div className="data-section">
                          <h4 className="section-title">Customer Information</h4>
                          <div className="data-rows">
                            <DataRow label="Name" value={extractedData.customer.name} />
                            <DataRow label="Address" value={extractedData.customer.address?.full_address} />
                            <DataRow label="Phone" value={extractedData.customer.phone} />
                            <DataRow label="Email" value={extractedData.customer.email} />
                          </div>
                        </div>
                      )}

                      {/* Line Items */}
                      {extractedData.items && extractedData.items.length > 0 && (
                        <div className="data-section">
                          <h4 className="section-title">Line Items</h4>
                          <div className="items-list">
                            {extractedData.items.map((item, idx) => (
                              <div key={idx} className="item-card">
                                <p className="item-description">{item.description}</p>
                                <div className="item-details">
                                  <span>Qty: {item.quantity} × ${item.unit_price?.toFixed(2)}</span>
                                  <span className="item-total">${item.total?.toFixed(2)}</span>
                                </div>
                              </div>
                            ))}
                          </div>
                        </div>
                      )}

                      {/* Totals */}
                      <div className="data-section totals-section">
                        <div className="data-rows">
                          <DataRow label="Subtotal" value={`$${extractedData.subtotal?.toFixed(2) || '0.00'}`} />
                          <DataRow 
                            label={`Tax ${extractedData.tax_rate ? `(${extractedData.tax_rate}%)` : ''}`} 
                            value={`$${extractedData.tax_amount?.toFixed(2) || '0.00'}`} 
                          />
                          {extractedData.discount > 0 && (
                            <DataRow 
                              label="Discount" 
                              value={`-$${extractedData.discount?.toFixed(2)}`}
                              className="discount-row"
                            />
                          )}
                          <DataRow 
                            label="Total Amount Due" 
                            value={`$${extractedData.total_amount?.toFixed(2) || '0.00'}`}
                            className="total-row"
                          />
                        </div>
                      </div>

                      {/* Notes */}
                      {extractedData.notes && (
                        <div className="data-section">
                          <h4 className="section-title">Notes</h4>
                          <p className="notes-text">{extractedData.notes}</p>
                        </div>
                      )}
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}

const DataRow = ({ label, value, className = '' }) => (
  <div className={`data-row ${className}`}>
    <span className="data-label">{label}:</span>
    <span className="data-value">{value || 'N/A'}</span>
  </div>
);

export default App;