from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import os
import shutil
from pathlib import Path
from invoice_extractor import InvoiceExtractorML

# Create FastAPI app
app = FastAPI(title="Invoice Extractor API")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Create upload directory
UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

# Initialize extractor
extractor = InvoiceExtractorML()


@app.get("/")
async def root():
    return {"message": "Invoice Extractor API is running"}


@app.post("/api/extract-invoice")
async def extract_invoice(file: UploadFile = File(...)):
    """
    Extract data from uploaded invoice
    """
    try:
        # Validate file type
        allowed_types = ["application/pdf", "image/png", "image/jpeg", "image/jpg"]
        if file.content_type not in allowed_types:
            raise HTTPException(
                status_code=400,
                detail="Invalid file type. Please upload PDF or image (PNG, JPG, JPEG)"
            )
        
        # Save uploaded file
        file_path = UPLOAD_DIR / file.filename
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Process invoice
        invoice_data = extractor.process_invoice(str(file_path))
        
        # Convert to dictionary
        result = extractor.to_dict(invoice_data)
        
        # Clean up uploaded file
        os.remove(file_path)
        
        return JSONResponse(content=result)
        
    except Exception as e:
        # Clean up on error
        if file_path.exists():
            os.remove(file_path)
        
        raise HTTPException(
            status_code=500,
            detail=f"Error processing invoice: {str(e)}"
        )


@app.get("/health")
async def health_check():
    return {"status": "healthy"}


if __name__ == "__main__":
    import uvicorn
    print("Starting Invoice Extractor API...")
    print("API will be available at: http://localhost:8000")
    print("API Documentation: http://localhost:8000/docs")
    uvicorn.run(app, host="0.0.0.0", port=8000)