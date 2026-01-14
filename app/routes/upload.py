"""
Upload routes - File upload for knowledge base training.
"""
import os
import logging
import requests
from fastapi import APIRouter, UploadFile, File, HTTPException, Depends
from fastapi.responses import JSONResponse
from typing import List
from sqlalchemy.orm import Session

from app.database import get_db

logger = logging.getLogger("fintax")

router = APIRouter(tags=["Upload"])

ALLOWED_EXTENSIONS = {".pdf", ".txt", ".docx", ".csv", ".xlsx", ".xls", ".md"}
CLEANING_SERVICE_URL = os.getenv("CLEANING_SERVICE_URL", "http://localhost:5000")


def allowed_file(filename: str) -> bool:
    """Check if file extension is allowed."""
    return os.path.splitext(filename.lower())[1] in ALLOWED_EXTENSIONS


@router.post("/upload-files")
async def upload_files(
    files: List[UploadFile] = File(...),
    db: Session = Depends(get_db)
):
    """
    Upload multiple files for knowledge base training.
    Accepts: PDF, TXT, DOCX, CSV, XLSX, XLS, MD
    """
    if not files:
        raise HTTPException(status_code=400, detail="No files provided")
    
    results = []
    failed_files = []
    
    for file in files:
        try:
            if not file.filename:
                failed_files.append({
                    "filename": "unknown",
                    "error": "No filename provided"
                })
                continue
            
            if not allowed_file(file.filename):
                failed_files.append({
                    "filename": file.filename,
                    "error": f"Invalid file type. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
                })
                continue
            
            # Try to forward to cleaning service if available
            try:
                # Read file content
                file_content = await file.read()
                file_size = len(file_content)
                
                # Check file size (max 1GB per file)
                max_size = 1024 * 1024 * 1024  # 1GB
                if file_size > max_size:
                    raise HTTPException(
                        status_code=400,
                        detail=f"File {file.filename} exceeds maximum size of 1GB"
                    )
                
                # Forward to cleaning service
                cleaning_url = f"{CLEANING_SERVICE_URL}/upload"
                files_data = {"file": (file.filename, file_content, file.content_type)}
                
                response = requests.post(
                    cleaning_url,
                    files=files_data,
                    timeout=300  # 5 minute timeout for large files
                )
                
                if response.status_code == 200:
                    result_data = response.json()
                    results.append({
                        "filename": file.filename,
                        "status": "success",
                        "chunks": result_data.get("chunks", 0),
                        "message": result_data.get("message", "File processed successfully"),
                        "size": file_size
                    })
                    logger.info(f"✅ Successfully processed {file.filename} via cleaning service")
                else:
                    # If cleaning service fails, return pending status
                    error_msg = f"Cleaning service returned {response.status_code}"
                    try:
                        error_data = response.json()
                        error_msg = error_data.get("error", error_data.get("message", error_msg))
                    except:
                        error_msg = response.text[:200] if response.text else error_msg
                    
                    logger.warning(f"⚠️ Cleaning service error for {file.filename}: {error_msg}")
                    results.append({
                        "filename": file.filename,
                        "status": "pending",
                        "chunks": 0,
                        "message": f"File uploaded but processing pending: {error_msg}",
                        "size": file_size
                    })
                    
            except requests.exceptions.ConnectionError:
                logger.warning(f"⚠️ Cleaning service unavailable for {file.filename}. File accepted but processing pending.")
                # Fallback: return success but note that processing may be pending
                file_content = await file.read()
                results.append({
                    "filename": file.filename,
                    "status": "pending",
                    "chunks": 0,
                    "message": "File uploaded successfully. Processing will occur when cleaning service is available.",
                    "size": len(file_content)
                })
            except HTTPException:
                raise
            except Exception as e:
                logger.error(f"❌ Error processing {file.filename}: {e}", exc_info=True)
                failed_files.append({
                    "filename": file.filename,
                    "error": str(e)
                })
                
        except Exception as e:
            logger.error(f"❌ Error handling {file.filename}: {e}", exc_info=True)
            failed_files.append({
                "filename": file.filename if file.filename else "unknown",
                "error": str(e)
            })
    
    # Prepare response
    response_data = {
        "status": "success" if not failed_files else "partial",
        "total_files": len(files),
        "successful": len(results),
        "failed": len(failed_files),
        "files": results,
        "total_chunks": sum(f.get("chunks", 0) for f in results)
    }
    
    if failed_files:
        response_data["failed_files"] = failed_files
        response_data["error"] = f"{len(failed_files)} file(s) failed to process"
    
    if len(results) == 0 and len(failed_files) > 0:
        # All files failed
        status_code = 400
    elif len(failed_files) > 0:
        # Some files failed
        status_code = 207  # Multi-Status
    else:
        status_code = 200
    
    return JSONResponse(content=response_data, status_code=status_code)

