import os
import logging
import tempfile
import httpx
from urllib.parse import urlparse
from typing import Optional, Union
from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, UploadFile, File, HTTPException, Form, Request, status
from google.cloud import storage, pubsub_v1
import uuid
import json
import base64

# Ensure these are correctly imported from your project structure
from app.utils import extract_text_from_file
from app.parser import parse_resume_with_llm, parse_job_description_with_llm, match_resume_to_job_description
from app.schemas import ResumeMatchResponse, JobDescription, Resume

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Debugging environment variable checks (useful for deployment)
logger.info(f"DEBUG ENV CHECK (main.py): POPPLER_PATH = {os.getenv('POPPLER_PATH')}")
logger.info(f"DEBUG ENV CHECK (main.py): TESSERACT_CMD = {os.getenv('TESSERACT_CMD')}")
logger.info(f"DEBUG ENV CHECK (main.py): GCP_PROJECT_ID = {os.getenv('GCP_PROJECT_ID')}")
logger.info(f"DEBUG ENV CHECK (main.py): GOOGLE_APPLICATION_CREDENTIALS set? {'Yes' if os.getenv('GOOGLE_APPLICATION_CREDENTIALS') else 'No'}")

app = FastAPI(
    title="AI Resume Parser & Job Matcher",
    description="API for parsing resumes (PDF, DOCX, DOC, JPEG, PNG, TIFF from upload/URL) and matching them against job descriptions. Supports direct calls and GCS/Pub/Sub webhooks.",
    version="1.0.0"
)

# Initialize Google Cloud clients globally for efficiency
gcs_client = None
pubsub_publisher = None
GCP_PROJECT_ID = os.getenv("GCP_PROJECT_ID")
GCS_BUCKET_NAME = os.getenv("GCS_BUCKET_NAME")
PUBSUB_TOPIC_ID = os.getenv("PUBSUB_TOPIC_ID", "resume-parsing-topic")

try:
    if GCP_PROJECT_ID:
        gcs_client = storage.Client(project=GCP_PROJECT_ID)
        logger.info("Google Cloud Storage client initialized successfully for project %s.", GCP_PROJECT_ID)
        
        pubsub_publisher = pubsub_v1.PublisherClient()
        # Construct topic path using the project ID and topic ID
        pubsub_topic_path = pubsub_publisher.topic_path(GCP_PROJECT_ID, PUBSUB_TOPIC_ID)
        logger.info("Google Cloud Pub/Sub publisher initialized for topic: %s", pubsub_topic_path)
    else:
        logger.warning("GCP_PROJECT_ID environment variable not set. GCS/Pub/Sub clients will not be fully initialized.")

except Exception as e:
    logger.warning(f"Could not initialize GCS or Pub/Sub client: {e}. Some functionalities may be limited.", exc_info=True)


@app.post("/process_resume_and_match", response_model=ResumeMatchResponse, summary="Process Resume (Upload or URL) and Match against Job Description")
async def process_resume_and_match_endpoint(
    job_description_text: str = Form(..., description="The full text content of the job description."),
    resume_file: Optional[UploadFile] = File(None, description="Upload a PDF, DOCX, DOC, JPEG, PNG, or TIFF resume file."),
    resume_url: Optional[str] = Form(None, description="Provide a public HTTP/S or GCS URL to a PDF, DOCX, DOC, JPEG, PNG, or TIFF resume."),
    date_of_birth: Optional[str] = Form(None, description="Candidate's Date of Birth in YYYY-MM-DD format (optional, overrides resume extraction)."), # NEW DOB FIELD
    return_parsed_resume: bool = Form(True, description="Set to false to omit the full parsed resume from the response.")
):
    """
    This endpoint handles direct API calls where both the resume and job description
    are provided in the request body (either via file upload or URL).
    """
    if not resume_file and not resume_url:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Either 'resume_file' or 'resume_url' must be provided.")
    if resume_file and resume_url:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Provide either 'resume_file' or 'resume_url', not both.")

    logger.info("Received direct API request for resume processing and job matching.")
    
    # Parse the job description first (this part is synchronous and immediate)
    try:
        parsed_jd = parse_job_description_with_llm(job_description_text)
    except Exception as e:
        logger.error(f"Failed to parse job description: {e}", exc_info=True)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Failed to parse job description: {str(e)}")

    resume_text = None
    temp_resume_file_path = None 

    try:
        # Handle file upload
        if resume_file:
            logger.info(f"Processing uploaded resume file: {resume_file.filename}")
            file_extension = os.path.splitext(resume_file.filename)[1].lower()
            supported_extensions = [".pdf", ".docx", ".doc", ".jpeg", ".jpg", ".png", ".tiff", ".bmp"]
            if file_extension not in supported_extensions:
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Unsupported file type: {file_extension}. Only {', '.join(supported_extensions)} are supported.")
            
            with tempfile.NamedTemporaryFile(delete=False, suffix=file_extension) as temp_file:
                temp_file.write(await resume_file.read())
            temp_resume_file_path = temp_file.name
            
            resume_text = extract_text_from_file(file_path=temp_resume_file_path, file_type=file_extension)

        # Handle resume URL (HTTP/S or GCS)
        elif resume_url:
            parsed_url = urlparse(resume_url.strip())
            file_extension = os.path.splitext(parsed_url.path)[1].lower()
            supported_extensions = [".pdf", ".docx", ".doc", ".jpeg", ".jpg", ".png", ".tiff", ".bmp"]
            if file_extension not in supported_extensions and parsed_url.scheme != 'gs': # GCS URLs might not have clear extension from path
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Unsupported file type from URL: {file_extension}. Only {', '.join(supported_extensions)} are supported, or a GCS URL.")
            
            with tempfile.NamedTemporaryFile(delete=False, suffix=file_extension or '.tmp') as temp_file:
                temp_resume_file_path = temp_file.name

            if parsed_url.scheme == "gs":
                if not gcs_client:
                    raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="GCS client not available. Check logs for initialization errors.")
                try:
                    bucket = gcs_client.bucket(parsed_url.netloc)
                    blob = bucket.blob(parsed_url.path.lstrip('/'))
                    blob.download_to_filename(temp_resume_file_path)
                    logger.info("Downloaded resume from GCS URI: %s", resume_url)
                except Exception as e:
                    logger.error(f"Failed to download resume from GCS: {e}", exc_info=True)
                    raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Failed to download resume from GCS: {str(e)}")

            elif parsed_url.scheme in ["http", "https"]:
                try:
                    async with httpx.AsyncClient() as client:
                        response = await client.get(resume_url, follow_redirects=True, timeout=30.0)
                        response.raise_for_status()
                    with open(temp_resume_file_path, "wb") as f:
                        f.write(response.content)
                    logger.info("Downloaded resume from URL: %s", resume_url)
                except httpx.RequestError as e:
                    logger.error(f"Failed to download resume from URL: {e}", exc_info=True)
                    raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Failed to download resume from URL: {str(e)}")
                except httpx.HTTPStatusError as e:
                    logger.error(f"HTTP error downloading resume from URL {resume_url}: {e.response.status_code} - {e.response.text}", exc_info=True)
                    raise HTTPException(status_code=e.response.status_code, detail=f"HTTP error downloading resume: {e.response.status_code} - {e.response.text}")
                except Exception as e:
                    logger.error(f"An unexpected error occurred during resume URL download: {e}", exc_info=True)
                    raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"An unexpected error occurred during resume URL download: {str(e)}")

            else:
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Unsupported resume URL scheme. Only 'http', 'https', or 'gs' URLs are supported.")
            
            resume_text = extract_text_from_file(file_path=temp_resume_file_path, file_type=file_extension)

        # Specific check for insufficient text (custom error message)
        if not resume_text or len(resume_text) < 50:
            logger.warning("No substantial text was extracted from the resume (length < 50).")
            raise ValueError("invalid cv please upload correct cv") # This message will be shown to the user

        # Pass the explicit_dob to the resume parsing function
        parsed_resume = parse_resume_with_llm(resume_text, explicit_dob=date_of_birth)

    except HTTPException: 
        raise # Re-raise FastAPI HTTPExceptions directly
    except ValueError as e: # Catch the specific ValueError for insufficient text
        logger.error(f"Resume text validation failed: {e}", exc_info=True)
        # Directly set the detail message to the desired string
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)) # Use str(e) to get the custom message
    except Exception as e:
        logger.error(f"Failed to process resume for matching: {e}", exc_info=True)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Failed to process resume for matching: {str(e)}")
    finally:
        if temp_resume_file_path and os.path.exists(temp_resume_file_path):
            try:
                os.remove(temp_resume_file_path)
                logger.info("Cleaned up temporary resume file: %s", temp_resume_file_path)
            except Exception as e:
                logger.warning("Failed to clean up temporary resume file %s: %s", temp_resume_file_path, str(e))

    # Perform the final matching
    logger.info("Performing resume-job description matching...")
    try:
        match_result = match_resume_to_job_description(parsed_resume, parsed_jd)
    except Exception as e:
        logger.error(f"Failed to perform matching: {e}", exc_info=True)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Failed to perform matching: {str(e)}")

    logger.info("Matching complete. Returning result.")
    
    response_data = {
        "match": match_result.match,
        "reason": match_result.reason,
    }
    if return_parsed_resume:
        response_data["parsed_resume"] = parsed_resume.model_dump()

    return ResumeMatchResponse(**response_data)


@app.post("/submit_resume_for_async_processing", status_code=status.HTTP_202_ACCEPTED, 
          summary="Submit Resume GCS URI and Job Description for Asynchronous Processing via Pub/Sub")
async def submit_resume_for_async_processing(
    resume_gcs_uri: str = Form(..., description="Provide the GCS URI (gs://bucket-name/path/to/resume.pdf) of the resume."),
    job_description_text: str = Form(..., description="The full text content of the job description."),
    userid: str = Form(..., description="The ID of the user submitting the resume."),
    jobid: str = Form(..., description="The ID of the job associated with this resume.")
):
    """
    This endpoint allows you to provide a GCS URI of a resume file and a job description, user ID, and job ID.
    A message will be published to Pub/Sub to trigger asynchronous parsing and matching.
    """
    if not resume_gcs_uri:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="'resume_gcs_uri' must be provided.")

    # Ensure Pub/Sub publisher is initialized
    if not pubsub_publisher or not GCP_PROJECT_ID:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Pub/Sub client or project ID not initialized. Check server logs.")

    parsed_uri = urlparse(resume_gcs_uri)
    if parsed_uri.scheme != "gs":
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid GCS URI scheme. Must start with 'gs://'.")
    
    file_extension = os.path.splitext(parsed_uri.path)[1].lower()
    supported_extensions = [".pdf", ".docx", ".doc", ".jpeg", ".jpg", ".png", ".tiff", ".bmp"]
    if file_extension not in supported_extensions:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Unsupported file type from GCS URI: {file_extension}. Only {', '.join(supported_extensions)} are supported.")

    processing_event_id = str(uuid.uuid4()) 
    logger.info(f"Received request for async processing of GCS URI: {resume_gcs_uri}")

    # Prepare Pub/Sub message payload with all required fields
    message_data = {
        "processing_event_id": processing_event_id,
        "gcs_uri": resume_gcs_uri,
        "job_description": job_description_text,
        "file_type": file_extension,
        "userid": userid,
        "jobid": jobid
    }
    message_json = json.dumps(message_data)
    message_bytes = message_json.encode("utf-8")

    try:
        # Check if pubsub_topic_path exists, if not, try to initialize it again (fallback)
        if not 'pubsub_topic_path' in locals() and not hasattr(pubsub_publisher, 'topic_path'):
             pubsub_topic_path = pubsub_publisher.topic_path(GCP_PROJECT_ID, PUBSUB_TOPIC_ID)

        future = pubsub_publisher.publish(pubsub_topic_path, data=message_bytes)
        message_id = future.result()
        logger.info(f"Published Pub/Sub message ID: {message_id} for processing_event_id: {processing_event_id}")
    except Exception as e:
        logger.error(f"Failed to publish Pub/Sub message: {e}", exc_info=True)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Failed to publish Pub/Sub message: {e}")

    return {"message": "Resume GCS URI submitted for asynchronous processing.", "processing_event_id": processing_event_id}


@app.post("/gcs_pubsub_webhook", summary="Process GCS Events via Pub/Sub for Resume Parsing and Matching (Webhook)")
async def gcs_pubsub_webhook(request: Request):
    """
    This endpoint is designed to receive Pub/Sub push messages, now expecting a payload
    containing 'gcs_uri', 'job_description', 'userid', and 'jobid' from the /submit_resume_for_async_processing endpoint.
    """
    logger.info("Received Pub/Sub webhook request.")
    body = await request.json()
    
    temp_resume_file_path = None 

    try:
        # Handle Pub/Sub health checks or empty messages gracefully
        if "message" not in body or "data" not in body["message"] or not body["message"]["data"]:
            logger.info("Received Pub/Sub message without expected 'data' payload. Likely a health check or empty message.")
            return {"status": "acknowledged", "message": "No data payload, acknowledged as health check."}

        encoded_data = body["message"]["data"]
        decoded_data = base64.b64decode(encoded_data).decode("utf-8")
        
        custom_pubsub_payload = json.loads(decoded_data)
        
        # Extract all expected fields from the custom payload
        gcs_uri = custom_pubsub_payload.get("gcs_uri")
        job_description_text = custom_pubsub_payload.get("job_description")
        file_extension = custom_pubsub_payload.get("file_type") 
        userid = custom_pubsub_payload.get("userid")
        jobid = custom_pubsub_payload.get("jobid")
        processing_event_id = custom_pubsub_payload.get("processing_event_id")
        # No explicit DOB from webhook payload yet, as it's from file processing.
        # If you were to pass explicit DOB via Pub/Sub, you'd add it here.


        # Validate that all critical fields are present
        if not gcs_uri or not job_description_text or not file_extension or not userid or not jobid:
            raise ValueError("Missing 'gcs_uri', 'job_description', 'file_type', 'userid', or 'jobid' in custom Pub/Sub event data.")

        logger.info(f"Pub/Sub Event received for Processing ID: {processing_event_id}, User: {userid}, Job: {jobid}, GCS_URI='{gcs_uri}'")

        parsed_url = urlparse(gcs_uri.strip())
        if parsed_url.scheme != "gs":
            raise ValueError(f"Unsupported GCS URI scheme: {parsed_url.scheme}. Expected 'gs'.")

        parsed_jd = parse_job_description_with_llm(job_description_text)

        supported_extensions = [".pdf", ".docx", ".doc", ".jpeg", ".jpg", ".png", ".tiff", ".bmp"]
        if file_extension not in supported_extensions:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Unsupported file type from GCS: {file_extension}. Only {', '.join(supported_extensions)} are supported.")

        with tempfile.NamedTemporaryFile(delete=False, suffix=file_extension or '.tmp') as temp_file:
            temp_resume_file_path = temp_file.name

        if not gcs_client:
            raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="GCS client not available for webhook. Check logs for initialization errors.")
        try:
            bucket_name = parsed_url.netloc
            object_name = parsed_url.path.lstrip('/')
            bucket = gcs_client.bucket(bucket_name)
            blob = bucket.blob(object_name)
            blob.download_to_filename(temp_resume_file_path)
            logger.info("Downloaded resume from GCS URI for webhook: %s", gcs_uri)
        except Exception as e:
            logger.error(f"Failed to download resume from GCS for webhook: {e}", exc_info=True)
            raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Failed to download resume from GCS for webhook: {str(e)}")
        
        resume_text = extract_text_from_file(file_path=temp_resume_file_path, file_type=file_extension)

        # Specific check for insufficient text (custom error message for user)
        if not resume_text or len(resume_text) < 50:
            logger.warning("No substantial text was extracted from the resume (length < 50).")
            raise ValueError("invalid cv please upload correct cv") # This message will be shown to the user

        # For webhook, DOB is always extracted by LLM from resume text (no explicit override)
        parsed_resume = parse_resume_with_llm(resume_text)

        logger.info("Performing resume-job description matching for webhook...")
        match_result = match_resume_to_job_description(parsed_resume, parsed_jd)

        logger.info("Matching complete for webhook. Returning result.")
        
        response_data = {
            "match": match_result.match,
            "reason": match_result.reason,
            "parsed_resume": parsed_resume.model_dump() if parsed_resume else None,
            "userid": userid,
            "jobid": jobid,
            "processing_event_id": processing_event_id
        }
        return {"status": "success", "message": "Resume processed and matched.", "match_result": response_data}
        
    except json.JSONDecodeError as e:
        logger.error(f"JSON decode error in Pub/Sub webhook: {e}. Body: {body}", exc_info=True)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Invalid JSON payload: {str(e)}")
    except KeyError as e:
        logger.error(f"Missing key in Pub/Sub webhook payload: {e}. Body: {body}", exc_info=True)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Missing expected key in Pub/Sub message: {e}")
    except ValueError as e: # Catch the specific ValueError for insufficient text
        logger.error(f"Resume text validation failed in webhook: {e}", exc_info=True)
        # Directly set the detail message to the desired string
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)) # Use str(e) to get the custom message
    except HTTPException:
        raise # Re-raise FastAPI HTTPExceptions directly
    except Exception as e:
        logger.error(f"An unexpected error occurred in Pub/Sub webhook: {e}", exc_info=True)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"An unexpected server error occurred: {str(e)}")
    finally:
        if temp_resume_file_path and os.path.exists(temp_resume_file_path):
            try:
                os.remove(temp_resume_file_path)
                logger.info("Cleaned up temporary resume file for webhook: %s", temp_resume_file_path)
            except Exception as e:
                logger.warning("Failed to clean up temporary resume file for webhook %s: %s", temp_resume_file_path, str(e))
