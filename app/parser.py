import os
import json
import logging
import re
from typing import List, Optional

from langchain_google_vertexai import ChatVertexAI
from langchain_core.prompts import PromptTemplate
from langchain.chains import LLMChain 
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import ValidationError, BaseModel

from app.schemas import (
    Resume, Education, Experience,
    JobDescription, SimpleJobMatchResult,
    calculate_experience_years 
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

logger.info(f"DEBUG ENV CHECK (parser.py): GCP_PROJECT_ID = {os.getenv('GCP_PROJECT_ID')}")
logger.info(f"DEBUG ENV CHECK (parser.py): GCP_REGION = {os.getenv('GCP_REGION')}")

GCP_PROJECT_ID = os.getenv("GCP_PROJECT_ID")
GCP_REGION = os.getenv("GCP_REGION", "us-central1")

if not GCP_PROJECT_ID:
    logger.error("GCP_PROJECT_ID environment variable not found. Vertex AI operations will fail.")
    
llm = ChatVertexAI(
    model_name="gemini-1.5-flash-002",
    temperature=0,
    project=GCP_PROJECT_ID,
    location=GCP_REGION,
    max_output_tokens=2048
)

logger.info(f"Initialized Gemini model: {llm.model_name} in {GCP_REGION} for project {GCP_PROJECT_ID}")


EDUCATION_LEVELS = [
    "PhD",
    "Master's Degree",
    "Bachelor's Degree",
    "Associate Degree",
    "Pre-University Qualification", # e.g., A-Levels, Intermediate
    "High School Diploma",          # e.g., O-Levels, Matriculation
    "None"
]

EDUCATION_PRIORITY = {
    "PhD": 5,
    "Master's Degree": 4,
    "Bachelor's Degree": 3,
    "Associate Degree": 2,
    "Pre-University Qualification": 1,
    "High School Diploma": 0,
    "None": -1
}


resume_parser_output_parser = PydanticOutputParser(pydantic_object=Resume)

resume_parsing_prompt = PromptTemplate(
    input_variables=["resume_text"],
    partial_variables={"format_instructions": resume_parser_output_parser.get_format_instructions(), "education_levels": EDUCATION_LEVELS},
    template="""
You are a specialized resume parser assistant. Your only job is to extract specific information from resumes into a structured JSON format.

INSTRUCTIONS:
1. Carefully read the resume text below, which may may include OCR noise from scanned PDFs.
2. Extract ONLY the following fields:
    - `name` (full name of the person)
    - `email` (complete and exact, must be a valid email)
    - `phone` (in whatever format it appears)
    - `linkedin` (URL, e.g., 'https://linkedin.com/in/username')
    - `github` (URL, e.g., 'https://github.com/username')
    - `education` (a list of objects, each with `degree`, `institution`, `start_date`, `end_date`, and `gpa` if available. Include all levels like O-Levels, A-Levels, Intermediate, Matriculation if present. For `start_date` and `end_date` in education, format as 'YYYY-MM-DD' string (e.g., '2018-09-01'). If month/day are not clear, infer '01' (e.g., '2018' becomes '2018-01-01').)
    - `experience` (a list of objects, each with `job_title`, `company`, `start_date`, `end_date`, and `description` of responsibilities/achievements. For `start_date` and `end_date` in experience, format as 'YYYY-MM-DD' string (e.g., '2020-06-01'). If month/day are not clear, infer '01'. If the end date is ongoing, use 'Present'.)
    - `skills` (technical and professional abilities as a list of strings, e.g., ["Python", "Machine Learning", "FastAPI"])
    - `highest_qualification_level`: Based on the `education` section, identify the highest qualification level from this list: {education_levels}. If no education is found, use 'None'.

{format_instructions}

RESUME TEXT:
{resume_text}

IMPORTANT:
- Return ONLY a valid JSON object with no additional text, code fences (```), or comments.
- Ensure all fields listed in the schema are present in the JSON, even if empty (e.g., empty arrays `[]` for education/experience/skills, `null` for name/email/linkedin/github/phone).
- For LinkedIn and GitHub, only include valid URLs starting with '[https://linkedin.com/](https://linkedin.com/)' or '[https://github.com/](https://github.com/)'. If not found, set to null.
- Handle OCR noise (e.g., extra spaces, misread characters) by extracting the most likely correct values.
"""
)

resume_parsing_chain = LLMChain(llm=llm, prompt=resume_parsing_prompt)

# Modified to accept explicit_dob
def parse_resume_with_llm(text: str, explicit_dob: Optional[str] = None) -> Resume:
    response_text = ""
    try:
        response = resume_parsing_chain.invoke({"resume_text": text})
        response_text = response["text"] if isinstance(response, dict) and "text" in response else str(response)

        # Regex to extract JSON from potential markdown code fences
        match = re.search(r"```json\s*(.*?)\s*```", response_text, re.DOTALL)
        if match:
            response_text = match.group(1)
        response_text = response_text.strip()

        # Parse LLM output into a dictionary first
        llm_parsed_data = json.loads(response_text)

        # Remove 'date_of_birth' from LLM's parsed data if it exists,
        # as we are now relying on explicit_dob
        llm_parsed_data.pop('date_of_birth', None) 

        # If explicit_dob is provided, use it
        if explicit_dob:
            llm_parsed_data['date_of_birth'] = explicit_dob
            logger.info(f"Using explicit DOB input: {explicit_dob}")
        else:
            logger.info("No explicit DOB provided. Age calculation will rely on absence of DOB.")

        # Use the custom constructor from Resume model to calculate current_age
        structured_data = Resume.from_llm_output(**llm_parsed_data)
        
        # Ensure highest_qualification_level is a valid string from the predefined list
        if structured_data.highest_qualification_level not in EDUCATION_LEVELS:
            logger.warning(f"LLM returned an invalid qualification level: '{structured_data.highest_qualification_level}'. Setting to 'None'.")
            structured_data.highest_qualification_level = "None"
        
        # total_experience_years is calculated here
        structured_data.total_experience_years = calculate_experience_years(structured_data.experience)

        return structured_data

    except ValidationError as e:
        logger.error(f"Pydantic validation error parsing resume: {e}", exc_info=True)
        raise ValueError(f"Failed to parse resume due to schema mismatch: {str(e)}. Raw LLM output: {response_text[:500]}...")
    except json.JSONDecodeError as e:
        logger.error(f"JSON decode error parsing resume: {e}. Raw content: {response_text}", exc_info=True)
        raise ValueError(f"Failed to parse resume: Invalid JSON from LLM: {str(e)}. Raw LLM output: {response_text[:500]}...")
    except Exception as e:
        logger.error(f"An unexpected error occurred during resume parsing: {e}", exc_info=True)
        raise ValueError(f"Failed to parse resume: {str(e)}")


jd_parser_output_parser = PydanticOutputParser(pydantic_object=JobDescription)

jd_parsing_prompt = PromptTemplate(
    input_variables=["jd_text"],
    partial_variables={"format_instructions": jd_parser_output_parser.get_format_instructions(), "education_levels": EDUCATION_LEVELS},
    template="""
You are an expert job description parser. Your task is to extract key requirements and details from the provided job description text into a structured JSON format.

INSTRUCTIONS:
1. Carefully read the job description text below.
2. Extract ONLY the following fields:
    - `title` (job title)
    - `company` (company name)
    - `required_skills` (a list of specific technical and soft skills required)
    - `min_experience_years` (minimum required work experience in years as a number, e.g., 3.0, 5.5. If a range is given, use the lower bound. If not specified or implied, set to null.)
    - `required_education` (a list of required educational qualifications, e.g., ["Bachelor's Degree in Computer Science", "Master's Degree"])
    - `required_education_levels`: Based on the `required_education` section, identify the required qualification levels from this list: {education_levels}. If no education is required, use an empty list.
    - `min_age` (minimum age required for the candidate as an integer. Set to null if not specified.)
    - `max_age` (maximum age allowed for the candidate as an integer. Set to null if not specified.)

{format_instructions}

JOB DESCRIPTION TEXT:
{jd_text}

IMPORTANT:
- Return ONLY a valid JSON object with no additional text, code fences (```), or comments.
- Ensure all fields listed in the schema are present in the JSON, even if empty (e.g., empty arrays `[]` or `null` for optional fields).
- Ensure `min_experience_years`, `min_age`, and `max_age` are numbers (float/integer) or `null`.
"""
)

jd_parsing_chain = LLMChain(llm=llm, prompt=jd_parsing_prompt)

def parse_job_description_with_llm(text: str) -> JobDescription:
    response_text = ""
    try:
        response = jd_parsing_chain.invoke({"jd_text": text})
        response_text = response["text"] if isinstance(response, dict) and "text" in response else str(response)

        match = re.search(r"```json\s*(.*?)\s*```", response_text, re.DOTALL)
        if match:
            response_text = match.group(1)
        response_text = response_text.strip()

        structured_data = jd_parser_output_parser.parse(response_text)
        return structured_data

    except ValidationError as e:
        logger.error(f"Pydantic validation error parsing job description: {e}", exc_info=True)
        raise ValueError(f"Failed to parse job description due to schema mismatch: {str(e)}. Raw LLM output: {response_text[:500]}...")
    except json.JSONDecodeError as e:
        logger.error(f"JSON decode error parsing job description: {e}. Raw content: {response_text}", exc_info=True)
        raise ValueError(f"Failed to parse job description: Invalid JSON from LLM: {str(e)}. Raw LLM output: {response_text[:500]}...")
    except Exception as e:
        logger.error(f"An unexpected error occurred during job description parsing: {e}", exc_info=True)
        raise ValueError(f"Failed to parse job description: {str(e)}")


def match_resume_to_job_description(
    resume: Resume, job_description: JobDescription
) -> SimpleJobMatchResult:
    """
    Strictly checks if the resume meets the job description criteria based on
    experience, educational qualification hierarchy, and age.
    """
    reasons = []

    # --- Experience Matching ---
    experience_matched = False
    if job_description.min_experience_years is not None:
        if resume.total_experience_years is None or resume.total_experience_years < job_description.min_experience_years:
            reasons.append(f"Experience mismatch: Resume has {resume.total_experience_years or 0:.1f} years, but {job_description.min_experience_years:.1f} years required.")
        else:
            experience_matched = True
            reasons.append(f"Experience matched: Resume has {resume.total_experience_years:.1f} years, meeting the {job_description.min_experience_years:.1f} years required.")
    else:
        experience_matched = True
        reasons.append("Experience requirement not specified in job description.")

    # --- Education Matching ---
    education_matched = False
    if job_description.required_education_levels:
        resume_level = resume.highest_qualification_level
        
        found_match = False
        for req_level in job_description.required_education_levels:
            if EDUCATION_PRIORITY.get(resume_level, -1) >= EDUCATION_PRIORITY.get(req_level, -1):
                found_match = True
                break
        
        if found_match:
            education_matched = True
            reasons.append(f"Education matched: Resume's highest qualification '{resume_level}' meets a required level.")
        else:
            reasons.append(f"Education mismatch: Resume's highest qualification '{resume_level}' does not meet any required level: {', '.join(job_description.required_education_levels)}.")
    else:
        education_matched = True
        reasons.append("Education requirement not specified in job description.")

    # --- NEW: Age Matching ---
    age_matched = True # Assume true if no requirements
    age_requirements_present = job_description.min_age is not None or job_description.max_age is not None

    if age_requirements_present:
        if resume.current_age is None:
            age_matched = False
            reasons.append("Age mismatch: Resume does not provide a parsable date of birth to determine age, and no explicit DOB was provided.")
        else:
            # Check minimum age
            if job_description.min_age is not None and resume.current_age < job_description.min_age:
                age_matched = False
                reasons.append(f"Age mismatch: Candidate is {resume.current_age} years old, but minimum age of {job_description.min_age} years is required.")
            
            # Check maximum age
            if job_description.max_age is not None and resume.current_age > job_description.max_age:
                age_matched = False
                reasons.append(f"Age mismatch: Candidate is {resume.current_age} years old, but maximum age of {job_description.max_age} years is allowed.")
            
            # If age requirements were specified and met
            if age_matched: 
                age_range_str = ""
                if job_description.min_age is not None and job_description.max_age is not None:
                    age_range_str = f"between {job_description.min_age} and {job_description.max_age} years"
                elif job_description.min_age is not None:
                    age_range_str = f"at least {job_description.min_age} years"
                elif job_description.max_age is not None:
                    age_range_str = f"at most {job_description.max_age} years"
                
                reasons.append(f"Age matched: Candidate is {resume.current_age} years old, within the required range ({age_range_str}).")
    else:
        reasons.append("Age requirements not specified in job description.")


    # Include age_matched in the overall matching logic
    overall_match = experience_matched and education_matched and age_matched 
    
    final_reason = "Resume matches all strict criteria." if overall_match else "Resume does not meet all strict criteria."
    final_reason += "\n\nDetails:\n" + "\n".join(reasons)

    return SimpleJobMatchResult(
        match=overall_match,
        reason=final_reason
    )
