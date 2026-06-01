from pydantic import BaseModel, EmailStr, Field, ValidationError
from typing import List, Optional, Union
from datetime import datetime, timedelta
import re
import logging

logger = logging.getLogger(__name__)


def calculate_age(dob_str: Optional[str]) -> Optional[int]:
    """
    Calculates age from a date of birth string.
    Assumes DOB is in YYYY-MM-DD format as per LLM instruction.
    Returns None if DOB cannot be parsed.
    """
    if not dob_str:
        return None
    try:
        dob = datetime.strptime(dob_str, "%Y-%m-%d")
        today = datetime.now()
        age = today.year - dob.year - ((today.month, today.day) < (dob.month, dob.day))
        return age
    except ValueError:
        logger.warning(f"Could not parse date of birth string: '{dob_str}'")
        return None

def parse_date_robust(date_str: Optional[str]) -> Optional[datetime]:
    """
    Attempts to parse standardized date string formats from LLM output.
    Handles 'Present' and cleans minimal common artifacts.
    """
    if not date_str:
        return None
    
    cleaned_date_str = date_str.strip().replace(',', '').replace("'", "").replace(' ', '')

    if cleaned_date_str.lower() == "present": 
        return datetime.now()
    
    formats_to_try = [
        "%Y-%m-%d",    
        "%Y-%m",       
        "%Y",          
        
        "%B%Y",       
        "%b%Y",        
        "%B%y",        
        "%b%y",        
        "%Y/%m/%d",    
        "%m/%d/%Y",   
        "%d-%m-%Y",    
        "%d/%m/%Y",    
        "%m/%Y",     
        "%m-%Y",       
    ]

    for fmt in formats_to_try:
        try:
            if '%m' not in fmt and '%d' not in fmt: # Pure year format, e.g., "2025"
                 return datetime.strptime(cleaned_date_str, fmt).replace(month=1, day=1)
            elif '%d' not in fmt: # Month and Year only, e.g., "07/2025"
                 return datetime.strptime(cleaned_date_str, fmt).replace(day=1)
            return datetime.strptime(cleaned_date_str, fmt)
        except ValueError:
            continue

    logger.warning(f"Could not robustly parse date string: '{date_str}' (cleaned to '{cleaned_date_str}')")
    return None

def calculate_experience_years(experiences: List['Experience']) -> float:
    """
    Calculates the total years of experience from a list of experience entries,
    handling overlaps and converting to years.
    """
    total_months = 0
    parsed_ranges = []

    for exp in experiences:
        if not exp.start_date:
            continue

        start_dt = parse_date_robust(exp.start_date)
        if not start_dt:
            continue

        end_dt = parse_date_robust(exp.end_date) 
        
        if not end_dt or end_dt < start_dt:
            end_dt = datetime.now() 

        parsed_ranges.append((start_dt, end_dt))

    parsed_ranges.sort(key=lambda x: x[0])

    if not parsed_ranges:
        return 0.0

    merged_ranges = []
    if parsed_ranges:
        current_start, current_end = parsed_ranges[0]
        merged_ranges.append([current_start, current_end])

        for i in range(1, len(parsed_ranges)):
            next_start, next_end = parsed_ranges[i]
            last_merged_start, last_merged_end = merged_ranges[-1]

            if next_start <= last_merged_end + timedelta(days=30): 
                merged_ranges[-1][1] = max(last_merged_end, next_end) 
            else:
                merged_ranges.append([next_start, next_end]) 

    for start, end in merged_ranges:
        months_diff = (end.year - start.year) * 12 + (end.month - start.month)
        
        if end.day < start.day and months_diff > 0: 
            months_diff -= 1

        if months_diff > 0: 
            total_months += months_diff
    
    return round(total_months / 12.0, 1)

# --- Pydantic Models ---

class Education(BaseModel):
    """Represents an educational qualification in a resume."""
    degree: Optional[str] = None
    institution: Optional[str] = None
    start_date: Optional[str] = None # Expecting YYYY-MM-DD or YYYY-MM or YYYY
    end_date: Optional[str] = None   # Expecting YYYY-MM-DD or YYYY-MM or YYYY
    gpa: Optional[Union[str, float]] = None

class Experience(BaseModel):
    """Represents a work experience entry in a resume."""
    job_title: Optional[str] = None
    company: Optional[str] = None
    start_date: Optional[str] = None # Expecting YYYY-MM-DD or YYYY-MM or YYYY
    end_date: Optional[str] = None   # Expecting YYYY-MM-DD or YYYY-MM or YYYY or "Present"
    description: Optional[str] = None

class Resume(BaseModel):
    """Structured data extracted from a resume."""
    name: Optional[str] = None
    email: Optional[EmailStr] = None
    linkedin: Optional[str] = None
    github: Optional[str] = None
    phone: Optional[str] = None
    # New field for date of birth, LLM will output in YYYY-MM-DD
    date_of_birth: Optional[str] = Field(None, description="Date of birth in YYYY-MM-DD format.")
    education: List[Education] = Field(default_factory=list)
    experience: List[Experience] = Field(default_factory=list)
    skills: List[str] = Field(default_factory=list)
    highest_qualification_level: Optional[str] = Field(None, description="The highest educational qualification level from a predefined list.")
    total_experience_years: Optional[float] = 0.0 # Default to 0.0 years
    
    current_age: Optional[int] = Field(None, description="Current age calculated from date_of_birth.")


    @classmethod
    def from_llm_output(cls, **data):
        instance = cls(**data)
        instance.current_age = calculate_age(instance.date_of_birth)
        return instance


class JobDescription(BaseModel):
    """Structured data extracted from a job description."""
    title: Optional[str] = None
    company: Optional[str] = None
    required_skills: List[str] = Field(default_factory=list)
    min_experience_years: Optional[float] = None
    required_education: List[str] = Field(default_factory=list)
    required_education_levels: List[str] = Field(default_factory=list, description="Required education levels from a predefined list.")
    min_age: Optional[int] = Field(None, description="Minimum age required for the candidate.")
    max_age: Optional[int] = Field(None, description="Maximum age allowed for the candidate.")


class SimpleJobMatchResult(BaseModel):
    """Basic result of a resume-to-job description match."""
    match: bool
    reason: str

class ResumeMatchResponse(BaseModel):
    """Comprehensive response for the combined resume processing and job matching endpoint."""
    match: bool
    reason: str
    parsed_resume: Optional[Resume] = None
