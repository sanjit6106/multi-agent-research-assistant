
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.agents.research_pipeline import run_research


app = FastAPI(
    title="Multi-Agent AI Research Assistant",
    description="AI research using multi-agent systems, RAG and claim verification.",
    version="1.0.0",
)


# --------------------------------------------------
# Request model
# --------------------------------------------------

class ResearchRequest(BaseModel):

    question: str = Field(
        min_length=5,
        max_length=2000,
        description="Research question",
    )


# --------------------------------------------------
# Home endpoint
# --------------------------------------------------

@app.get("/")
def home():

    return {
        "message": "Multi-Agent AI Research Assistant API",
        "status": "running",
    }


# --------------------------------------------------
# Health endpoint
# --------------------------------------------------

@app.get("/health")
def health_check():

    return {
        "status": "healthy",
    }


# --------------------------------------------------
# Research endpoint
# --------------------------------------------------

@app.post("/research")
def research(request: ResearchRequest):

    try:

        result = run_research(request.question)

        return result

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error),
        )

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error),
        )
