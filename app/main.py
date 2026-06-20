
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from initializer import IncludeAPIRouter
import os
from dotenv import load_dotenv


load_dotenv()


os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


def get_application():
    _app = FastAPI(title=os.getenv("API_NAME"),
                   description=os.getenv("API_DESCRIPTION"),
                   version=os.getenv("API_VERSION"))
    
    router = IncludeAPIRouter()
    _app.include_router(router)
    _app.add_middleware(
        CORSMiddleware,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    return _app


app = get_application()

@app.get("/", include_in_schema=False)
def main():
    """
    Redirects to /docs for API documentation using Swagger UI

    See https://fastapi.tiangolo.com/tutorial/first-steps/#run-it
    """
    return RedirectResponse(url="/docs")