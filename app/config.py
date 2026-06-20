# from pydantic_settings import BaseSettings
# from dotenv import load_dotenv


# load_dotenv()


# class Settings(BaseSettings):
#     """
# Settings class for managing API configuration.

# This class defines the settings for an API, including its name, description, and version. It also specifies the environment file from which to load configuration values.

# Attributes:
#     API_NAME (str): The name of the API.
#     API_DESCRIPTION (str): A brief description of the API.
#     API_VERSION (str): The version of the API.

#     model_config: Configuration for loading settings from an environment file.
# """

#     API_NAME: str
#     API_DESCRIPTION: str
#     API_VERSION: str
#     # VGG_PATH: str
#     # DF_PATH: str

#     class Config:
#         env_file = ".env"

# setting = Settings()
# print(setting.API_DESCRIPTION)
