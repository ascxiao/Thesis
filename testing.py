from fastapi import FastAPI, Form, Depends, HTTPException, Header, status
from sqlalchemy.orm import Session
from APP_CONSTANTS import AppConstants
from User import get_db, UserModel, UserFactory
import uuid
import bcrypt
import requests
import pandas as pd

app = FastAPI()

df = pd.DataFrame()
system_prompt = AppConstants.OLLAMA_SYSTEM_PROMPT
prompt_type = "You will be given a topic for a scene. If question does not relate to topic, divert it.\n----\n"
topic = []
prompt = []

for _ in range(30):
    prompt_body = prompt_type + f"Topic: {topic}\n" + f"Question: {prompt}"
    submit_prompt = system_prompt + prompt_body
    payload = {
        "model": AppConstants.OLLAMA_MODEL,
        "prompt": submit_prompt,
        "stream": False
    }

    response = requests.post(AppConstants.OLLAMA_URL, json=payload)

    response_json = response.json()

    return response_json["response"]