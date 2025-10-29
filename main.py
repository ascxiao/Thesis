import re
from fastapi import FastAPI, Form, Depends, HTTPException, Header, status, UploadFile, File, BackgroundTasks
from fastapi.responses import JSONResponse
from nltk import word_tokenize
from sqlalchemy.orm import Session
from APP_CONSTANTS import AppConstants
from User import get_db, UserModel, UserFactory
import uuid
import bcrypt
import requests
from bert_score import score as bert_score
from nltk.translate.meteor_score import meteor_score
import pandas as pd
import json
import asyncio
from statistics import mean, stdev
import httpx
import os
import numpy as np

app = FastAPI()

from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # or specify your frontend URL, e.g. ["http://localhost:3000"]
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def extract_api_key(raw_key):
    return raw_key[1:-1]

def check_bcrypt_hash(raw_string, hashed_string):
    return bcrypt.checkpw(raw_string.encode("utf-8"), hashed_string.encode("utf-8"))

def check_api_key(X_API_KEY: str = Header(...), X_DEVICE_ID: str = Header(...), db : Session = Depends(get_db)):
    result = db.query(UserModel.api_key).filter(UserModel.user_uuid == X_DEVICE_ID).first()

    if not result:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Could not find valid UUID | API Key"
        )

    hashed_api_key = result[0]

    raw_api_key = extract_api_key(X_API_KEY)

    if not check_bcrypt_hash(raw_api_key, hashed_api_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Bad API Key supplied"
        )

@app.get("/")
def root():
    return {"message": "successful API call"}

@app.post("/read", dependencies=[Depends(check_api_key)]) #example endpoints, disregard
def read(id: int = Form(...), db : Session = Depends(get_db)):
    user = db.query(UserModel).filter(UserModel.id == id).first()

    if not user:
        return {"error": "user not found"}
    return user


@app.post("/api-key/register")
def register(unique_machine_id : str = Form(...), db : Session = Depends(get_db)):
    query_result = db.query(UserModel).filter(UserModel.user_uuid == unique_machine_id).first()

    if query_result:
        return {"status" : "Failed to register user: ID already in database. Please contact system admin"}

    raw_api_key = str(uuid.uuid4())
    api_key_bytes = bcrypt.hashpw(raw_api_key.encode("utf-8"), bcrypt.gensalt())
    api_key = api_key_bytes.decode("utf-8")

    new_user = UserFactory.create_user(unique_machine_id, api_key)
    db.add(new_user)

    db.commit()
    db.refresh(new_user)  # reload object with generated ID

    return raw_api_key

@app.post("/explain", dependencies=[Depends(check_api_key)])
def explain(topic: str = Form(...), prompt: str = Form(...)):
    system_prompt = AppConstants.OLLAMA_SYSTEM_PROMPT
    prompt_type = "You will be given a topic for a scene. If question does not relate to topic, divert it.\n----\n"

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

    # return {
    #     "response" : response_json["response"],
    #     "total_duration" : response_json["total_duration"]
    # }

@app.post("/explain_dur", dependencies=[Depends(check_api_key)])
def explain_dur(topic: str = Form(...), prompt: str = Form(...)):
    system_prompt = AppConstants.OLLAMA_SYSTEM_PROMPT
    prompt_type = "You will be given a topic for a scene. If question does not relate to topic, divert it.\n----\n"

    prompt_body = prompt_type + f"Topic: {topic}\n" + f"Question: {prompt}"
    submit_prompt = system_prompt + prompt_body
    payload = {
        "model": AppConstants.OLLAMA_MODEL,
        "prompt": submit_prompt,
        "stream": False
    }

    response = requests.post(AppConstants.OLLAMA_URL, json=payload)

    response_json = response.json()

    # return response_json["response"]

    return {
        "response" : response_json["response"],
        "total_duration" : response_json["total_duration"]
    }

async def query_ollama(topic: str, prompt: str):
    async with httpx.AsyncClient(timeout=httpx.Timeout(600.0)) as client:
        system_prompt = AppConstants.OLLAMA_SYSTEM_PROMPT
        prompt_type = "You will be given a topic for a scene. If question does not relate to topic, divert it.\n----\n"

        prompt_body = prompt_type + f"Topic: {topic}\n" + f"Question: {prompt}"
        submit_prompt = system_prompt + prompt_body
        payload = {
            "model": AppConstants.OLLAMA_MODEL,
            "prompt": submit_prompt,
            "stream": False
        }

        response = await client.post(AppConstants.OLLAMA_URL, json=payload)
        response.raise_for_status()
        return response.json().get("response", "").strip()

def load_data(path):
    if path.endswith(".json"):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        df = pd.DataFrame(data)
    elif path.endswith(".csv"):
        df = pd.read_csv(path)
    else:
        raise ValueError("Unsupported file format. Use CSV or JSON.")
    return df

def normalize_text(text):
    return re.sub(r'[^\w\s]', '', text.lower()).strip()

def compute_metrics(references, candidates):
    P, R, F1 = bert_score(candidates, references, lang="en", rescale_with_baseline=False)
    references_tokenized = [word_tokenize(normalize_text(ref)) for ref in references]
    candidates_tokenized = [word_tokenize(normalize_text(cand)) for cand in candidates]

    meteor_scores = [
        meteor_score([ref_tok], cand_tok)
        for ref_tok, cand_tok in zip(references_tokenized, candidates_tokenized)
    ]

    return [float(f1) for f1 in F1], meteor_scores


async def evaluate_model(file_path: str):
    dataset = load_data(file_path)
    topics, prompts = dataset["topic"].tolist(), dataset["prompt"].tolist()
    refs = dataset["reference_answer"].tolist()

    print(f"Evaluating {len(prompts)} prompts with model '{AppConstants.OLLAMA_MODEL}'...")

    cands = await asyncio.gather(*[*[query_ollama(topic, prompt) for topic, prompt in zip(topics, prompts)]])

    bert_f1, meteor_scores = compute_metrics(refs, cands)

    results = pd.DataFrame({
        "prompt": prompts,
        "reference_answer": refs,
        "model_answer": cands,
        "BERTScore_F1": bert_f1,
        "METEOR": meteor_scores
    })

    avg_bert = mean(bert_f1)
    avg_meteor = mean(meteor_scores)

    # Save results
    output_path = "evaluation_results.csv"
    results.to_csv(output_path, index=False, encoding="utf-8")

    return {
        "average_BERTScore_F1": round(avg_bert, 4),
        "average_METEOR": round(avg_meteor, 4),
        "output_file": output_path
    }

@app.post("/evaluate", dependencies=[Depends(check_api_key)])
async def evaluate(file: UploadFile = File(...), background_tasks: BackgroundTasks = None):
    file_path = f"uploaded_{file.filename}"
    with open(file_path, "wb") as f:
        f.write(await file.read())

    result = await evaluate_model(file_path)
    os.remove(file_path)

    return JSONResponse({
        "status": "success",
        "model": AppConstants.OLLAMA_MODEL,
        "metrics": result
    })


@app.post("/evaluate_iterations", dependencies=[Depends(check_api_key)])
async def evaluate_iterations(file: UploadFile = File(...)):
    file_path = f"uploaded_{file.filename}"
    with open(file_path, "wb") as f:
        f.write(await file.read())

    iterations = 30
    iteration_records = []

    print(f"\nStarting {iterations} evaluation iterations for model '{AppConstants.OLLAMA_MODEL}'...")

    for i in range(1, iterations + 1):
        print(f"\n--- Iteration {i}/{iterations} ---")
        result = await evaluate_model(file_path)
        iteration_records.append({
            "iteration": i,
            "average_BERTScore_F1": result["average_BERTScore_F1"],
            "average_METEOR": result["average_METEOR"]
        })

    os.remove(file_path)

    df = pd.DataFrame(iteration_records)

    bert_mean = float(np.mean(df["average_BERTScore_F1"]))
    bert_std = float(np.std(df["average_BERTScore_F1"], ddof=1))
    meteor_mean = float(np.mean(df["average_METEOR"]))
    meteor_std = float(np.std(df["average_METEOR"], ddof=1))

    output_file = f"evaluation_iterations.csv"
    df.to_csv(output_file, index=False, encoding="utf-8")

    summary = {
        "iterations": iterations,
        "BERTScore_F1_mean": round(bert_mean, 4),
        "BERTScore_F1_std": round(bert_std, 4),
        "METEOR_mean": round(meteor_mean, 4),
        "METEOR_std": round(meteor_std, 4),
        "output_file": output_file
    }

    print("\n=== Evaluation Iterations Summary ===")
    print(json.dumps(summary, indent=4))

    return JSONResponse({
        "status": "success",
        "model": AppConstants.OLLAMA_MODEL,
        "summary": summary
    })
