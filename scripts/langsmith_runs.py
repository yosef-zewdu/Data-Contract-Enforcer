import os
import json
from dotenv import load_dotenv
from langsmith import Client

# Load .env file
load_dotenv()

# Explicitly retrieve the key and pass it to the Client
api_key = os.getenv("LANGCHAIN_API_KEY")
client = Client(api_key=api_key)

# Test the connection by fetching runs
runs = client.list_runs(project_name="Ledger")

with open("outputs/traces/run.jsonl", "w") as f:
    for run in runs:
        f.write(json.dumps(run.model_dump(), default=str) + "\n")
