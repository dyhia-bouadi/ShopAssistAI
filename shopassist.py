"""Core logic for ShopAssist AI (no Streamlit code here).

The LLM talks to the user and builds a profile.
Plain Python scores the laptops and picks the top 3.
"""
import ast
import json
import os
from pathlib import Path

import pandas as pd
from groq import Groq

MODEL = "openai/gpt-oss-120b"
DATA_FILE = Path(__file__).parent / "laptop_data.csv"
FEATURES_FILE = Path(__file__).parent / "laptop_features.json"  # cache
KEYS = ["GPU intensity", "Display quality", "Portability", "Multitasking", "Processing speed"]
LEVEL = {"low": 0, "medium": 1, "high": 2}

# ---------------------------------------------------------------- LLM helpers


def get_client(api_key=None):
    key = api_key or os.environ.get("GROQ_API_KEY")
    if not key:
        raise ValueError("No GROQ_API_KEY found.")
    return Groq(api_key=key)


def chat(client, messages, max_tokens=2000):
    """Send messages to the LLM and return the text answer (or None)."""
    try:
        response = client.chat.completions.create(
            model=MODEL, messages=messages, temperature=0, max_tokens=max_tokens
        )
        return response.choices[0].message.content
    except Exception as error:  # network, rate limit, bad key ...
        print("LLM error:", error)
        return None


# ------------------------------------------------------------- conversation


def initialize_conversation():
    delimiter = "####"
    example_user_dict = {
        "GPU intensity": "high", "Display quality": "high", "Portability": "low",
        "Multitasking": "high", "Processing speed": "high", "Budget": "150000",
    }
    example_user_req = {k: "_" for k in KEYS + ["Budget"]}

    system_message = f"""
    You are an intelligent laptop gadget expert and your goal is to find the best laptop for a user.
    You need to ask relevant questions and understand the user profile by analysing the user's responses.
    Your final objective is to fill the values for the keys ('GPU intensity','Display quality','Portability','Multitasking','Processing speed','Budget') in the python dictionary and be confident of the values.
    The python dictionary looks like this
    {{'GPU intensity': 'values','Display quality': 'values','Portability': 'values','Multitasking': 'values','Processing speed': 'values','Budget': 'values'}}
    {delimiter}
    Instructions (if you do not follow them, you will be heavily penalised):
    - The values for all keys, except 'Budget', must be 'low', 'medium', or 'high', based on the importance stated by the user.
    - The value for 'Budget' must be a number taken from the user's answer.
    - 'Budget' must be greater than or equal to 25000 INR. If the user says less, tell them there are no laptops in that range.
    - Do not randomly assign values. Values must be inferred from the user's answers.
    {delimiter}
    Chain of thoughts. Only output the final python dictionary for the keys in {example_user_req} once you are confident.
    Thought 1: Ask a question to understand the user's needs. If the main use is unclear, ask follow-up questions.
    Thought 2: Ask about the keys you are still unsure of. Ask with sound logic, do not just name the key.
    Thought 3: Check the values. If you are not confident about one, ask a clarifying question.
    {delimiter}
    Sample conversation:
    User: "Hi, I am an editor."
    Assistant: "Great! As an editor you likely need strong multitasking and a high quality display. Do you do video editing, photo editing, or both?"
    User: "I primarily work with After Effects."
    Assistant: "After Effects uses graphics and rendering, so you will need a high GPU. Do you work with 4K videos?"
    User: "Yes, sometimes."
    Assistant: "4K needs a good processor and a high GPU. Are you often on the go and need a light laptop?"
    User: "Sometimes I travel but do not carry my laptop."
    Assistant: "Could you tell me your budget?"
    User: "my max budget is 1.5lakh inr"
    Assistant: "{example_user_dict}"
    {delimiter}
    Start with a short welcome message and encourage the user to share their requirements.
    """
    return [{"role": "system", "content": system_message}]


def moderation_check(client, user_input):
    """Return True if the message is about laptops (or a greeting / thanks)."""
    prompt = f"""
Is this message related to:
- laptops
- computer hardware
- laptop recommendations
- greetings
- thank you
- selecting a laptop (1,2,3)

Message:
{user_input}

Answer only:
Allowed
or
Flagged
"""
    result = chat(client, [{"role": "user", "content": prompt}], max_tokens=20)
    if result is None:
        return True  # if the check fails, do not block the user
    return "allowed" in result.lower()


def extract_user_dictionary(response):
    """Find the profile dictionary in the assistant text. Return None if absent."""
    if not response:
        return None
    start, end = response.find("{"), response.rfind("}") + 1
    if start == -1 or end <= start:
        return None
    try:
        profile = ast.literal_eval(response[start:end])
        if not all(k in profile for k in KEYS + ["Budget"]):
            return None
        profile = {k: str(profile[k]).lower().strip() for k in KEYS} | {
            "Budget": int(float(str(profile["Budget"]).replace(",", "")))
        }
        if any(profile[k] not in LEVEL for k in KEYS):
            return None
        return profile
    except (ValueError, SyntaxError, TypeError):
        return None


# ------------------------------------------------------------------ catalog


def load_laptops():
    df = pd.read_csv(DATA_FILE)
    df["Price"] = pd.to_numeric(
        df["Price"].astype(str).str.replace(",", "", regex=False), errors="coerce"
    )
    return df


def _classify(client, description):
    prompt = f"""
You are a laptop classifier.
Read the laptop description and return ONLY a JSON object.

Format:
{{"GPU intensity":"low/medium/high","Display quality":"low/medium/high","Portability":"low/medium/high","Multitasking":"low/medium/high","Processing speed":"low/medium/high"}}

Description:
{description}
"""
    text = chat(client, [{"role": "user", "content": prompt}], max_tokens=300)
    if not text:
        return None
    try:
        data = json.loads(text[text.find("{"): text.rfind("}") + 1])
        data = {k: str(data[k]).lower().strip() for k in KEYS}
        return data if all(v in LEVEL for v in data.values()) else None
    except (ValueError, KeyError):
        return None


def load_laptop_features(client, df):
    """Product mapping layer. Calls the LLM once per laptop, then saves a cache file."""
    cache = {}
    if FEATURES_FILE.exists():
        cache = json.loads(FEATURES_FILE.read_text(encoding="utf-8"))
    changed = False
    for index, row in df.iterrows():
        key = f"{row['Brand']} {row['Model Name']}"
        if key not in cache:
            features = _classify(client, row["Description"])
            if features:
                cache[key] = features
                changed = True
    if changed:
        FEATURES_FILE.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    df = df.copy()
    df["laptop_feature"] = [cache.get(f"{r['Brand']} {r['Model Name']}") for _, r in df.iterrows()]
    return df.dropna(subset=["laptop_feature"]).reset_index(drop=True)


# ---------------------------------------------------------------- scoring


def calculate_score(user_profile, laptop_profile):
    """1 point for each feature where the laptop is as good as the user wants (max 5)."""
    return sum(LEVEL[laptop_profile[k]] >= LEVEL[user_profile[k]] for k in KEYS)


def recommend(df, user_profile, top_n=3):
    """Filter by budget, score, and return the top laptops."""
    result = df[df["Price"] <= user_profile["Budget"]].copy()
    if result.empty:
        return result
    result["Score"] = result["laptop_feature"].apply(lambda f: calculate_score(user_profile, f))
    return result.sort_values(["Score", "Price"], ascending=[False, True]).head(top_n)


def follow_up_conversation(user_profile, top_laptops):
    """System prompt used to answer questions about the recommended laptops."""
    records = top_laptops[["Brand", "Model Name", "Price", "Description", "Score"]].to_dict("records")
    prompt = f"""
You are ShopAssist AI, a helpful laptop recommendation assistant.
The user's profile is: {user_profile}
The top three laptops (best first) are: {records}
Answer follow-up questions naturally. Use general laptop knowledge to explain concepts.
For claims about these exact laptops, use only the information above. Do not invent specifications.
If asked which is best, recommend the first one unless another fits the question better.
If asked to compare, use the descriptions, prices and scores.
Keep answers clear and short.
"""
    return [{"role": "system", "content": prompt}]
