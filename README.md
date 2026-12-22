# ShopAssist AI: Laptop Recommendation Chatbot

ShopAssist AI is a chatbot that helps a user choose a laptop. It combines a **large language model (LLM)** with **rule-based functions**, so the answers are friendly and the recommendations are accurate.

The chatbot talks to the user, finds out what they need, and then recommends the 3 best laptops from a product dataset.

## System design

![Chatbot system design](docs/system_design.png)

## How it works

1. **Start the conversation.** The chatbot greets the user and asks about their needs.
2. **Understand the user.** The LLM asks questions until it can fill a user profile with 6 values:
   `GPU intensity`, `Display quality`, `Portability`, `Multitasking`, `Processing speed` (each low, medium or high) and `Budget` (a number).
3. **Check the profile.** A strict validation step makes sure all 6 values exist and are valid.
4. **Check the topic.** A moderation step keeps the chat on laptops. Other topics are politely refused.
5. **Map the products.** The LLM reads each laptop description once and turns it into the same profile (low, medium or high for each feature).
6. **Score and filter.** Laptops above the user's budget are removed. Each remaining laptop gets 1 point for every feature where it is as good as or better than what the user asked for (maximum 5).
7. **Recommend.** The top 3 laptops (highest score first, then lowest price) are shown.
8. **Follow-up questions.** The user can ask which laptop is best, compare them, or ask general laptop questions. Typing `exit` ends the chat.

## Project files

| File | What it is |
| --- | --- |
| `app.py` | The Streamlit web app (chat screen and laptop cards) |
| `shopassist.py` | The chatbot logic used by the app: prompts, product mapping, scoring |
| `ShopAssistAI.ipynb` | The first version of the chatbot, step by step in a notebook |
| `laptop_data.csv` | The product dataset (20 laptops with specifications and descriptions) |
| `docs/system_design.png` | The system design diagram |
| `requirements.txt` | Python packages |

## Tech stack

Python | Streamlit | pandas | LLM (Groq API, model `openai/gpt-oss-120b`) | Prompt engineering | Jupyter Notebook

## How to run

1. Install the packages:

```bash
pip install -r requirements.txt
```

2. Get a free API key from [Groq](https://console.groq.com) and set it as an environment variable:

```bash
export GROQ_API_KEY="your-key-here"      # Mac / Linux
setx GROQ_API_KEY "your-key-here"        # Windows
```

If the variable is not set, the notebook asks for the key when you run it. The key is never saved in the code.

3. Start the web app:

```bash
streamlit run app.py
```

Open the link that Streamlit shows (usually http://localhost:8501). You can also paste your Groq key in the sidebar instead of setting the variable.

The first time you start the app, it asks the LLM to rate each of the 20 laptops once, and saves the result in `laptop_features.json`. After that, the app starts fast and uses fewer API calls.

### Use the notebook instead

Open `ShopAssistAI.ipynb` and run the cells from top to bottom. The last cells start the chatbot in the notebook with `run_shopassist()`.
