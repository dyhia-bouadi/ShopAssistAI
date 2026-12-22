"""Streamlit app for ShopAssist AI.  Run with:  streamlit run app.py"""
import os

import streamlit as st

import shopassist as sa

st.set_page_config(page_title="ShopAssist AI", page_icon="💻", layout="centered")
st.title("ShopAssist AI")
st.caption("A laptop recommendation chatbot. Tell me what you need and I will find 3 laptops.")

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Settings")
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        try:
            api_key = st.secrets["GROQ_API_KEY"]
        except Exception:  # no secrets file
            api_key = None
    if not api_key:
        api_key = st.text_input("Groq API key", type="password", help="Free key from console.groq.com")
    if st.button("Start a new chat"):
        for key in ("messages", "conversation", "profile", "top", "follow_up"):
            st.session_state.pop(key, None)
        st.rerun()
    st.markdown("**How it works**\n1. I ask questions about your needs.\n2. I build your profile.\n3. I score the laptops and show the top 3.\n4. You can ask me to compare them.")

if not api_key:
    st.info("Enter your Groq API key in the sidebar to start.")
    st.stop()

try:
    client = sa.get_client(api_key)
except ValueError as error:
    st.error(str(error))
    st.stop()


@st.cache_data(show_spinner="Preparing the laptop catalog (first run only)...")
def get_catalog(_client, key_id):
    return sa.load_laptop_features(_client, sa.load_laptops())


catalog = get_catalog(client, api_key[-6:])
if catalog.empty:
    st.error("Could not prepare the laptop catalog. Check your API key and try again.")
    st.stop()

# ------------------------------------------------------------------ state
if "conversation" not in st.session_state:
    st.session_state.conversation = sa.initialize_conversation()
    first = sa.chat(client, st.session_state.conversation)
    st.session_state.messages = []
    if first:
        st.session_state.conversation.append({"role": "assistant", "content": first})
        st.session_state.messages.append(("assistant", first))
    else:
        st.error("The AI service is not available. Check your key and try again.")
        st.stop()


def show_laptops(top):
    for rank, (_, row) in enumerate(top.iterrows(), start=1):
        with st.container(border=True):
            st.subheader(f"{rank}. {row['Brand']} {row['Model Name']}")
            c1, c2 = st.columns(2)
            c1.metric("Price", f"₹{int(row['Price']):,}")
            c2.metric("Match score", f"{int(row['Score'])}/5")
            st.write(row["Description"])
            st.caption(
                f"{row['Core']} | {row['RAM Size']} | {row['Storage Type']} | "
                f"{row['Graphics Processor']} | {row['Laptop Weight']}"
            )


# ------------------------------------------------------------------ history
for role, text in st.session_state.messages:
    with st.chat_message(role):
        st.write(text)

if "top" in st.session_state:
    st.success("Here are your top laptops. You can now ask me which is best or to compare them.")
    show_laptops(st.session_state.top)

# ------------------------------------------------------------------ input
user_input = st.chat_input("Type your message...")
if user_input:
    st.session_state.messages.append(("user", user_input))
    with st.chat_message("user"):
        st.write(user_input)

    if not sa.moderation_check(client, user_input):
        reply = "I am ShopAssist AI. Please ask a question related to laptops."
        st.session_state.messages.append(("assistant", reply))
        st.rerun()

    with st.chat_message("assistant"), st.spinner("Thinking..."):
        if "follow_up" in st.session_state:  # phase 2: questions about the 3 laptops
            history = st.session_state.follow_up
            history.append({"role": "user", "content": user_input})
            reply = sa.chat(client, history) or "The AI service is busy. Please try again."
            history.append({"role": "assistant", "content": reply})
            st.session_state.messages.append(("assistant", reply))
        else:  # phase 1: collect the user profile
            conv = st.session_state.conversation
            conv.append({"role": "user", "content": user_input})
            reply = sa.chat(client, conv) or "The AI service is busy. Please try again."
            conv.append({"role": "assistant", "content": reply})
            profile = sa.extract_user_dictionary(reply)
            if profile:
                top = sa.recommend(catalog, profile)
                if top.empty:
                    reply = (f"I could not find laptops within ₹{profile['Budget']:,}. "
                             "Please try a higher budget or change some requirements.")
                    conv.append({"role": "user", "content": "There are no laptops in that budget. Ask me about my budget again."})
                else:
                    st.session_state.profile = profile
                    st.session_state.top = top
                    st.session_state.follow_up = sa.follow_up_conversation(profile, top)
                    reply = "I understood your needs. Here are the 3 best laptops for you."
            st.session_state.messages.append(("assistant", reply))
    st.rerun()
