import streamlit as st
from io import BytesIO
from textwrap import dedent
from time import monotonic

from travel_agent import TravelAssistant


st.set_page_config(page_title="AI Travel Planning Assistant", page_icon="✈️")
st.markdown(
    """
    <style>
    :root {
        --ink: #eef2f7;
        --muted: #9ca9b8;
        --panel: #151c27;
        --panel-soft: #1b2533;
        --line: rgba(185, 205, 225, 0.14);
        --accent: #5eead4;
        --accent-strong: #14b8a6;
    }
    [data-testid="stAppViewContainer"] {
        background: radial-gradient(circle at 82% 0%, rgba(20, 184, 166, 0.11), transparent 30%), #0b1017;
    }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #111925 0%, #0e141d 100%);
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] h2 { letter-spacing: -0.02em; }
    .app-shell { max-width: 1080px; margin: 0 auto; padding: 1.1rem 1rem 5.5rem; }
    .eyebrow { color: var(--accent); font-size: 0.68rem; font-weight: 750; letter-spacing: 0.16em; text-transform: uppercase; }
    .hero-title { color: var(--ink); font-size: clamp(1.8rem, 3.2vw, 2.65rem); font-weight: 750; letter-spacing: -0.045em; line-height: 1.04; margin: 0.35rem 0 0.5rem; }
    .hero-copy { color: var(--muted); font-size: 0.92rem; line-height: 1.5; max-width: 660px; margin-bottom: 0.8rem; }
    .hero-rule { height: 1px; background: linear-gradient(90deg, var(--accent), transparent 70%); margin: 0.9rem 0 0.8rem; opacity: 0.5; }
    .chip { display: inline-block; border: 1px solid var(--line); border-radius: 999px; color: var(--muted); font-size: 0.76rem; margin: 0 0.35rem 0.35rem 0; padding: 0.34rem 0.68rem; }
    .launch-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 0.55rem; margin: 0.8rem 0 0.95rem; }
    .launch-card { background: rgba(21, 28, 39, 0.74); border: 1px solid var(--line); border-radius: 10px; padding: 0.65rem 0.75rem; min-height: 68px; }
    .launch-kicker { color: var(--accent); font-size: 0.7rem; font-weight: 750; letter-spacing: 0.12em; text-transform: uppercase; }
    .launch-copy { color: var(--ink); font-size: 0.86rem; line-height: 1.35; margin-top: 0.35rem; }
    @media (max-width: 700px) { .launch-grid { grid-template-columns: 1fr; } .hero-title { font-size: 2.25rem; } }
    [data-testid="stChatMessage"] { border: 1px solid var(--line); border-radius: 12px; margin: 0.55rem 0; padding: 0.15rem 0.75rem; }
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] { color: var(--ink); }
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) { background: rgba(30, 41, 59, 0.65); }
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) { background: rgba(21, 28, 39, 0.88); }
    [data-testid="stChatInput"] { border-color: rgba(94, 234, 212, 0.45); background: rgba(21, 28, 39, 0.96); }
    [data-testid="stDownloadButton"] button { border-color: rgba(94, 234, 212, 0.55); color: var(--accent); }
    .section-label { color: var(--muted); font-size: 0.68rem; font-weight: 700; letter-spacing: 0.1em; text-transform: uppercase; margin-bottom: 0.4rem; }
    [data-testid="stVerticalBlock"] { gap: 0.55rem; }
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: 0.35rem; }
    [data-testid="stStatusWidget"] { border-color: rgba(94, 234, 212, 0.28); }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="app-shell">', unsafe_allow_html=True)
st.markdown('<div class="eyebrow">Singapore / intelligent travel desk</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-title">Plan with better context.</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-copy">Grounded destination knowledge, live travel signals, and an itinerary that adapts when the weather changes.</div>', unsafe_allow_html=True)
st.markdown('<span class="chip">RAG knowledge</span><span class="chip">Live MCP tools</span><span class="chip">Conversation memory</span>', unsafe_allow_html=True)
st.markdown('<div class="hero-rule"></div>', unsafe_allow_html=True)

with st.sidebar:
    st.markdown("<div class='eyebrow'>Control room</div>", unsafe_allow_html=True)
    st.header("Trip preferences")
    destination = st.text_input("Destination", value="Singapore")
    trip_days = st.number_input("Trip length (days)", min_value=1, max_value=16, value=3, step=1)
    budget = st.number_input("Budget (optional)", min_value=0.0, value=0.0, step=100.0)
    budget_currency = st.selectbox("Budget currency", ["SGD", "USD", "INR", "EUR", "GBP", "AUD", "JPY"])
    interests = st.text_input("Interests (optional)", placeholder="food, culture, family, museums")
    st.divider()
    if st.button("Clear conversation", use_container_width=True, type="secondary"):
        st.session_state.chat_history = []
        st.rerun()

trip_preferences = {
    "destination": destination,
    "trip_days": int(trip_days),
    "budget": budget if budget > 0 else None,
    "budget_currency": budget_currency if budget > 0 else None,
    "interests": interests,
}

if "assistant" not in st.session_state:
    try:
        st.session_state.assistant = TravelAssistant()
    except Exception as e:
        st.error(f"Failed to initialize the assistant: {e}")
        st.stop()

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if st.session_state.chat_history:
    backend = getattr(st.session_state.assistant.vectorstore, "backend", "configured")
    st.markdown(f'<div class="section-label">Live session / {len(st.session_state.chat_history)} messages / {backend}</div>', unsafe_allow_html=True)
else:
    st.markdown(
        """
        <div class="launch-grid">
          <div class="launch-card"><div class="launch-kicker">01 / Explore</div><div class="launch-copy">Find cultural districts, food, transport, and must-see places.</div></div>
          <div class="launch-card"><div class="launch-kicker">02 / Check now</div><div class="launch-copy">Ask for live weather or convert a travel budget.</div></div>
          <div class="launch-card"><div class="launch-kicker">03 / Compose</div><div class="launch-copy">Build a weather-aware itinerary and export it as a PDF.</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

def _is_itinerary_response(content: str) -> bool:
    lowered = content.lower()
    return "weather-aware ai recommendation" in lowered or "day 1:" in lowered and "day 2:" in lowered


def _itinerary_pdf(content: str, destination: str) -> bytes:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

    buffer = BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=0.65 * inch,
        leftMargin=0.65 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.6 * inch,
        title=f"{destination} travel itinerary",
    )
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="ItineraryBody", parent=styles["BodyText"], leading=15, spaceAfter=8))
    styles.add(ParagraphStyle(name="ItineraryHeading", parent=styles["Heading2"], spaceBefore=12, spaceAfter=6))
    story = [Paragraph(f"{destination} Travel Itinerary", styles["Title"]), Spacer(1, 8)]
    for raw_line in dedent(content).splitlines():
        line = raw_line.strip()
        if not line:
            story.append(Spacer(1, 5))
            continue
        escaped = line.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        escaped = escaped.replace("**", "")
        if escaped.startswith("#"):
            heading = escaped.lstrip("# ")
            story.append(Paragraph(heading, styles["ItineraryHeading"]))
        elif escaped.startswith("-") or escaped.startswith("*"):
            story.append(Paragraph(f"&#8226; {escaped[1:].strip()}", styles["ItineraryBody"]))
        else:
            story.append(Paragraph(escaped, styles["ItineraryBody"]))
    document.build(story)
    return buffer.getvalue()


for message_index, message in enumerate(st.session_state.chat_history):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and _is_itinerary_response(message["content"]):
            st.download_button(
                "Download itinerary PDF",
                data=_itinerary_pdf(message["content"], destination),
                file_name=f"{destination.lower().replace(' ', '_')}_itinerary.pdf",
                mime="application/pdf",
                key=f"download_history_{message_index}",
                icon="📄",
            )

user_input = st.chat_input("Ask about Singapore, weather, budget, or plan a custom itinerary")
if user_input:
    message_id = len(st.session_state.chat_history)
    st.session_state.chat_history.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.status("Thinking...", expanded=True) as status:
            started = monotonic()
            st.write("Reading relevant travel knowledge...")
            st.write("Checking current tools when your question needs them...")
            response = st.session_state.assistant.answer(
                user_input,
                conversation=st.session_state.chat_history,
                preferences=trip_preferences,
            )
            elapsed = monotonic() - started
            status.update(label=f"Ready in {elapsed:.1f}s", state="complete", expanded=False)
        st.markdown(response)
        if _is_itinerary_response(response):
            st.download_button(
                "Download itinerary PDF",
                data=_itinerary_pdf(response, destination),
                file_name=f"{destination.lower().replace(' ', '_')}_itinerary.pdf",
                mime="application/pdf",
                key=f"download_{message_id}_response",
                icon="📄",
            )
    st.session_state.chat_history.append({"role": "assistant", "content": response, "id": message_id})

st.markdown("</div>", unsafe_allow_html=True)
