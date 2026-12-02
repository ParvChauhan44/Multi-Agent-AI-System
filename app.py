import time
import traceback
from datetime import datetime

import streamlit as st

from agents import (
    build_reader_agent,
    build_search_agent,
    writer_chain,
    critic_chain,
)

# --------------------------------------------------------------------------
# Page setup
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="Research Pipeline",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 2rem; max-width: 1100px; }
    h1 { letter-spacing: -0.5px; }
    .step-pill {
        display: inline-block; padding: 2px 10px; border-radius: 999px;
        font-size: 0.8rem; font-weight: 600; margin-right: 6px;
    }
    .pill-done { background: #d9f2e6; color: #0b5d3b; }
    .pill-run  { background: #dbe7fb; color: #1b3f8f; }
    .pill-wait { background: #ececf0; color: #5b5f6b; }
    .pill-fail { background: #fbdcdc; color: #8f1b1b; }
    </style>
    """,
    unsafe_allow_html=True,
)

STEPS = [
    ("search", "Search"),
    ("reader", "Read"),
    ("writer", "Write"),
    ("critic", "Review"),
]

# --------------------------------------------------------------------------
# Session state
# --------------------------------------------------------------------------
if "state" not in st.session_state:
    st.session_state.state = None      # dict with pipeline output
if "topic" not in st.session_state:
    st.session_state.topic = ""
if "history" not in st.session_state:
    st.session_state.history = []      # list of {topic, time, state}
if "timings" not in st.session_state:
    st.session_state.timings = {}


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def render_progress(placeholder, statuses):
    """Draw the four step pills. statuses: dict key -> wait/run/done/fail."""
    css = {"wait": "pill-wait", "run": "pill-run", "done": "pill-done", "fail": "pill-fail"}
    label = {"wait": "waiting", "run": "running", "done": "done", "fail": "failed"}
    html = ""
    for key, name in STEPS:
        s = statuses[key]
        html += f'<span class="step-pill {css[s]}">{name}: {label[s]}</span>'
    placeholder.markdown(html, unsafe_allow_html=True)


def run_pipeline_with_ui(topic: str):
    """Same logic as run_research_pipeline(), but reports progress to the UI."""
    state = {}
    timings = {}
    statuses = {k: "wait" for k, _ in STEPS}

    progress_slot = st.empty()
    render_progress(progress_slot, statuses)
    bar = st.progress(0, text="Starting...")

    current = None
    try:
        # Step 1 - search agent
        current = "search"
        statuses[current] = "run"
        render_progress(progress_slot, statuses)
        bar.progress(5, text="Step 1/4: Searching the web...")
        t0 = time.time()
        with st.status("Search agent is working...", expanded=False) as s1:
            search_agent = build_search_agent()
            search_result = search_agent.invoke(
                {
                    "messages": [
                        ("user", f"Find recent, reliable and detailed information about: {topic}")
                    ]
                }
            )
            state["search_results"] = search_result["messages"][-1].content
            s1.update(label="Search complete", state="complete")
        timings[current] = time.time() - t0
        statuses[current] = "done"
        render_progress(progress_slot, statuses)
        bar.progress(25, text="Step 1/4 complete")

        # Step 2 - reader agent
        current = "reader"
        statuses[current] = "run"
        render_progress(progress_slot, statuses)
        bar.progress(30, text="Step 2/4: Reading the best source...")
        t0 = time.time()
        with st.status("Reader agent is scraping top resources...", expanded=False) as s2:
            reader_agent = build_reader_agent()
            reader_result = reader_agent.invoke(
                {
                    "messages": [
                        (
                            "user",
                            f"Based on the following search results about '{topic}', "
                            f"pick the most relevant URL and scrape it for deeper content.\n\n"
                            f"Search Results:\n{state['search_results'][:800]}",
                        )
                    ]
                }
            )
            state["scraped_content"] = reader_result["messages"][-1].content
            s2.update(label="Scraping complete", state="complete")
        timings[current] = time.time() - t0
        statuses[current] = "done"
        render_progress(progress_slot, statuses)
        bar.progress(50, text="Step 2/4 complete")

        # Step 3 - writer chain
        current = "writer"
        statuses[current] = "run"
        render_progress(progress_slot, statuses)
        bar.progress(55, text="Step 3/4: Drafting the report...")
        t0 = time.time()
        with st.status("Writer is drafting the report...", expanded=False) as s3:
            research_combined = (
                f"SEARCH RESULTS : \n {state['search_results']} \n\n"
                f"DETAILED SCRAPED CONTENT : \n {state['scraped_content']}"
            )
            state["report"] = writer_chain.invoke(
                {"topic": topic, "research": research_combined}
            )
            s3.update(label="Report drafted", state="complete")
        timings[current] = time.time() - t0
        statuses[current] = "done"
        render_progress(progress_slot, statuses)
        bar.progress(80, text="Step 3/4 complete")

        # Step 4 - critic chain
        current = "critic"
        statuses[current] = "run"
        render_progress(progress_slot, statuses)
        bar.progress(85, text="Step 4/4: Reviewing the report...")
        t0 = time.time()
        with st.status("Critic is reviewing the report...", expanded=False) as s4:
            state["feedback"] = critic_chain.invoke({"report": state["report"]})
            s4.update(label="Review complete", state="complete")
        timings[current] = time.time() - t0
        statuses[current] = "done"
        render_progress(progress_slot, statuses)
        bar.progress(100, text="All steps complete")

        return state, timings, None

    except Exception as e:  # keep partial results so the user still sees them
        if current:
            statuses[current] = "fail"
            render_progress(progress_slot, statuses)
        bar.empty()
        return state, timings, (current, e, traceback.format_exc())


def as_text(value) -> str:
    """Chains can return str or message objects; normalise to text."""
    if value is None:
        return ""
    if hasattr(value, "content"):
        return str(value.content)
    return str(value)


def full_markdown(topic: str, state: dict) -> str:
    return (
        f"# Research report: {topic}\n\n"
        f"_Generated {datetime.now():%Y-%m-%d %H:%M}_\n\n"
        f"{as_text(state.get('report'))}\n\n"
        f"---\n\n## Critic feedback\n\n{as_text(state.get('feedback'))}\n"
    )


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
with st.sidebar:
    st.header("How it works")
    st.markdown(
        "1. **Search** finds recent sources\n"
        "2. **Read** scrapes the most relevant page\n"
        "3. **Write** drafts a report\n"
        "4. **Review** critiques the draft"
    )
    st.divider()
    st.subheader("Past runs")
    if not st.session_state.history:
        st.caption("Runs from this session will appear here.")
    else:
        for i, item in enumerate(reversed(st.session_state.history)):
            idx = len(st.session_state.history) - 1 - i
            if st.button(
                f"{item['topic'][:40]}",
                key=f"hist_{idx}",
                help=item["time"],
                use_container_width=True,
            ):
                st.session_state.state = item["state"]
                st.session_state.topic = item["topic"]
                st.session_state.timings = item["timings"]
                st.rerun()
        if st.button("Clear history", use_container_width=True):
            st.session_state.history = []
            st.session_state.state = None
            st.rerun()

# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
st.title("Research pipeline")
st.caption("Enter a topic. Four agents will search, read, write and review a report for you.")

with st.form("topic_form", clear_on_submit=False):
    topic_input = st.text_input(
        "Research topic",
        value=st.session_state.topic,
        placeholder="e.g. Impact of solid-state batteries on electric vehicles",
    )
    run_clicked = st.form_submit_button("Run research", type="primary")

if run_clicked:
    topic = topic_input.strip()
    if not topic:
        st.warning("Enter a topic to research.")
    else:
        st.session_state.topic = topic
        st.session_state.state = None
        state, timings, error = run_pipeline_with_ui(topic)

        if error:
            failed_step, exc, tb = error
            label = dict(STEPS).get(failed_step, "pipeline")
            st.error(f"The {label.lower()} step failed: {exc}")
            with st.expander("Technical details"):
                st.code(tb)
            if state:
                st.info("Partial results from the completed steps are shown below.")

        if state:
            st.session_state.state = state
            st.session_state.timings = timings
            if not error:
                st.session_state.history.append(
                    {
                        "topic": topic,
                        "time": datetime.now().strftime("%H:%M:%S"),
                        "state": state,
                        "timings": timings,
                    }
                )

# --------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------
state = st.session_state.state
if state:
    st.divider()
    st.subheader(st.session_state.topic)

    if st.session_state.timings:
        cols = st.columns(len(STEPS) + 1)
        total = 0.0
        for col, (key, name) in zip(cols, STEPS):
            secs = st.session_state.timings.get(key)
            if secs is not None:
                total += secs
                col.metric(name, f"{secs:.1f}s")
        cols[-1].metric("Total", f"{total:.1f}s")

    tab_report, tab_feedback, tab_search, tab_scraped = st.tabs(
        ["Report", "Critic feedback", "Search results", "Scraped content"]
    )

    with tab_report:
        if state.get("report"):
            st.markdown(as_text(state["report"]))
        else:
            st.info("The report was not generated.")

    with tab_feedback:
        if state.get("feedback"):
            st.markdown(as_text(state["feedback"]))
        else:
            st.info("The critic has not reviewed the report.")

    with tab_search:
        if state.get("search_results"):
            st.markdown(as_text(state["search_results"]))
        else:
            st.info("No search results.")

    with tab_scraped:
        if state.get("scraped_content"):
            st.markdown(as_text(state["scraped_content"]))
        else:
            st.info("No scraped content.")

    if state.get("report"):
        st.divider()
        c1, c2, _ = st.columns([1, 1, 3])
        slug = "".join(c if c.isalnum() else "_" for c in st.session_state.topic)[:40] or "report"
        c1.download_button(
            "Download report (.md)",
            data=full_markdown(st.session_state.topic, state),
            file_name=f"{slug}.md",
            mime="text/markdown",
        )
        c2.download_button(
            "Download report (.txt)",
            data=as_text(state["report"]),
            file_name=f"{slug}.txt",
            mime="text/plain",
        )
