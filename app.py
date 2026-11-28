from pathlib import Path
import requests
import streamlit as st

API_BASE = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Google Video Search",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# --- Google Dark Theme Design System ---
st.markdown(
    """
    <style>
    /* Google Dark Theme Core */
    html, body, [data-testid="stAppViewContainer"] {
        background-color: #202124 !important;
        color: #e8eaed !important;
        font-family: Roboto, 'Google Sans', Arial, sans-serif;
    }
    
    /* Hide Streamlit Header & Footer */
    header[data-testid="stHeader"] { display: none; }
    footer { display: none; }
    .block-container { padding-top: 1.5rem !important; padding-bottom: 3rem !important; }

    /* Top Google Nav Bar */
    .google-tabs {
        border-bottom: 1px solid #3c4043;
        display: flex;
        gap: 20px;
        margin-bottom: 1.5rem;
        padding-bottom: 8px;
    }

    /* Google Logo Styling */
    .google-logo-container {
        display: flex;
        justify-content: center;
        align-items: center;
        margin-top: 2rem;
        margin-bottom: 1.5rem;
    }

    /* Google Pill Search Bar Styling */
    div[data-testid="stTextInput"] > div > div > input {
        background-color: #202124 !important;
        color: #e8eaed !important;
        border: 1px solid #5f6368 !important;
        border-radius: 24px !important;
        height: 48px !important;
        padding: 0 24px !important;
        font-size: 16px !important;
        box-shadow: none !important;
        transition: background-color 0.2s, box-shadow 0.2s, border-color 0.2s;
    }
    div[data-testid="stTextInput"] > div > div > input:hover,
    div[data-testid="stTextInput"] > div > div > input:focus {
        background-color: #303134 !important;
        border-color: transparent !important;
        box-shadow: 0 1px 6px rgba(0,0,0,0.6) !important;
    }

    /* Google Result Card */
    .g-result-card {
        background: #202124;
        border: 1px solid #3c4043;
        border-radius: 12px;
        padding: 1.25rem;
        margin-bottom: 1.5rem;
        transition: border-color 0.2s;
    }
    .g-result-card:hover {
        border-color: #5f6368;
    }
    .g-breadcrumb {
        font-size: 12px;
        color: #bdc1c6;
        margin-bottom: 4px;
        display: flex;
        align-items: center;
        gap: 6px;
    }
    .g-title {
        color: #8ab4f8 !important;
        font-size: 20px;
        font-weight: 400;
        text-decoration: none;
        margin-bottom: 6px;
        display: inline-block;
        cursor: pointer;
    }
    .g-title:hover {
        text-decoration: underline;
    }
    .g-key-moment-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background-color: #303134;
        border: 1px solid #5f6368;
        border-radius: 16px;
        padding: 3px 10px;
        font-size: 12px;
        font-weight: 500;
        color: #8ab4f8;
        margin-bottom: 8px;
    }
    .g-snippet {
        color: #bdc1c6;
        font-size: 14px;
        line-height: 1.5;
        margin-bottom: 8px;
    }
    .g-visual {
        background: #282a2c;
        border-left: 3px solid #8ab4f8;
        padding: 6px 12px;
        border-radius: 0 8px 8px 0;
        color: #9aa0a6;
        font-size: 13px;
        margin-top: 6px;
        margin-bottom: 8px;
    }
    .g-match-badge {
        font-size: 11px;
        color: #9aa0a6;
        float: right;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def format_seconds(seconds: float) -> str:
    s = int(seconds)
    hours, rem = divmod(s, 3600)
    mins, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


# --- Tabs: Keep Search & Ingestion 100% Separate ---
tab_search, tab_studio = st.tabs(["🔍 Search Moments", "⚙️ Ingestion Studio"])


# =====================================================================
# TAB 1: GOOGLE-STYLE KEY MOMENTS SEARCH
# =====================================================================
with tab_search:
    # Google Minimal Centered Header
    col_l, col_center, col_r = st.columns([1, 2, 1])
    with col_center:
        st.markdown(
            """
            <div class="google-logo-container">
                <svg height="72" viewBox="0 0 272 92" width="220" xmlns="http://www.w3.org/2000/svg">
                    <path d="M250.17 70.25a22.1 22.1 0 0 0 19-10.54l-6.86-4.49c-3 4.2-7.1 6.6-11.72 6.6a13.6 13.6 0 0 1-11.93-7.23l30.93-13.12a20 20 0 0 0-.84-3.22c-3.69-9.48-10.12-13.8-18.8-13.8-13.24 0-22.25 9.66-22.25 23.03 0 13.67 9.47 22.77 22.47 22.77m-13.5-22.81v-.51c0-8.76 5.03-14.64 12.95-14.64 3.76 0 7.15 1.69 9.44 5.67zM222.91 8.33h-9.22v60.6h9.22zm-37.54 80.24q21.51 0 21.5-24.63V25.77h-8.8v5.37h-.17c-2.75-4.27-7.96-6.68-13.84-6.68-12.7 0-20.44 9.69-20.44 22.6 0 12.86 7.53 22.34 20.78 22.34 6.52 0 11.34-3.72 13.37-6.77h.3v3.94c0 8.67-4.49 13.8-12.82 13.8-5.46 0-9.1-3.01-11.77-8.05l-7.96 3.52c4.2 8.84 10.16 12.73 19.85 12.73m0-27.55c-7.74 0-12.7-5.71-12.7-14.22 0-8.2 4.92-14.13 12.75-14.13s12.65 5.5 12.65 14.09c0 8.68-5.08 14.26-12.7 14.26m-47.95 9.31c13.29 0 22.77-9.73 22.77-23.15 0-13.2-9.35-22.98-22.77-22.98-12.7 0-22.68 9.02-22.68 22.98 0 13.33 9.43 23.15 22.68 23.15m0-8.04c-8.04 0-13.67-6.6-13.67-15.1s5.93-14.95 13.67-14.95c8.17 0 13.67 6.6 13.67 14.94 0 8.64-5.63 15.11-13.67 15.11M88.2 70.33c13.2 0 22.77-9.69 22.77-23.15 0-13.2-9.35-22.98-22.77-22.98-12.7 0-22.68 9.02-22.68 22.98 0 13.33 9.43 23.15 22.68 23.15m0-8.04c-8.04 0-13.67-6.6-13.67-15.1s5.93-14.95 13.67-14.95c8.17 0 13.67 6.6 13.67 14.94 0 8.64-5.63 15.11-13.67 15.11m-56.88 8.04c17.65.17 29.67-11.68 29.67-29.92q.01-2.29-.43-5.08H31.2v8.76h20.6c-1.1 11.47-9.18 17.44-20.27 17.44-12.44 0-21.96-9.35-21.96-22.94 0-13.41 9.1-22.77 21.96-22.77 6.48 0 11.26 2 16.04 6.9l6.14-6.43c-5.38-6.3-13.16-9.31-22.3-9.31C13.7 6.98 0 20.27 0 38.46c0 17.4 13.25 31.7 31.32 31.87" fill="#8ab4f8"></path>
                </svg>
            </div>
            """,
            unsafe_allow_html=True,
        )

        query = st.text_input(
            "Search",
            placeholder="Search moments inside videos (e.g. white glove illustration)",
            label_visibility="collapsed",
        )

    # Search Execution
    if query.strip():
        try:
            with st.spinner(""):
                resp = requests.post(
                    f"{API_BASE}/v1/search",
                    json={"query": query.strip(), "top_k": 4},
                    timeout=10,
                )
                results = resp.json() if resp.status_code == 200 else []
        except Exception as exc:
            st.error(f"Cannot connect to FastAPI: {exc}")
            results = []

        # Results Feed (Google Key Moments Format)
        st.write("")
        col_pad1, col_feed, col_pad2 = st.columns([0.5, 3, 0.5])

        with col_feed:
            if not results:
                st.markdown(
                    f"<p style='color:#bdc1c6;'>Your search - <b>{query}</b> - did not match any indexed moments.</p>",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"<p style='color:#bdc1c6; font-size:13px; margin-bottom:1rem;'>About {len(results)} results retrieved from video timeline vectors</p>",
                    unsafe_allow_html=True,
                )

                for hit in results:
                    start_sec = int(hit["start_time"])
                    end_sec = int(hit["end_time"])
                    time_label = f"{format_seconds(start_sec)} - {format_seconds(end_sec)}"
                    src_url = hit.get("source_url")
                    filename = hit.get("filename", "video.mp4")
                    match_pct = int(hit["score"] * 100)

                    st.markdown('<div class="g-result-card">', unsafe_allow_html=True)
                    col_vid, col_desc = st.columns([1.1, 1.9], gap="medium")

                    # 1. Embedded Player (Auto-cued to exact second)
                    with col_vid:
                        if src_url and ("youtube.com" in src_url or "youtu.be" in src_url):
                            st.video(src_url, start_time=start_sec)
                        else:
                            local_file = Path(filename)
                            if local_file.exists():
                                st.video(str(local_file), start_time=start_sec)
                            else:
                                st.info(f"📹 {filename}\n\nKey Moment starts at **{time_label}**")

                    # 2. Key Moments Text Block
                    with col_desc:
                        domain = "youtube.com" if src_url else "local-library"
                        st.markdown(
                            f"""
                            <div class="g-breadcrumb">
                                <svg width="14" height="14" viewBox="0 0 24 24" fill="#bdc1c6"><path d="M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2zm-1 14H9V8h2v8zm4 0h-2V8h2v8z"/></svg>
                                {domain} &rsaquo; {filename}
                                <span class="g-match-badge">{match_pct}% relevance</span>
                            </div>
                            <div class="g-title">{hit['topic']}</div>
                            <div>
                                <span class="g-key-moment-pill">
                                    <svg width="12" height="12" viewBox="0 0 24 24" fill="#8ab4f8"><path d="M12 2C6.5 2 2 6.5 2 12s4.5 10 10 10 10-4.5 10-10S17.5 2 12 2zm4.2 14.2L11 13V7h1.5v5.2l4.5 2.7-.8 1.3z"/></svg>
                                    Key Moment: {time_label}
                                </span>
                            </div>
                            <div class="g-snippet">{hit['summary']}</div>
                            """,
                            unsafe_allow_html=True,
                        )

                        if hit.get("visual_context"):
                            st.markdown(
                                f"<div class='g-visual'>👁️ <b>On-Screen:</b> {hit['visual_context']}</div>",
                                unsafe_allow_html=True,
                            )

                        with st.expander("📄 Spoken transcript at this moment"):
                            st.write(hit["transcript"])

                    st.markdown("</div>", unsafe_allow_html=True)


# =====================================================================
# TAB 2: INGESTION STUDIO (KEPT 100% SEPARATE)
# =====================================================================
with tab_studio:
    st.subheader("⚙️ Video Ingestion Studio")
    st.caption("Submit new videos to the asynchronous queue for CV/OCR, GPU STT, and topic vectorization.")

    c1, c2 = st.columns([1, 1], gap="large")

    with c1:
        st.markdown("#### 📥 Queue New Videos")
        urls_raw = st.text_area(
            "Video URLs (one per line):",
            placeholder="https://www.youtube.com/watch?v=...\nhttps://www.youtube.com/watch?v=...",
            height=130,
        )

        col_a, col_b = st.columns(2)
        with col_a:
            enable_ocr = st.checkbox("Run Smart CV/OCR", value=True)
        with col_b:
            use_batch = st.checkbox("Gemini Batch API (50% cheaper)", value=False)

        if st.button("🚀 Enqueue Batch Processing", type="primary"):
            url_list = [u.strip() for u in urls_raw.splitlines() if u.strip()]
            if not url_list:
                st.warning("Please provide at least one URL.")
            else:
                try:
                    payload = {
                        "urls": url_list,
                        "enable_ocr": enable_ocr,
                        "use_gemini_batch_api": use_batch,
                        "max_frames_per_hour": 50,
                    }
                    resp = requests.post(f"{API_BASE}/v1/jobs/urls", json=payload, timeout=10)
                    if resp.status_code == 202:
                        job_data = resp.json()
                        st.session_state["active_job_id"] = job_data["job_id"]
                        st.success(f"Job enqueued: `{job_data['job_id']}`")
                    else:
                        st.error(resp.text)
                except Exception as exc:
                    st.error(f"Failed to submit: {exc}")

    with c2:
        st.markdown("#### 📊 Queue Monitor & Admin")
        active_id = st.session_state.get("active_job_id")

        if active_id:
            try:
                poll = requests.get(f"{API_BASE}/v1/jobs/{active_id}", timeout=5).json()
                st.write(f"**Tracking Job:** `{active_id}`")
                st.progress(poll.get("progress_percent", 0) / 100.0)
                st.write(f"**Status:** `{poll.get('status')}` | **Stage:** `{poll.get('stage')}`")

                if poll.get("status") == "completed":
                    st.success("✅ Complete! You can now search these video moments in Tab 1.")
                elif poll.get("status") == "failed":
                    st.error(f"❌ Error: {poll.get('error_message')}")
            except Exception:
                st.caption("Waiting for worker update...")

        st.markdown("---")
        st.markdown("#### 🗑️ Reset Database")
        st.caption("Wipes Qdrant vector index and SQLite jobs table for a fresh test.")
        if st.button("Reset Everything", type="secondary"):
            try:
                r = requests.post(f"{API_BASE}/v1/reset", timeout=5)
                if r.status_code == 200:
                    st.success("Clean reset complete!")
            except Exception as e:
                st.error(f"Reset failed: {e}")