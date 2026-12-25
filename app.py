import os
from pathlib import Path

import streamlit as st

from rag.config import ACADEMY_KB_PATH, DATABASE_PATH, GEMINI_API_KEY
from rag.gemini import GeminiAPIError, GeminiClient
from rag.pipeline import StudyRAG
from rag.store import StudyStore


LOGO_PATH = Path(__file__).resolve().parent / "assets" / "raphia_logo.png"


def _switch_chat_space(chat_space: str) -> None:
    st.session_state["chat_space"] = chat_space


st.set_page_config(
    page_title="Raphia Academy Learning Companion",
    page_icon="📚",
    layout="wide",
)

st.markdown(
    """
    <style>
    :root {
        --primary-color: #005b4f;
        --raphia-green: #005b4f;
        --raphia-paper: #ffffff;
        --raphia-line: rgba(0,91,79,.24);
        --raphia-muted: rgba(0,91,79,.7);
    }
    [data-testid="stAppViewContainer"] {
        background: var(--raphia-paper);
        color: var(--raphia-green);
    }
    [data-testid="stHeader"] {
        background: transparent;
    }
    [data-testid="stMainBlockContainer"] {
        max-width: 1160px;
        padding-top: 2rem;
        padding-bottom: 4rem;
    }
    [data-testid="stSidebar"] {
        background: var(--raphia-green);
        border-right: 1px solid var(--raphia-line);
    }
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
        gap: 0.9rem;
    }
    .raphia-hero {
        padding: .3rem 0 1.65rem;
        margin-bottom: 1.2rem;
        border-bottom: 1px solid var(--raphia-line);
        color: var(--raphia-green);
        background: transparent;
    }
    .raphia-hero-top, .raphia-hero-bottom {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
    }
    .raphia-kicker {
        color: var(--raphia-green);
        font-size: .73rem;
        font-weight: 800;
        letter-spacing: .16em;
        text-transform: uppercase;
    }
    .raphia-pill {
        color: var(--raphia-green);
        font-size: .72rem;
        font-weight: 800;
        letter-spacing: .06em;
    }
    .raphia-hero h1 {
        max-width: 760px;
        margin: .75rem 0 .45rem;
        color: var(--raphia-green);
        font-size: clamp(2rem, 4vw, 3.1rem);
        font-weight: 750;
        letter-spacing: -.045em;
        line-height: 1.08;
    }
    .raphia-hero p {
        max-width: 680px;
        margin: 0;
        color: var(--raphia-muted);
        font-size: 1rem;
        line-height: 1.65;
    }
    .raphia-hero-bottom {
        justify-content: flex-start;
        flex-wrap: wrap;
        margin-top: 1.2rem;
        color: var(--raphia-muted);
        font-size: .78rem;
    }
    .raphia-step {
        padding: 0;
        color: var(--raphia-green);
        font-weight: 650;
    }
    .raphia-section-label {
        margin: 1.7rem 0 .55rem;
        color: var(--raphia-green);
        font-size: .72rem;
        font-weight: 800;
        letter-spacing: .14em;
        text-transform: uppercase;
    }
    [data-testid="stRadio"] > label {
        color: var(--raphia-green);
        font-weight: 700;
    }
    [data-testid="stRadio"] div[role="radiogroup"] {
        gap: .55rem;
    }
    [data-testid="stRadio"] div[role="radiogroup"] label {
        padding: .45rem .25rem;
        border: 0;
        border-radius: 0;
        background: transparent;
    }
    [data-testid="stRadio"] input[type="radio"] {
        accent-color: var(--raphia-green);
    }
    [data-testid="stAlert"] {
        border-radius: 0;
        border: 0;
        border-left: 3px solid var(--raphia-green);
        background: var(--raphia-paper);
        padding-left: .8rem;
    }
    [data-testid="stAlert"] p {
        color: var(--raphia-green);
    }
    [data-testid="stAlert"] svg {
        color: var(--raphia-green) !important;
        fill: var(--raphia-green) !important;
    }
    [data-testid="stChatMessage"] {
        padding: .85rem 1rem;
        border: 0;
        border-left: 2px solid var(--raphia-line);
        border-radius: 0;
        background: transparent;
        box-shadow: none;
    }
    [data-testid="stChatInput"] {
        border: 0;
        border-bottom: 2px solid var(--raphia-line);
        border-radius: 0;
        background: transparent;
        box-shadow: none;
    }
    [data-testid="stChatInput"]:focus-within {
        border-bottom-color: var(--raphia-green);
        box-shadow: none;
    }
    [data-testid="stFileUploader"] section {
        border: 0;
        border-bottom: 1px dashed rgba(255,255,255,.42);
        border-radius: 0;
        background: transparent;
    }
    [data-testid="stButton"] button {
        border-radius: 11px;
        font-weight: 650;
    }
    [data-testid="stBaseButton-primary"] {
        border-color: var(--raphia-green) !important;
        color: #fff !important;
        background: var(--raphia-green) !important;
    }
    [data-testid="stBaseButton-primary"]:hover {
        border-color: var(--raphia-green) !important;
        background: var(--raphia-green) !important;
        opacity: .86;
    }
    [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
        color: #fff;
        letter-spacing: -.02em;
    }
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
        color: #fff;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label {
        padding: .35rem 0;
        border: 0;
        border-radius: 0;
        color: #fff;
        background: transparent;
    }
    [data-testid="stSidebar"] [data-testid="stFileUploader"] section {
        border: 1px dashed rgba(255,255,255,.45);
        background: rgba(255,255,255,.08);
    }
    [data-testid="stSidebar"] [data-testid="stFileUploader"] small,
    [data-testid="stSidebar"] [data-testid="stFileUploader"] span {
        color: #fff;
    }
    [data-testid="stSidebar"] [data-testid="stButton"] button {
        border: 0;
        border-radius: 0;
        color: #fff;
        background: transparent;
    }
    .raphia-footer {
        margin-top: 2.5rem;
        padding-top: 1rem;
        border-top: 1px solid var(--raphia-line);
        color: var(--raphia-muted);
        font-size: .77rem;
        text-align: center;
    }
    @media (max-width: 700px) {
        .raphia-hero { padding: .2rem 0 1.3rem; }
        .raphia-hero-top { align-items: flex-start; flex-direction: column; }
        .raphia-hero-bottom { gap: .45rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

logo_column, heading_column = st.columns([0.75, 5], vertical_alignment="center")
with logo_column:
    st.image(str(LOGO_PATH), width=86)
with heading_column:
    st.markdown(
        """
        <section class="raphia-hero">
          <div class="raphia-hero-top">
            <span class="raphia-kicker">Raphia Academy · Learning Companion</span>
            <span class="raphia-pill">GEMINI · SOURCE-GROUNDED</span>
          </div>
          <h1>Make every lesson clearer.</h1>
          <p>Get trusted Academy information or study from your own course materials. Sources stay separate and easy to review.</p>
          <div class="raphia-hero-bottom">
            <span class="raphia-step">01 &nbsp; Academy information</span>
            <span>·</span>
            <span class="raphia-step">02 &nbsp; Your study materials</span>
            <span>·</span>
            <span class="raphia-step">03 &nbsp; Ask and learn</span>
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )

api_key = os.getenv("GEMINI_API_KEY", GEMINI_API_KEY).strip()
if not api_key:
    st.warning(
        "Preview mode — add GEMINI_API_KEY to the local `.env` file to enable "
        "document indexing and chat. Keep the key private."
    )
else:
    st.success("Gemini API key is configured.")

store = StudyStore(DATABASE_PATH)
rag = StudyRAG(store, GeminiClient(api_key=api_key)) if api_key else None

if "messages_by_scope" not in st.session_state:
    st.session_state.messages_by_scope = {"academy": [], "student": []}

with st.sidebar:
    st.markdown("## Knowledge library")
    st.caption(
        "Official Academy information is included with the app. Upload only your "
        "own study materials."
    )
    st.caption(
        "Academy information and your personal study files are kept separate."
    )
    bundled_source_loaded = any(
        document["filename"] == ACADEMY_KB_PATH.name
        for document in store.list_documents(scope="academy")
    )
    if (
        not bundled_source_loaded
        and rag is not None
        and not st.session_state.get("academy_auto_load_attempted", False)
    ):
        st.session_state["academy_auto_load_attempted"] = True
        try:
            with st.spinner("Preparing official Academy information..."):
                result = rag.ingest(
                    ACADEMY_KB_PATH.name,
                    ACADEMY_KB_PATH.read_bytes(),
                    scope="academy",
                )
            st.success(
                f"Official Academy information is ready "
                f"({result['chunk_count']} sections)."
            )
            st.rerun()
        except (GeminiAPIError, OSError, ValueError) as exc:
            st.error(f"Could not prepare the bundled Academy source: {exc}")

    bundled_source_loaded = any(
        document["filename"] == ACADEMY_KB_PATH.name
        for document in store.list_documents(scope="academy")
    )
    if not bundled_source_loaded:
        if rag is None:
            st.caption(
                "The bundled Academy source will be prepared automatically after "
                "GEMINI_API_KEY is configured."
            )
        else:
            st.caption(
                "The bundled Academy source could not be prepared automatically. "
                "You can retry below."
            )
        if st.button(
            "Retry Academy setup",
            type="primary",
            disabled=rag is None,
        ):
            try:
                with st.spinner("Creating embeddings for official Academy information..."):
                    result = rag.ingest(
                        ACADEMY_KB_PATH.name,
                        ACADEMY_KB_PATH.read_bytes(),
                        scope="academy",
                    )
                st.success(
                    f"Loaded {result['chunk_count']} official knowledge chunks."
                )
                st.rerun()
            except (GeminiAPIError, OSError, ValueError) as exc:
                st.error(f"Could not load the bundled Academy source: {exc}")

    uploaded_file = st.file_uploader(
        "Upload your course material",
        type=["pdf", "docx", "pptx", "txt"],
        help=(
            "Your files are indexed in local SQLite and kept separate from official "
            "Academy information."
        ),
    )
    if uploaded_file and st.button(
        "Index document",
        type="primary",
        disabled=rag is None,
    ):
        progress_bar = st.progress(0, text="Preparing document...")
        try:
            with st.spinner("Extracting text and creating Gemini embeddings..."):
                result = rag.ingest(
                    uploaded_file.name,
                    uploaded_file.getvalue(),
                    scope="student",
                    progress_callback=lambda completed, total: progress_bar.progress(
                        completed / total,
                        text=f"Creating embeddings: {completed}/{total} chunks",
                    ),
                )
            st.success(
                f"Indexed {result['chunk_count']} chunks from {uploaded_file.name}."
            )
            st.session_state["selected_study_document_id"] = result["document_id"]
            st.session_state["chat_space"] = "My course materials"
        except (GeminiAPIError, ValueError) as exc:
            st.error(str(exc))
        finally:
            progress_bar.empty()

    st.subheader("Indexed documents")
    documents = store.list_documents()
    if not documents:
        st.caption("Your library is empty. Add a source above to get started.")
    for document in documents:
        left, right = st.columns([4, 1])
        kind = "Academy" if document["scope"] == "academy" else "Study"
        left.write(
            f"**{kind}:** {document['filename']} · {document['chunk_count']} chunks"
        )
        is_bundled_academy_source = (
            document["scope"] == "academy"
            and document["filename"] == ACADEMY_KB_PATH.name
        )
        if not is_bundled_academy_source and right.button(
            "Remove", key=f"delete-{document['id']}"
        ):
            store.delete_document(document["id"], scope=document["scope"])
            st.rerun()

    if st.button("Clear conversation"):
        st.session_state.messages_by_scope = {"academy": [], "student": []}
        st.rerun()

st.markdown('<div class="raphia-section-label">Choose your learning space</div>', unsafe_allow_html=True)
mode = st.radio(
    "Chat space",
    ["About Raphia Academy", "My course materials"],
    horizontal=True,
    captions=[
        "Courses, policies, and official information",
        "Explanations grounded in your own notes",
    ],
    key="chat_space",
)
scope = "academy" if mode == "About Raphia Academy" else "student"
scope_documents = store.list_documents(scope=scope)
academy_documents = (
    scope_documents if scope == "academy" else store.list_documents(scope="academy")
)
student_documents = (
    scope_documents if scope == "student" else store.list_documents(scope="student")
)
selected_study_document_id = None
if scope == "student":
    student_document_ids = [document["id"] for document in student_documents]
    if st.session_state.get("selected_study_document_id") not in student_document_ids:
        st.session_state["selected_study_document_id"] = (
            student_document_ids[0] if student_document_ids else None
        )
    if student_documents:
        documents_by_id = {document["id"]: document for document in student_documents}
        selected_study_document_id = st.selectbox(
            "Study source",
            options=[None, *student_document_ids],
            format_func=lambda document_id: (
                "All study materials"
                if document_id is None
                else documents_by_id[document_id]["filename"]
            ),
            key="selected_study_document_id",
        )
        st.caption(
            "New uploads are selected automatically. Choose All study materials "
            "to search across every uploaded file."
        )
    else:
        st.session_state["selected_study_document_id"] = None
if scope == "academy" and not scope_documents:
    if student_documents:
        st.info(
            "Your uploaded files are in **My course materials**."
        )
    else:
        st.info(
            "The bundled official Academy information is being prepared. Configure "
            "GEMINI_API_KEY to enable automatic setup, then reload the app."
        )
elif scope == "academy":
    st.caption("Answers in this space are grounded in official Academy information.")
elif scope == "student" and not scope_documents:
    if academy_documents:
        st.info(
            "Official information is available in **About Raphia Academy**."
        )
    else:
        st.info("Upload your course notes under **My study materials** to begin tutoring.")

if scope == "academy" and student_documents:
    st.button(
        "Switch to My course materials",
        key="switch-to-student",
        on_click=_switch_chat_space,
        args=("My course materials",),
    )
elif scope == "student" and academy_documents:
    st.button(
        "Switch to About Raphia Academy",
        key="switch-to-academy",
        on_click=_switch_chat_space,
        args=("About Raphia Academy",),
    )

message_scope = scope
if scope == "student":
    message_scope = f"student:{selected_study_document_id or 'all'}"
messages = st.session_state.messages_by_scope.setdefault(message_scope, [])
for message in messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Retrieved sources"):
                for source in message["sources"]:
                    location = f" · page/slide {source['page']}" if source["page"] else ""
                    st.caption(
                        f"{source['filename']}{location} · relevance {source['score']:.3f}"
                    )
                    st.write(source["text"])

if scope == "student":
    with st.expander("Study Agent — explain, summarize, quiz, or check an answer"):
        st.caption(
            "The agent searches your selected course material, performs the chosen "
            "study task, and cites the supporting sources."
        )
        task_labels = {
            "explain": "Explain a topic",
            "summarize": "Summarize a topic",
            "quiz": "Create a practice quiz",
            "check_answer": "Check my answer",
        }
        with st.form("study_agent_form"):
            agent_task = st.selectbox(
                "Choose a study task",
                options=list(task_labels),
                format_func=lambda task: task_labels[task],
            )
            agent_request = st.text_area(
                "Topic, or question and your answer",
                placeholder=(
                    "For answer checking, include both the original question "
                    "and your answer."
                ),
            )
            run_agent = st.form_submit_button(
                "Run study agent",
                type="primary",
                disabled=rag is None or not student_documents,
            )
        if run_agent:
            try:
                with st.spinner("The study agent is searching your material..."):
                    agent_result = rag.run_study_agent(
                        agent_task,
                        agent_request,
                        document_id=selected_study_document_id,
                    )
                st.markdown(agent_result["answer"])
                if agent_result["sources"]:
                    with st.expander("Study-agent sources"):
                        for source in agent_result["sources"]:
                            location = (
                                f" · page/slide {source['page']}" if source["page"] else ""
                            )
                            st.caption(f"{source['filename']}{location}")
                            st.write(source["text"])
            except (GeminiAPIError, ValueError) as exc:
                st.error(str(exc))

with st.expander("Create a picture with Gemini"):
    st.caption(
        "Image generation is separate from document Q&A. Some free-tier keys have "
        "no image quota; paid Gemini API usage may incur charges."
    )
    with st.form("image_generation_form"):
        image_prompt = st.text_area(
            "Describe the picture",
            placeholder="A cinematic illustration of ...",
        )
        generate_image = st.form_submit_button(
            "Generate picture",
            type="primary",
            disabled=rag is None,
        )
    if generate_image:
        if rag is None:
            st.error("Add GEMINI_API_KEY to enable image generation.")
        else:
            try:
                with st.spinner("Generating your picture with Gemini..."):
                    image_bytes, image_mime_type = rag.gemini.generate_image(
                        image_prompt
                    )
                st.session_state["generated_image"] = {
                    "bytes": image_bytes,
                    "mime_type": image_mime_type,
                    "prompt": image_prompt.strip(),
                }
            except (GeminiAPIError, ValueError) as exc:
                st.error(str(exc))

    generated_image = st.session_state.get("generated_image")
    if generated_image:
        st.image(
            generated_image["bytes"],
            caption=generated_image["prompt"],
            use_container_width=True,
        )
        extension = {
            "image/png": "png",
            "image/jpeg": "jpg",
            "image/webp": "webp",
        }.get(generated_image["mime_type"], "png")
        st.download_button(
            "Download picture",
            data=generated_image["bytes"],
            file_name=f"raphia-generated.{extension}",
            mime=generated_image["mime_type"],
            key="download-generated-image",
        )

question = st.chat_input(
    (
        "Ask about Raphia Academy"
        if scope == "academy"
        else "Ask about your uploaded course materials"
    ),
    disabled=rag is None,
)
if question:
    messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching your materials and asking Gemini..."):
                answer = rag.answer(
                    question,
                    scope=scope,
                    history=messages[:-1],
                    document_id=(
                        selected_study_document_id if scope == "student" else None
                    ),
                )
            st.markdown(answer["answer"])
            if answer["sources"]:
                with st.expander("Retrieved sources"):
                    for source in answer["sources"]:
                        location = f" · page/slide {source['page']}" if source["page"] else ""
                        st.caption(
                            f"{source['filename']}{location} · relevance {source['score']:.3f}"
                        )
                        st.write(source["text"])
            messages.append({
                "role": "assistant",
                "content": answer["answer"],
                "sources": answer["sources"],
            })
        except (GeminiAPIError, ValueError) as exc:
            st.error(str(exc))

st.markdown(
    '<div class="raphia-footer">Raphia Academy Learning Companion · Answers grounded in your selected sources</div>',
    unsafe_allow_html=True,
)
