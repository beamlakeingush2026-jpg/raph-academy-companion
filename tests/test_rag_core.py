from rag.chunking import chunk_pages, split_text
from rag.config import ACADEMY_KB_PATH
from rag.pipeline import StudyRAG
from rag.parsing import extract_pages
from rag.store import StudyStore, cosine_similarity


def test_split_text_creates_overlapping_chunks():
    text = "word " * 500
    chunks = split_text(text, chunk_size=300, overlap=50)
    assert len(chunks) > 1
    assert chunks[0][-40:] in chunks[1]


def test_chunk_pages_preserves_page_metadata():
    chunks = chunk_pages([{"text": "Course notes", "page": 7}])
    assert chunks == [{"text": "Course notes", "page": 7}]


def test_cosine_similarity():
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == 1.0
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == 0.0
    assert cosine_similarity([1.0], [1.0, 0.0]) == 0.0


def test_sqlite_search_returns_most_relevant_and_delete_cascades(tmp_path):
    store = StudyStore(tmp_path / "study.sqlite3")
    doc_id = store.add_document(
        "notes.txt",
        [
            {"text": "Relevant algebra note", "page": 2, "embedding": [1.0, 0.0]},
            {"text": "Unrelated biology note", "page": 3, "embedding": [0.0, 1.0]},
        ],
    )
    result = store.search([0.9, 0.1], scope="student", limit=1)
    assert result[0]["text"] == "Relevant algebra note"
    assert result[0]["filename"] == "notes.txt"
    assert store.delete_document(doc_id, scope="student") is True
    assert store.search([0.9, 0.1], scope="student") == []


def test_empty_document_is_not_saved(tmp_path):
    store = StudyStore(tmp_path / "study.sqlite3")
    try:
        store.add_document("empty.txt", [])
    except ValueError as exc:
        assert "no text chunks" in str(exc)
    else:
        raise AssertionError("Expected empty documents to be rejected")


def test_txt_parser():
    pages = extract_pages("lecture.txt", b"Vectors and matrices")
    assert pages == [{"text": "Vectors and matrices", "page": None}]


def test_rag_answer_uses_retrieved_excerpt_and_source(tmp_path):
    class FakeGemini:
        def __init__(self):
            self.prompt = None

        def embed(self, text, task_type):
            return [1.0, 0.0]

        def generate(self, prompt, scope):
            self.prompt = prompt
            return "A vector has magnitude and direction. [lecture.txt]"

    store = StudyStore(tmp_path / "study.sqlite3")
    store.add_document(
        "lecture.txt",
        [{
            "text": "A vector has magnitude and direction.",
            "page": None,
            "embedding": [1.0, 0.0],
        }],
    )
    gemini = FakeGemini()
    answer = StudyRAG(store, gemini).answer(
        "What is a vector?", scope="student"
    )
    assert answer["answer"].startswith("A vector")
    assert answer["sources"][0]["filename"] == "lecture.txt"
    assert "A vector has magnitude and direction." in gemini.prompt


def test_rag_reports_no_uploaded_sources(tmp_path):
    class FakeGemini:
        def embed(self, text, task_type):
            return [1.0, 0.0]

        def generate(self, prompt, scope):
            raise AssertionError("Generation should not run without sources")

    result = StudyRAG(
        StudyStore(tmp_path / "study.sqlite3"),
        FakeGemini(),
    ).answer("What is a vector?", scope="student")
    assert result["sources"] == []
    assert "couldn't find" in result["answer"]


def test_retrieval_scopes_are_separate(tmp_path):
    store = StudyStore(tmp_path / "study.sqlite3")
    store.add_document(
        "academy.txt",
        [{"text": "Academy information", "page": None, "embedding": [1.0, 0.0]}],
        scope="academy",
    )
    store.add_document(
        "student.txt",
        [{"text": "Student notes", "page": None, "embedding": [1.0, 0.0]}],
        scope="student",
    )
    academy_hits = store.search([1.0, 0.0], scope="academy")
    student_hits = store.search([1.0, 0.0], scope="student")
    assert [item["filename"] for item in academy_hits] == ["academy.txt"]
    assert [item["filename"] for item in student_hits] == ["student.txt"]


def test_academy_ingestion_drops_unconfirmed_lines(tmp_path):
    class FakeGemini:
        def embed(self, text, task_type):
            return [1.0, 0.0]

    store = StudyStore(tmp_path / "study.sqlite3")
    rag = StudyRAG(store, FakeGemini())
    rag.ingest(
        "academy.txt",
        b"Courses are online.\nBank account: [FILL IN]\nPolicy: [CONFIRM]",
        scope="academy",
    )
    saved = store.search([1.0, 0.0], scope="academy")
    assert len(saved) == 1
    assert "online" in saved[0]["text"]
    assert "[FILL IN]" not in saved[0]["text"]
    assert "[CONFIRM]" not in saved[0]["text"]


def test_bundled_academy_source_contains_confirmed_course_information():
    text = ACADEMY_KB_PATH.read_text(encoding="utf-8")
    assert "Current prices: Premiere Pro 3000 birr" in text
    assert "Web Development is not offered at the moment." in text
    assert "[FILL IN]" in text
