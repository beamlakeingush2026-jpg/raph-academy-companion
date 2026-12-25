from rag.chunking import chunk_pages, split_text
from rag.config import ACADEMY_KB_PATH
from rag.gemini import EMBEDDING_BATCH_SIZE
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


def test_list_documents_orders_newest_first_when_timestamps_match(tmp_path):
    store = StudyStore(tmp_path / "study.sqlite3")
    store.add_document(
        "first.txt",
        [{"text": "First document", "page": None, "embedding": [1.0, 0.0]}],
    )
    store.add_document(
        "newest.txt",
        [{"text": "Newest document", "page": None, "embedding": [1.0, 0.0]}],
    )

    documents = store.list_documents(scope="student")

    assert [document["filename"] for document in documents] == [
        "newest.txt",
        "first.txt",
    ]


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


def test_rag_answer_can_be_limited_to_selected_document(tmp_path):
    class FakeGemini:
        def __init__(self):
            self.prompt = None

        def embed(self, text, task_type):
            return [1.0, 0.0]

        def generate(self, prompt, scope):
            self.prompt = prompt
            return "Answer based on the selected document."

    store = StudyStore(tmp_path / "study.sqlite3")
    store.add_document(
        "first.txt",
        [{
            "text": "First document content.",
            "page": None,
            "embedding": [1.0, 0.0],
        }],
    )
    selected_document_id = store.add_document(
        "new.txt",
        [{
            "text": "New document content.",
            "page": None,
            "embedding": [0.8, 0.6],
        }],
    )
    gemini = FakeGemini()

    answer = StudyRAG(store, gemini).answer(
        "Explain this document.",
        scope="student",
        document_id=selected_document_id,
    )

    assert [source["filename"] for source in answer["sources"]] == ["new.txt"]
    assert "New document content." in gemini.prompt
    assert "First document content." not in gemini.prompt


def test_study_agent_creates_quiz_from_selected_document(tmp_path):
    class FakeGemini:
        def __init__(self):
            self.prompt = None

        def embed(self, text, task_type):
            assert "quiz" in text
            return [1.0, 0.0]

        def generate(self, prompt, scope):
            self.prompt = prompt
            return "Practice questions and answer key."

    store = StudyStore(tmp_path / "study.sqlite3")
    selected_document_id = store.add_document(
        "biology.txt",
        [{
            "text": "Photosynthesis converts light energy into chemical energy.",
            "page": 4,
            "embedding": [1.0, 0.0],
        }],
    )
    gemini = FakeGemini()

    result = StudyRAG(store, gemini).run_study_agent(
        "quiz",
        "Create a quiz about photosynthesis.",
        document_id=selected_document_id,
    )

    assert result["answer"] == "Practice questions and answer key."
    assert result["sources"][0]["filename"] == "biology.txt"
    assert "answer key" in gemini.prompt
    assert "Photosynthesis converts light energy" in gemini.prompt


def test_study_agent_checks_student_answer_using_retrieved_material(tmp_path):
    class FakeGemini:
        def embed(self, text, task_type):
            return [1.0, 0.0]

        def generate(self, prompt, scope):
            assert "Evaluate the student's proposed answer" in prompt
            assert "Question: What does photosynthesis do?" in prompt
            assert "My answer: It creates chemical energy from light." in prompt
            assert "Photosynthesis converts light energy into chemical energy." in prompt
            return "Your answer is correct."

    store = StudyStore(tmp_path / "study.sqlite3")
    store.add_document(
        "biology.txt",
        [{
            "text": "Photosynthesis converts light energy into chemical energy.",
            "page": 4,
            "embedding": [1.0, 0.0],
        }],
    )

    result = StudyRAG(store, FakeGemini()).run_study_agent(
        "check_answer",
        "Question: What does photosynthesis do?\n"
        "My answer: It creates chemical energy from light.",
    )

    assert result["answer"] == "Your answer is correct."
    assert result["sources"][0]["page"] == 4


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
        def embed_many(self, texts, task_type):
            return [[1.0, 0.0] for _ in texts]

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


def test_ingest_batches_embeddings_and_reports_progress(tmp_path):
    class FakeGemini:
        def __init__(self):
            self.batches = []

        def embed_many(self, texts, task_type):
            self.batches.append(texts)
            return [[1.0, 0.0] for _ in texts]

    gemini = FakeGemini()
    store = StudyStore(tmp_path / "study.sqlite3")
    progress = []
    rag = StudyRAG(store, gemini)

    result = rag.ingest(
        "large.txt",
        ("lesson notes " * 5000).encode(),
        progress_callback=lambda completed, total: progress.append((completed, total)),
    )

    assert len(gemini.batches) > 1
    assert all(len(batch) <= EMBEDDING_BATCH_SIZE for batch in gemini.batches)
    assert progress[0] == (0, result["chunk_count"])
    assert progress[-1] == (result["chunk_count"], result["chunk_count"])
    assert sum(map(len, gemini.batches)) == result["chunk_count"]


def test_bundled_academy_source_contains_confirmed_course_information():
    text = ACADEMY_KB_PATH.read_text(encoding="utf-8")
    assert "Current prices: Premiere Pro 3000 birr" in text
    assert "Web Development is not offered at the moment." in text
    assert "[FILL IN]" in text
