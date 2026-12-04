from streamlit.testing.v1 import AppTest


class _FakeGenerator:
    def __init__(self):
        self.filters = []

    def answer_question(self, question, source_filter=None):
        self.filters.append(source_filter)
        return {
            "answer": "The duration is 12 months.",
            "source_documents": [
                {
                    "page_content": "The contract duration is 12 months.",
                    "metadata": {"source": "contract.pdf", "page": 2, "score": 0.912},
                }
            ],
        }


def _button(app, label):
    return next(button for button in app.button if button.label == label)


def test_question_before_engine_warns():
    app = AppTest.from_file("app.py", default_timeout=30)
    app.run()
    app.text_input[0].set_value("What is the duration?")
    _button(app, "Get Answer").click()
    app.run()
    assert any("Start the engine first" in warning.value for warning in app.warning)


def test_latest_files_option_does_not_search_when_nothing_was_uploaded():
    app = AppTest.from_file("app.py", default_timeout=30)
    app.session_state["rag_generator"] = _FakeGenerator()
    app.session_state["latest_ingested_sources"] = []
    app.run()
    app.text_input[0].set_value("What is the duration?")
    _button(app, "Get Answer").click()
    app.run()
    assert any("No files have been ingested" in warning.value for warning in app.warning)
    assert app.markdown == [] or all("Answer" not in item.value for item in app.markdown)


def test_answer_shows_rerank_score_and_passes_the_filename_filter():
    app = AppTest.from_file("app.py", default_timeout=30)
    generator = _FakeGenerator()
    app.session_state["rag_generator"] = generator
    app.session_state["latest_ingested_sources"] = ["contract.pdf"]
    app.run()
    app.text_input[0].set_value("What is the duration?")
    _button(app, "Get Answer").click()
    app.run()

    assert generator.filters == [["contract.pdf"]]
    visible = [item.value for item in list(app.markdown) + list(app.text)]
    assert any("12 months" in value for value in visible)
    assert [expander.label for expander in app.expander] == [
        "1. contract.pdf (page 2), rerank 0.912"
    ]
