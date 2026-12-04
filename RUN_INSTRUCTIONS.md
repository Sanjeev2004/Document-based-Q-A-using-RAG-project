# Run

Commands assume the repository root and an activated virtual environment. See `README.md` for what each step does and for the environment variables.

```bash
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and set `HUGGINGFACE_API_KEY` before any step that calls the chat model.

```bash
python health_check.py --skip-llm
python -m src.ingestion data/SANJEEV_KUMAR_2K22CO408.pdf
streamlit run app.py
```

With a real token:

```bash
python health_check.py
```

Tests and lint:

```bash
pip install -r requirements-dev.txt
ruff check .
pytest -q
```

Retrieval labels, after the index exists and you have replaced the placeholder keyword:

```bash
python -m src.evaluate data/eval_questions.example.json --validate-only
python -m src.evaluate data/eval_questions.example.json
```

On Windows, `install.ps1` or `install.bat` installs `requirements.txt`. Activate the virtual environment first. If the browser does not open, use `http://localhost:8501`.
