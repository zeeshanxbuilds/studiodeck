# StudioDeck

> **Status:** Early Development (Pre-Alpha) — Currently in the planning and initial build phase.

AI-powered photo indexing, face-matching, and fast client delivery suite for photography studios.

## Planned Features
- **Local Photo Indexing:** Scan event folders and generate face embeddings in a local vector database.
- **Fast Face Matching:** Find all photos of a specific person from thousands of event shots in seconds.
- **Automated Sorting & Export:** Group matched photos into ready-to-deliver folders.
- **Modular Core:** Decoupled AI engine (`core/`) so the same matching pipeline can power the desktop app now and cloud delivery later.

## Project Structure
```text
studiodeck/
├── core/             # Face detection, embeddings, and vector search
├── desktop/          # Python desktop UI
├── requirements.txt  # Python dependencies
└── .env.example      # Sample config (never commit real .env)
```

## Local Setup
```bash
git clone [https://github.com/zeeshanxbuilds/studiodeck.git](https://github.com/zeeshanxbuilds/studiodeck.git)
cd studiodeck
python -m venv .venv

# Activate virtual environment
# Linux/macOS:
source .venv/bin/activate
# Windows:
.venv\Scripts\activate

pip install -r requirements.txt
```

## Development Rules
- Create a new branch for each feature (`feat/face-search`, `feat/desktop-ui`) instead of pushing directly to `main`.
- Never commit model weights (`.onnx`, `.pt`, `.h5`), local vector databases, or test photos.
- SHAMEER DO follow this rule after cloning this repo make a new branch named Testing ya phir prototype ya dev ky name sy branch banao us per test karo and jab sahi ho to main branch ky liy PR push kar dyna ( balky abhi new branch bana kar usy push kar do taky ma code dekh sakon )
