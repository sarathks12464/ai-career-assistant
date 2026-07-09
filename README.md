\# AI Career Assistant



An AI-powered career assistant that helps job seekers understand how well their resume matches a job description — combining a traditional ML scoring pipeline with a conversational RAG (Retrieval-Augmented Generation) assistant.



The system has two components working together:

\- \*\*ML Pipeline\*\*: Extracts structured features from resume/JD text (skill overlap, experience match, education level, certifications) and predicts a match score using an XGBoost model trained on a labeled resume-ranking dataset.

\- \*\*RAG Pipeline\*\*: Lets users ask natural-language questions about their match ("What skills am I missing?", "Why is my score low?") — answered by Gemini, grounded strictly in the user's own resume and job description via ChromaDB vector retrieval, with section-level source attribution.



Built with Python, Streamlit, ChromaDB, LangChain, Sentence Transformers, and the Gemini API.



\## Features



\- Resume/JD text parsing into structured sections (skills, experience, education, certifications, projects)

\- XGBoost-based match score prediction

\- Chunked, embedded, and vector-stored document sections (ChromaDB)

\- RAG-powered chat: ask questions about your match, grounded only in your own documents

\- Section-level source attribution ("According to your Experience section...")



\## Project Structure



\\```

AI\_Career\_Assistant/

├── ml/                  # ML pipeline: cleaning, features, training, prediction

├── rag/                 # RAG pipeline: chunking, embedding, retrieval, generation

├── models/               # Trained model + supporting data

├── chroma\_db/            # Persisted vector store (generated at runtime)

└── app.py                # Streamlit UI

\\```



\## Setup



1\. Clone the repo:

&#x20;  \\```bash

&#x20;  git clone https://github.com/YOUR\_USERNAME/ai-career-assistant.git

&#x20;  cd ai-career-assistant

&#x20;  \\```



2\. Create a virtual environment and install dependencies:

&#x20;  \\```bash

&#x20;  python -m venv venv

&#x20;  venv\\Scripts\\activate

&#x20;  pip install -r requirements.txt

&#x20;  \\```



3\. Add your Gemini API key — create a `.env` file in the project root:

&#x20;  \\```

&#x20;  GEMINI\_API\_KEY=your\_key\_here

&#x20;  \\```

&#x20;  Get a key at \[Google AI Studio](https://aistudio.google.com/apikey).



4\. Run the app:

&#x20;  \\```bash

&#x20;  streamlit run app.py

&#x20;  \\```



\## Known Limitations



\- The trained model's engineered features correlate weakly with the dataset's match labels (R² ≈ 0.20) — even strong, skill-complete matches typically score in the 60-75% range after calibration. This is a property of the training dataset's labels, not a bug in the feature engineering. The RAG chat layer is used to give users honest, qualitative context around the numeric score.

\- Section-header detection relies on a fixed list of known header variants — resumes with unusual headers may return empty sections.

\- Company/experience extraction assumes a fairly standard resume block structure (job title → company → dates).


