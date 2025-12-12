🎓 Multi-Agent College Assistant (CrewAI + Groq + RAG + Streamlit)

This project is a Multi-Agent AI Assistant designed for academic and technical support in a college environment.
It uses CrewAI, Groq LLM, RAG (Retrieval-Augmented Generation), and Streamlit to create an intelligent chatbot with domain-specific delegation.


🚀 Features
🧠 1. Router Agent (Query Classifier)

A dedicated agent that analyzes the user's question and routes it to the correct expert agent:

Query Type	Routed To
Academic (syllabus, exams, results)	🎓 Student Agent
Support (login, fees, portal, ID card)	🛠 Support Agent

The router returns exactly one word:
STUDENT or SUPPORT


🎓 2. Student Agent (Academic Assistant + RAG Tool)

Handles all academic-related queries using:

Retrieval-Augmented Generation (ChromaDB)

Groq LLM fallback when RAG has no answer

Examples it handles:

Syllabus

Exam timetable

Results

Attendance rules

Re-exam fees


🛠 3. Support Agent (Technical/Portal Assistance + RAG Tool)

Handles all support-related queries using:

RAG retrieval from the same knowledge base

Groq LLM fallback

Troubleshooting logic for portal + admin issues

Examples it handles:

Login help

Password reset

Fee payment issues

ID card issues

Portal downtime


📚 4. RAG (Retrieval-Augmented Generation)

A vector database was built using ChromaDB, containing:

Syllabus

Fee details

Exam + academic rules

Technical support instructions

Admin processes

RAG is used by both Student and Support Agents for domain-specific grounded answers.


🌐 5. Groq LLM Integration

Fast, cost-effective inference using:

model="llama3-8b-8192"
via langchain-groq


Used for:

Router reasoning

Final augmented answer generation

Fallback when RAG cannot answer


💻 6. Streamlit Frontend

A modern interactive UI:

Chat interface

Sidebar explaining active agents

Message history

Clear Chat button

🧩 Architecture Overview
                 ┌──────────────────┐
                 │  Router Agent     │
                 │ (STUDENT/SUPPORT) │
                 └────────┬─────────┘
                          │
        ┌─────────────────┴─────────────────┐
        │                                   │
┌───────────────┐                   ┌────────────────┐
│ Student Agent │                   │ Support Agent  │
│  + RAG Tool   │                   │  + RAG Tool    │
└───────┬───────┘                   └───────┬────────┘
        │                                   │
        │                                   │
      ┌─▼────────────────────────────────────▼──┐
      │          ChromaDB Vector Store          │
      │     (Academic + Support knowledge)      │
      └──────────────────────────────────────────┘

🗂 Project Structure
multi_agent_chatbot_crewai/
│
├── app.py                 # Streamlit UI
├── crew_agents.py         # All agents + tools attached here
├── crew_tasks.py          # Task definitions for agents
├── crew_runner.py         # Routing logic + Crew orchestration
│
├── rag_tool.py            # RAG interface + ChromaDB retrieval
├── web_search_tool.py     # (Optional) search tool
│
├── data/
│     └── private_data.txt # Knowledge base for RAG
│
├── build_vector_db.py     # Builds ChromaDB vector store
├── test_rag_query.py      # Tests RAG independently
│
└── .env                   # Contains GROQ_API_KEY


⚙️ Setup Instructions
1️⃣ Clone the repo
git clone https://github.com/yourname/multi-agent-college-assistant.git
cd multi-agent-college-assistant

2️⃣ Create virtual environment (Python 3.10 required)
python -m venv .venv
.venv\Scripts\activate

3️⃣ Install dependencies
pip install -r requirements.txt

4️⃣ Add Groq API Key

Create .env file:

GROQ_API_KEY=your_groq_key_here

5️⃣ Build the vector database
python build_vector_db.py

6️⃣ Run Streamlit App
streamlit run app.py