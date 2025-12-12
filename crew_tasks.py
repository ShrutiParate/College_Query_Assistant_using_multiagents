# crew_tasks.py (only task definitions shown — keep the Agent imports the same)
from crewai import Task
from crew_agents import router_agent, support_agent, student_agent

router_task = Task(
    description=(
        "Classify the user's query into EXACTLY one category.\n\n"
        "Return ONLY one word from this list:\n"
        "SUPPORT  → fees, payment, login, password, portal, ID card\n"
        "STUDENT  → syllabus, exam, attendance, results, timetable\n\n"
        "User Query: {user_query}\n\n"
        "IMPORTANT RULES:\n"
        "- If the query mentions syllabus, exam, attendance, or results → return STUDENT\n"
        "- If the query mentions fees, payment, password, login, portal → return SUPPORT\n"
        "- Do NOT explain your choice.\n"
        "- Do NOT return anything except SUPPORT or STUDENT."
    ),
    expected_output="SUPPORT or STUDENT",
    agent=router_agent
)

support_task = Task(
    description=(
        "You are the Support Agent. Answer ONLY what the user asked about support (fees, login, portal).\n"
        "Note: An external RAG tool is used first; if RAG returned data, the system will not call you.\n"
        "If you are called, assume no RAG data was found. Provide a concise, actionable answer."
        "\n\nUser Query: {user_query}"
    ),
    expected_output="A short and clear support-related answer.",
    agent=support_agent
)

student_task = Task(
    description=(
        "You are the Student Agent. Answer ONLY what the user asked about academic topics "
        "(syllabus, exams, attendance, results, timetable).\n"
        "Note: An external RAG tool is used first; if RAG returned data, the system will not call you.\n"
        "If you are called, assume no RAG data was found. Provide a concise, formal answer."
        "\n\nUser Query: {user_query}"
    ),
    expected_output="A short and clear academic-related answer.",
    agent=student_agent
)
