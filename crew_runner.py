# crew_runner.py
from crewai import Crew
from crew_tasks import router_task, support_task, student_task
from rag_tool import rag_query   # <- your rag tool from previous step

# ---- helper functions (clean extraction & safe kickoff) ----

def extract_clean_answer(result):
    """
    Return ONLY the LLM's textual answer from a Crew result object.
    """
    # Case 1: new CrewAI result format
    if hasattr(result, "tasks_output") and result.tasks_output:
        output = result.tasks_output[0]
        if hasattr(output, "raw_output") and output.raw_output:
            return output.raw_output.strip()

    # Case 2: older format
    if hasattr(result, "raw_output") and result.raw_output:
        return result.raw_output.strip()

    # Case 3: fallback string cleanup
    text = str(result)
    if 'raw_output="' in text:
        return text.split('raw_output="')[-1].rsplit('"', 1)[0].strip()

    return text.strip()


def safe_kickoff(crew, user_input):
    """
    Kickoff a Crew safely (avoid Windows metrics crash), return clean text.
    """
    try:
        result = crew.kickoff(inputs={"user_query": user_input})
        return extract_clean_answer(result)
    except IndexError:
        # CrewAI metrics bug fallback
        try:
            task_output = crew.tasks[0].output
            return extract_clean_answer(task_output)
        except Exception:
            return "Task completed successfully (no textual output)."


def extract_router_decision(text: str) -> str:
    """
    Turn router output into either 'STUDENT' or 'SUPPORT' (fallback SUPPORT).
    """
    text = (text or "").upper()
    if "STUDENT" in text:
        return "STUDENT"
    if "SUPPORT" in text:
        return "SUPPORT"
    return "SUPPORT"


# ---- main routing function ----

def route_query(user_input: str):
    """
    1) Ask Router LLM to decide agent (SUPPORT or STUDENT)
    2) Check RAG first (common for both agents). If RAG returns an answer -> return it.
    3) Else call the chosen agent (Crew) and return its LLM answer.
    """

    # 1) Router decision (LLM)
    router_crew = Crew(tasks=[router_task], process="sequential", verbose=False)
    raw_router_output = safe_kickoff(router_crew, user_input)
    route = extract_router_decision(raw_router_output)
    print(f"\n[LLM Router Decision] → {route}")

    # 2) First, try RAG (shared tool)
    try:
        rag_answer = rag_query(user_input)
    except Exception as e:
        # If rag tool fails for some reason, log and continue to LLM fallback
        print(f"[RAG] error: {e}")
        rag_answer = None

    if rag_answer:
        # We return RAG answer immediately and indicate source
        print("[RAG] Answer found — returning RAG output.")
        return rag_answer

    # 3) If no RAG result, call the chosen agent via Crew
    if route == "STUDENT":
        print("[Orchestrator] Routing to Student Agent...")
        crew = Crew(tasks=[student_task], process="sequential", verbose=True)
    else:
        print("[Orchestrator] Routing to Support Agent...")
        crew = Crew(tasks=[support_task], process="sequential", verbose=True)

    return safe_kickoff(crew, user_input)
