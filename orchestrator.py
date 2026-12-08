"""
Study Orchestrator for SYNAPSE AI
=================================
Implements a bounded, auditable agentic workflow:
goal -> inspect material -> select registered tools -> validate arguments -> execute -> report.

Guardrails:
- Chooses ONLY from REGISTERED_TOOLS and validates all arguments.
- Enforces max tool calls (MAX_STEPS = 5) and execution time budget.
- Does NOT invent topics absent from the subject outline/notes.
- Asks for missing exam_date or daily_hours rather than silently assuming them.
- Returns study plans as drafts requiring explicit user approval before saving.
- Records every tool run, output summary, and failure in SQLite (agent_runs).
- Never claims workflow succeeded if any executed tool failed.
"""

import datetime
import re
import time
from typing import Any, Callable, Dict, List, Optional

import db


MAX_STEPS = 5
MAX_EXECUTION_SECONDS = 45.0

REGISTERED_TOOLS = {
    "inspect_subject_material": "Inspect uploaded files, chunk count, and syllabus outline for a subject.",
    "retrieve_notes": "Search uploaded notes using TF-IDF and return passages with file/page metadata.",
    "explain_topic": "Generate a note-grounded explanation for an existing syllabus topic in a selected style.",
    "generate_diagnostic_quiz": "Create a topic-balanced diagnostic quiz from the subject outline.",
    "evaluate_learning_gaps": "Analyze quiz attempt records to identify Strong, Improving, and Needs attention topics.",
    "draft_study_plan": "Draft a day-by-day study plan using exam_date, daily_hours, and weak topics (requires approval).",
    "revise_study_plan": "Reschedule missed or remaining tasks in an active study plan without losing completed work.",
    "check_syllabus_coverage": "Inspect official syllabus modules/topics and identify which topics lack supporting notes.",
    "check_past_paper_gaps": "Inspect uploaded previous question papers and list high-frequency unpractised topics.",
}


def parse_goal_constraints(goal: str, exam_date: Optional[str], daily_hours: Optional[Any]) -> Dict[str, Any]:
    """Extract explicit constraints if provided in goal text or explicit parameters."""
    resolved_date = (exam_date or "").strip() or None
    resolved_days = None

    if resolved_date:
        try:
            target_dt = datetime.date.fromisoformat(resolved_date)
            delta = (target_dt - datetime.date.today()).days
            resolved_days = max(1, delta)
        except ValueError:
            resolved_date = None

    if not resolved_days:
        m_days = re.search(r"\bin\s+(\d{1,3})\s+days?\b", goal.lower())
        if m_days:
            resolved_days = max(1, min(int(m_days.group(1)), 90))
            resolved_date = (datetime.date.today() + datetime.timedelta(days=resolved_days)).isoformat()

    resolved_hours = None
    if daily_hours is not None and str(daily_hours).strip() != "":
        try:
            val = float(daily_hours)
            if 0.25 <= val <= 16:
                resolved_hours = val
        except (TypeError, ValueError):
            resolved_hours = None

    if resolved_hours is None:
        m_hrs = re.search(r"\b(\d+(?:\.\d+)?)\s*(?:hrs?|hours?)\s*(?:a|per|/)\s*day\b", goal.lower())
        if not m_hrs:
            m_hrs = re.search(r"\b(\d+(?:\.\d+)?)\s*(?:hrs?|hours?)\s+daily\b", goal.lower())
        if m_hrs:
            val = float(m_hrs.group(1))
            if 0.25 <= val <= 16:
                resolved_hours = val

    return {
        "exam_date": resolved_date,
        "days": resolved_days,
        "daily_hours": resolved_hours,
    }


def detect_workflow_intent(goal: str) -> str:
    """Classify the student's goal into a bounded workflow intention."""
    g = goal.lower()
    if any(k in g for k in ("miss", "missed", "reschedule", "behind", "revise plan", "adjust plan")):
        return "revise_plan"
    if any(k in g for k in ("diagnostic", "assess", "test me", "quiz", "weak", "gap", "ready", "readiness")):
        if any(k in g for k in ("plan", "schedule", "prepare", "exam")):
            return "exam_prep"
        return "diagnose"
    if any(k in g for k in ("plan", "schedule", "prepare", "exam", "roadmap", "study for")):
        return "exam_prep"
    if any(k in g for k in ("explain", "teach", "understand", "what is", "how does", "summarize", "summarise")):
        return "tutor"
    return "exam_prep"


def match_outline_topic(query: str, outline: List[Dict[str, Any]]) -> Optional[str]:
    """Find a matching topic strictly inside the subject outline; never invent topics."""
    if not outline:
        return None
    q_clean = re.sub(r"[^\w\s]", " ", query.lower()).strip()
    q_tokens = {w for w in q_clean.split() if len(w) >= 3}

    best_topic = None
    best_overlap = 0
    for item in outline:
        title = (item.get("title") or item.get("topic") or "").strip()
        if not title:
            continue
        t_clean = re.sub(r"[^\w\s]", " ", title.lower()).strip()
        if t_clean and t_clean in q_clean:
            return title
        t_tokens = {w for w in t_clean.split() if len(w) >= 3}
        overlap = len(q_tokens & t_tokens)
        if overlap > best_overlap:
            best_overlap = overlap
            best_topic = title

    return best_topic if best_overlap > 0 else None


def run_orchestrator(
    subject_id: str,
    goal: str,
    exam_date: Optional[str] = None,
    daily_hours: Optional[Any] = None,
    explanation_style: str = "step_by_step",
    tool_impls: Optional[Dict[str, Callable[..., Dict[str, Any]]]] = None,
    requested_tools: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Execute a bounded study workflow using registered Python tools.
    tool_impls is injected from app.py to reuse existing RAG/Quiz/Planner functions.
    """
    start_ts = time.monotonic()
    tool_impls = tool_impls or {}
    goal_clean = (goal or "").strip()
    if not goal_clean:
        return {
            "status": "failed",
            "error": "Please describe your study goal (e.g., 'Help me prepare for my exam').",
            "steps": [],
            "missing_inputs": [],
        }

    steps: List[Dict[str, Any]] = []
    artifacts: Dict[str, Any] = {}
    missing_inputs: List[str] = []
    any_failed = False

    def execute_tool(tool_name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        nonlocal any_failed
        if len(steps) >= MAX_STEPS:
            any_failed = True
            err = f"Stopped: step budget limit ({MAX_STEPS} tool calls) reached."
            steps.append({
                "step": len(steps) + 1,
                "tool": tool_name,
                "args": args,
                "status": "failed",
                "duration_ms": 0,
                "output_summary": "",
                "error": err,
            })
            return {"ok": False, "error": err}

        if (time.monotonic() - start_ts) > MAX_EXECUTION_SECONDS:
            any_failed = True
            err = f"Stopped: execution time budget ({MAX_EXECUTION_SECONDS}s) exceeded."
            steps.append({
                "step": len(steps) + 1,
                "tool": tool_name,
                "args": args,
                "status": "failed",
                "duration_ms": 0,
                "output_summary": "",
                "error": err,
            })
            return {"ok": False, "error": err}

        if tool_name not in REGISTERED_TOOLS or tool_name not in tool_impls:
            any_failed = True
            err = f"Rejected unregistered tool '{tool_name}'."
            steps.append({
                "step": len(steps) + 1,
                "tool": tool_name,
                "args": args,
                "status": "failed",
                "duration_ms": 0,
                "output_summary": "",
                "error": err,
            })
            return {"ok": False, "error": err}

        if not isinstance(args, dict):
            any_failed = True
            err = f"Invalid arguments for tool '{tool_name}': expected object."
            steps.append({
                "step": len(steps) + 1,
                "tool": tool_name,
                "args": {},
                "status": "failed",
                "duration_ms": 0,
                "output_summary": "",
                "error": err,
            })
            return {"ok": False, "error": err}

        t0 = time.monotonic()
        try:
            res = tool_impls[tool_name](**args)
            dur = int((time.monotonic() - t0) * 1000)
            ok = bool(res.get("ok", True))
            if not ok:
                any_failed = True
            steps.append({
                "step": len(steps) + 1,
                "tool": tool_name,
                "args": args,
                "status": "completed" if ok else "failed",
                "duration_ms": dur,
                "output_summary": res.get("summary", ""),
                "error": res.get("error", "") if not ok else "",
            })
            return res
        except Exception as exc:
            dur = int((time.monotonic() - t0) * 1000)
            any_failed = True
            err_msg = str(exc) or "Tool execution error."
            steps.append({
                "step": len(steps) + 1,
                "tool": tool_name,
                "args": args,
                "status": "failed",
                "duration_ms": dur,
                "output_summary": "",
                "error": err_msg,
            })
            return {"ok": False, "error": err_msg}

    # Explicit requested tool list validation mode (useful for programmatic calls & tests)
    if requested_tools:
        for req in requested_tools:
            t_name = str(req.get("tool", "")).strip()
            t_args = req.get("args", {})
            res = execute_tool(t_name, t_args)
            if res.get("ok") and res.get("artifact_key"):
                artifacts[res["artifact_key"]] = res.get("data")
        status = "failed" if any_failed else "completed"
        summary = (
            "Workflow stopped with tool failure(s). Check step details."
            if any_failed
            else f"Executed {len(steps)} validated tool step(s) successfully."
        )
        run_record = db.save_agent_run(subject_id, goal_clean, status, steps, summary, missing_inputs)
        run_record["artifacts"] = artifacts
        return run_record

    # Step 1: Always inspect subject notes & syllabus outline first
    inspect_res = execute_tool("inspect_subject_material", {"subject_id": subject_id})
    if not inspect_res.get("ok"):
        summary = inspect_res.get("error") or "Failed to inspect subject material."
        run_record = db.save_agent_run(subject_id, goal_clean, "failed", steps, summary, [])
        run_record["artifacts"] = artifacts
        return run_record

    mat = inspect_res.get("data", {})
    chunks_count = mat.get("chunks_count", 0)
    outline = mat.get("outline", [])
    artifacts["material"] = mat

    if chunks_count == 0:
        summary = "No notes are uploaded for this subject yet. Upload a PDF or TXT file first so I can inspect topics and build your study workflow."
        run_record = db.save_agent_run(subject_id, goal_clean, "needs_input", steps, summary, ["upload_notes"])
        run_record["artifacts"] = artifacts
        return run_record

    # Step 2: Evaluate existing learning gaps from recorded evidence
    gap_res = execute_tool("evaluate_learning_gaps", {"subject_id": subject_id})
    if gap_res.get("ok"):
        artifacts["learning_progress"] = gap_res.get("data")
    else:
        run_record = db.save_agent_run(
            subject_id,
            goal_clean,
            "failed",
            steps,
            f"Could not evaluate learning progress: {gap_res.get('error', 'unknown error')}",
            [],
        )
        run_record["artifacts"] = artifacts
        return run_record

    intent = detect_workflow_intent(goal_clean)
    constraints = parse_goal_constraints(goal_clean, exam_date, daily_hours)

    if intent == "revise_plan":
        rev_res = execute_tool("revise_study_plan", {"subject_id": subject_id})
        if rev_res.get("ok"):
            artifacts["revised_plan"] = rev_res.get("data")
            summary = rev_res.get("summary") or "Revised remaining tasks in your active study plan."
            status = "completed"
        else:
            summary = rev_res.get("error") or "Unable to revise study plan."
            status = "failed"
        run_record = db.save_agent_run(subject_id, goal_clean, status, steps, summary, [])
        run_record["artifacts"] = artifacts
        return run_record

    if intent == "tutor":
        matched_topic = match_outline_topic(goal_clean, outline)
        search_query = matched_topic or goal_clean
        ret_res = execute_tool("retrieve_notes", {"subject_id": subject_id, "query": search_query})
        if not ret_res.get("ok"):
            run_record = db.save_agent_run(subject_id, goal_clean, "failed", steps, ret_res.get("error", "Retrieval failed."), [])
            run_record["artifacts"] = artifacts
            return run_record

        ret_data = ret_res.get("data", {})
        artifacts["retrieval"] = ret_data
        if ret_data.get("max_score", 0.0) == 0.0 or not ret_data.get("sources"):
            summary = "That topic was not found in your uploaded notes for this subject."
            run_record = db.save_agent_run(subject_id, goal_clean, "completed", steps, summary, [])
            run_record["artifacts"] = artifacts
            return run_record

        exp_res = execute_tool(
            "explain_topic",
            {"subject_id": subject_id, "topic": search_query, "style": explanation_style},
        )
        if exp_res.get("ok"):
            artifacts["explanation"] = exp_res.get("data")
            summary = f"Explained '{matched_topic or search_query}' using {explanation_style.replace('_', '-')} style grounded in your notes."
            status = "completed"
        else:
            summary = exp_res.get("error") or "Failed to generate grounded explanation."
            status = "failed"
        run_record = db.save_agent_run(subject_id, goal_clean, status, steps, summary, [])
        run_record["artifacts"] = artifacts
        return run_record

    if intent == "diagnose":
        matched_topic = match_outline_topic(goal_clean, outline)
        quiz_res = execute_tool(
            "generate_diagnostic_quiz",
            {"subject_id": subject_id, "topic": matched_topic or ""},
        )
        if quiz_res.get("ok"):
            artifacts["diagnostic_quiz"] = quiz_res.get("data")
            summary = "Generated a topic-balanced diagnostic quiz from your syllabus outline. Complete it to identify weak areas."
            status = "completed"
        else:
            summary = quiz_res.get("error") or "Diagnostic quiz generation failed."
            status = "failed"
        run_record = db.save_agent_run(subject_id, goal_clean, status, steps, summary, [])
        run_record["artifacts"] = artifacts
        return run_record

    # Default / Exam Prep flow:
    # Check missing exam_date / daily_hours BEFORE running expensive LLM diagnostic generation.
    progress = artifacts.get("learning_progress") or {}
    has_attempts = bool(progress.get("recent_attempts"))

    if not constraints["days"]:
        missing_inputs.append("exam_date")
    if not constraints["daily_hours"]:
        missing_inputs.append("daily_hours")

    if missing_inputs:
        missing_labels = []
        if "exam_date" in missing_inputs:
            missing_labels.append("your exam date (or days remaining)")
        if "daily_hours" in missing_inputs:
            missing_labels.append("your available study hours per day")
        summary = (
            f"I inspected {mat.get('files_count', 0)} file(s) and {len(outline)} syllabus topic(s)"
            + f". Before drafting your study plan, please provide {' and '.join(missing_labels)}."
        )
        run_record = db.save_agent_run(subject_id, goal_clean, "needs_input", steps, summary, missing_inputs)
        run_record["artifacts"] = artifacts
        return run_record

    if not has_attempts:
        diag_res = execute_tool("generate_diagnostic_quiz", {"subject_id": subject_id, "topic": ""})
        if diag_res.get("ok"):
            artifacts["diagnostic_quiz"] = diag_res.get("data")
        else:
            # Failed tool must be reported honestly, never masked as success
            summary = f"Inspected notes, but diagnostic quiz generation failed: {diag_res.get('error', 'unknown error')}"
            run_record = db.save_agent_run(subject_id, goal_clean, "failed", steps, summary, missing_inputs)
            run_record["artifacts"] = artifacts
            return run_record

    # Both exam_date/days and daily_hours are explicitly known -> generate draft study plan (approval required)
    plan_res = execute_tool(
        "draft_study_plan",
        {
            "subject_id": subject_id,
            "exam_date": constraints["exam_date"],
            "days": constraints["days"],
            "daily_hours": constraints["daily_hours"],
        },
    )
    if plan_res.get("ok"):
        artifacts["draft_plan"] = plan_res.get("data")
        summary = (
            f"Prepared a {constraints['days']}-day draft study plan ({constraints['daily_hours']} hrs/day) "
            f"prioritizing weak/unassessed topics. Review the assumptions and approve it before saving."
        )
        status = "awaiting_approval"
    else:
        summary = f"Study plan drafting failed: {plan_res.get('error', 'unknown error')}"
        status = "failed"

    run_record = db.save_agent_run(subject_id, goal_clean, status, steps, summary, [])
    run_record["artifacts"] = artifacts
    return run_record
