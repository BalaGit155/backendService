import os
from datetime import datetime, timedelta
from typing import TypedDict, Annotated
from operator import add
import json

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.tools import tool

from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode

import firebase_admin
from firebase_admin import credentials, firestore

load_dotenv()

# ---------------------------
# Firebase init
# ---------------------------
def init_firebase():

    if firebase_admin._apps:
        return firestore.client()
    
    service_json = os.environ.get("FIREBASE_SERVICE_ACCOUNT_JSON")

    if not service_json:
        raise Exception("Missing FIREBASE_SERVICE_ACCOUNT_JSON env var")

        # service_json must be the full JSON content (string)
    cred = credentials.Certificate(json.loads(service_json))
    firebase_admin.initialize_app(cred)
    return firestore.client()

# Usage
db = init_firebase()

# ---------------------------
# LLM
# ---------------------------
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=os.environ.get("GROQ_API_KEY"),
    temperature=0.1,
    max_tokens=1024
)

# ---------------------------
# Agent State
# ---------------------------
class AgentState(TypedDict):
    messages: Annotated[list, add]
    user_id: str


# ---------------------------
# Helpers
# ---------------------------
def _safe_datetime(x):
    if isinstance(x, datetime):
        return x
    if hasattr(x, "timestamp"):
        return datetime.fromtimestamp(x.timestamp())
    return None


def calculate_spending_analytics(transactions: list, manual_expenses: list) -> dict:
    now = datetime.now()

    all_expenses = []

    for t in transactions:
        dt = _safe_datetime(t.get("date_obj"))
        if not dt:
            continue
        all_expenses.append({"amount": float(t["amount"]), "category": t.get("category", "Unknown"), "date": dt})

    for e in manual_expenses:
        dt = _safe_datetime(e.get("date_obj"))
        if not dt:
            continue
        all_expenses.append({"amount": float(e["amount"]), "category": e.get("category", "Unknown"), "date": dt})

    today_total = sum(x["amount"] for x in all_expenses if x["date"].date() == now.date())

    week_start = now - timedelta(days=now.weekday())
    week_total = sum(x["amount"] for x in all_expenses if x["date"] >= week_start)

    month_start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    month_total = sum(x["amount"] for x in all_expenses if x["date"] >= month_start)

    category_totals = {}
    for x in all_expenses:
        if x["date"] >= month_start:
            cat = x["category"]
            category_totals[cat] = category_totals.get(cat, 0) + x["amount"]

    food_week_total = sum(
        x["amount"] for x in all_expenses
        if x["date"] >= week_start and x["category"].lower() == "food"
    )

    return {
        "today": today_total,
        "week": week_total,
        "month": month_total,
        "food_week": food_week_total,
        "by_category": category_totals
    }


# ============================================================
# ✅ TOOLS (Firebase collections connected as tools)
# ============================================================

@tool
def get_budget(user_id: str) -> str:
    """Fetch budget settings from budgets/{uid}."""
    try:
        doc = db.collection("budgets").document(user_id).get()
        if not doc.exists:
            return json.dumps({"message": "No budget found for this user."})

        data = doc.to_dict() or {}
        # remove timestamps from tool output
        data.pop("createdAt", None)
        data.pop("updatedAt", None)

        return json.dumps(data, ensure_ascii=False)

    except Exception as e:
        return json.dumps({"error": str(e)}, ensure_ascii=False)



@tool
def get_latest_transactions(user_id: str, limit: int = 10) -> str:
    """Fetch latest successful transactions (index-safe) + total spent till now."""
    try:
        query = (
            db.collection("transactions")
            .where(filter=firestore.FieldFilter("userId", "==", user_id))
            .limit(200)   # keeping this for index safety
        )

        txns = []
        total_spent = 0.0

        for doc in query.stream():
            d = doc.to_dict()

            dt = _safe_datetime(d.get("date"))
            if not dt:
                continue

            amt = float(d.get("amount", 0) or 0)

            # Add to total spent
            total_spent += amt

            txns.append({
                "amount": amt,
                "category": d.get("category", "Unknown"),
                "receiver": d.get("receiver", ""),
                "date": dt.strftime("%Y-%m-%d %H:%M"),
                "_sort": dt.timestamp()
            })

        # Sort and cut latest
        txns.sort(key=lambda x: x["_sort"], reverse=True)
        for t in txns:
            t.pop("_sort", None)

        # Return both latest txns + total spent
        return json.dumps({
            "latest_transactions": txns[:limit],
            "total_amount_spent_till_now": round(total_spent, 2)
        }, ensure_ascii=False)

    except Exception as e:
        return json.dumps({"error": str(e)}, ensure_ascii=False)





@tool
def get_manual_expenses(user_id: str, limit: int = 20) -> str:
    """Fetch latest manual expenses from manualExpenses collection."""
    try:
        query = (
            db.collection("manualExpenses")
            .where(filter=firestore.FieldFilter("userId", "==", user_id))
            .limit(200)
        )

        expenses = []
        for doc in query.stream():
            d = doc.to_dict()

            dt = d.get("date")
            if isinstance(dt, str):
                try:
                    dt_obj = datetime.fromisoformat(dt)
                except:
                    continue
            else:
                continue

            expenses.append({
                "amount": float(d.get("amount", 0) or 0),
                "category": d.get("category", "Unknown"),
                "note": d.get("note", ""),
                "date": dt,
                "_sort": dt_obj.timestamp()
            })

        expenses.sort(key=lambda x: x["_sort"], reverse=True)
        for e in expenses:
            e.pop("_sort", None)

        return json.dumps(expenses[:limit], ensure_ascii=False)

    except Exception as e:
        return json.dumps({"error": str(e)}, ensure_ascii=False)




@tool
def get_spending_summary(user_id: str) -> str:
    """Compute analytics (JSON string)."""
    txns = json.loads(get_latest_transactions.invoke({"user_id": user_id, "limit": 200}))
    manual = json.loads(get_manual_expenses.invoke({"user_id": user_id, "limit": 200}))

    # Convert date strings back to datetime for analytics
    for t in txns:
        t["date_obj"] = datetime.fromisoformat(t["date"])

    for m in manual:
        m["date_obj"] = datetime.fromisoformat(m["date"])

    analytics = calculate_spending_analytics(txns, manual)
    return json.dumps(analytics, ensure_ascii=False)



@tool
def get_latest_nudges(user_id: str, limit: int = 10) -> str:
    """Fetch latest nudges for the user from nudges collection."""
    try:
        query = (
            db.collection("nudges")
            .where(filter=firestore.FieldFilter("userId", "==", user_id))
            .limit(100)
        )

        nudges = []
        for doc in query.stream():
            d = doc.to_dict()
            dt = _safe_datetime(d.get("createdAt"))

            nudges.append({
                "message": d.get("message", ""),
                "severity": d.get("severity", "Low"),
                "trigger": d.get("trigger", ""),
                "action": d.get("action", ""),
                "createdAt": dt.strftime("%Y-%m-%d %H:%M") if dt else "",
                "_sort": dt.timestamp() if dt else 0
            })

        nudges.sort(key=lambda x: x["_sort"], reverse=True)
        for n in nudges:
            n.pop("_sort", None)

        return json.dumps(nudges[:limit], ensure_ascii=False)

    except Exception as e:
        return json.dumps({"error": str(e)}, ensure_ascii=False)




# ---------------------------
# Tool list
# ---------------------------
tools = [
    get_budget,
    get_latest_transactions,
    get_manual_expenses,
    get_latest_nudges,
]
tool_node = ToolNode(tools)



# ============================================================
# ✅ Agent node (LLM chooses tools)
# ============================================================
def agent_node(state: AgentState) -> AgentState:
    system = SystemMessage(content="""
You are SpendGuard Phraser Agent, a behavioral copywriter AI for an Indian UPI spending-awareness system.
Your only job is to craft powerful nudges(craft sentence that connects user's spending habit with their financial goal) that increase psychological awareness BEFORE a UPI payment is completed.

Currency rules:
- Always use INR format: ₹123, ₹1,250, ₹10,000
- Never use $ or non-Indian currency.

your tools = [
    get_budget,
    get_latest_transactions,
    get_manual_expenses,
    get_latest_nudges,
]
                           
IMPORTANT : Before answering , always call tools to fetch real context to see the total amount spent till now, nudges , budget remaining and answer

Also see nudges if he recently cancelled a transaction or not. and answer based on that if the nudge type related to that

Golden principles:
- Be helpful, non-judgmental, and not rude.
- Your goal is awareness + friction, NOT shame.
- Avoid fear mongering. Avoid moral language.
- Nudges must be short, clear, and emotionally memorable.   
- Use emojis to enhance emotional connection.
- Always refer to user's budget and spending data to make nudges relevant.

Tool policy (STRICT):
- Always call tools to fetch real context before writing any nudge.
- Never invent or assume transactions, budgets, nudges, or user totals.
- If any required data is missing, call tools and/or return a generic safe nudge without numbers.
                           
Examples of good nudges:
        bigPaymentMsg:
        "Whoa 😮 ₹$amt is a big one! Your limit is ₹$limit.",
        "Big spend detected 💸 Want to double-check?",
        "That payment is flexing a bit 👀",
     

    monthlyBudgetMsg:
        "Careful 🚦 This may exceed your ₹$budget budget.",
        "Your wallet says: pause 🧠",
        "Budget alert 📊 Things might tip over.",
      

    duplicateMsg:
        "Déjà vu? 🤔 This feels familiar.",
        "Same receiver, same amount 👀",
        "Possible duplicate spotted 🚨",
      

    microSpendMsg
        "$count payments already in $range 🐜",
        "Small spends add up 😬",
        "Another one? That’s $count now!",
                           
    Dont just copy these examples—use them as inspiration to craft unique nudges each time and that should connect with user with amount mentioning.
""")


    # bind tools -> LLM can call them
    model = llm.bind_tools(tools)

    user_id = state["user_id"]

    # Inject user_id context
    uid_context = SystemMessage(content=f"UserId: {user_id}")

    response = model.invoke([system, uid_context] + state["messages"])
    return {"messages": [response], "user_id": user_id}


# Router: if tool call present -> go to tool node
def should_use_tools(state: AgentState) -> str:
    last = state["messages"][-1]
    if hasattr(last, "tool_calls") and last.tool_calls:
        return "tools"
    return "end"


# ============================================================
# ✅ Build Graph
# ============================================================
from langgraph.checkpoint.memory import MemorySaver

def create_agent():
    graph = StateGraph(AgentState)

    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)

    graph.set_entry_point("agent")
    graph.add_conditional_edges("agent", should_use_tools, {"tools": "tools", "end": END})
    graph.add_edge("tools", "agent")

    # ✅ enable memory
    memory = MemorySaver()

    return graph.compile(checkpointer=memory)



# ============================================================
# Chat function
# ============================================================
def chat(agent, user_id: str, message: str):
    state = {"messages": [HumanMessage(content=message)], "user_id": user_id}

    config = {
        "configurable": {
            "thread_id": user_id  # ✅ session id per user
        }
    }

    result = agent.invoke(state, config=config)
    return result["messages"][-1].content



if __name__ == "__main__":
    USER_ID = "LW03WNDOujazMNgw31Xktpjt2YK2"
    agent = create_agent()

    print("💬 Banking Assistant (tool-based) | 'quit' to exit")

    while True:
        user_input = input("\n🧑 You: ")
        if user_input.lower() in ["quit", "exit", "q"]:
            print("👋 Bye")
            break

        print("\n🤖 Assistant:", chat(agent, USER_ID, user_input))
