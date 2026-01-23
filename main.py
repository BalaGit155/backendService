import os
from datetime import datetime
from typing import Optional, Literal

from fastapi import FastAPI, HTTPException, Depends
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel
from dotenv import load_dotenv

import firebase_admin
from firebase_admin import credentials, firestore, auth
import json

from agent import create_agent, chat
from crafter import create_agent as create_crafter_agent, chat as crafter_chat


# -------------------------
# INIT
# -------------------------
load_dotenv()

app = FastAPI(title="Banking Assistant API", version="1.0.0")

# Firebase Admin Init
if not firebase_admin._apps:
    service_json = os.environ.get("FIREBASE_SERVICE_ACCOUNT_JSON")

    if not service_json:
        raise Exception("Missing FIREBASE_SERVICE_ACCOUNT_JSON env var")

    cred = credentials.Certificate(json.loads(service_json))
    firebase_admin.initialize_app(cred)

db = firestore.client()


# -------------------------
# AUTH (Swagger friendly)
# -------------------------
security = HTTPBearer()

def get_uid(credentials: HTTPAuthorizationCredentials = Depends(security)) -> str:
    """
    Swagger sends: Authorization: Bearer <token>
    This extracts token and validates using Firebase Admin SDK.
    """
    try:
        token = credentials.credentials
        decoded = auth.verify_id_token(token)
        return decoded["uid"]
    except Exception:
        raise HTTPException(status_code=401, detail="Invalid/Expired token")


# -------------------------
# MODELS (Schemas)
# -------------------------
class TransactionCreate(BaseModel):
    amount: str
    receiver: str
    category: str
    status: Literal["Success", "Failed"] = "Success"
    date: Optional[datetime] = None


class ManualExpenseCreate(BaseModel):
    amount: float
    category: str
    note: str = ""
    date: str  # ISO date string


class BudgetUpdate(BaseModel):
    monthlyBudget: Optional[float] = None
    weeklyFoodLimit: Optional[float] = None
    shoppingMonthlyLimit: Optional[float] = None
    bigPaymentThreshold: Optional[float] = None
    duplicateWindowMinutes: Optional[int] = None
    coolingTimerSeconds: Optional[int] = None
    enableBudgetWarning: Optional[bool] = None
    enableFoodRepeatWarning: Optional[bool] = None
    enableMicroSpendReminders: Optional[bool] = None
    enableDuplicateShield: Optional[bool] = None
    enableGhostMoney: Optional[bool] = None
    enableSpendingWrapped: Optional[bool] = None


class NudgeCreate(BaseModel):
    message: str
    severity: Literal["Low", "Medium", "High"] = "Low"
    trigger: Optional[str] = ""
    action: Optional[str] = ""


class ChatMessage(BaseModel):
    message: str


class NudgeCrafterRequest(BaseModel):
    amount: float
    nudge_type: str  # e.g., "bigPayment", "monthlyBudget", "duplicate", "microSpend"
    description: Optional[str] = None


# -------------------------
# HEALTH
# -------------------------
@app.get("/")
def home():
    return {"status": "ok", "message": "Banking API running 🚀"}


# =========================================================
# ✅ USERS
# =========================================================
@app.get("/me")
def get_me(uid: str = Depends(get_uid)):
    doc = db.collection("users").document(uid).get()
    return {"uid": uid, "profile": doc.to_dict() if doc.exists else {}}


# =========================================================
# ✅ TRANSACTIONS
# =========================================================
@app.post("/transactions")
def create_transaction(payload: TransactionCreate, uid: str = Depends(get_uid)):
    data = {
        "userId": uid,
        "amount": payload.amount,
        "receiver": payload.receiver,
        "category": payload.category,
        "status": payload.status,
        "date": payload.date or firestore.SERVER_TIMESTAMP,
    }

    doc_ref = db.collection("transactions").document()
    doc_ref.set(data)

    return {"message": "Transaction created", "id": doc_ref.id}


@app.get("/transactions/latest")
def latest_transaction(uid: str = Depends(get_uid)):
    query = (
        db.collection("transactions")
        .where("userId", "==", uid)
        .order_by("date", direction=firestore.Query.DESCENDING)
        .limit(1)
    )

    docs = list(query.stream())
    if not docs:
        return {"message": "No transactions found"}

    d = docs[0].to_dict()
    d["id"] = docs[0].id
    return d


@app.get("/transactions")
def list_transactions(limit: int = 20, uid: str = Depends(get_uid)):
    query = (
        db.collection("transactions")
        .where("userId", "==", uid)
        .order_by("date", direction=firestore.Query.DESCENDING)
        .limit(limit)
    )

    out = []
    for doc in query.stream():
        item = doc.to_dict()
        item["id"] = doc.id
        out.append(item)

    return {"count": len(out), "transactions": out}


# =========================================================
# ✅ MANUAL EXPENSES
# =========================================================
@app.post("/manual-expenses")
def add_manual_expense(payload: ManualExpenseCreate, uid: str = Depends(get_uid)):
    data = {
        "userId": uid,
        "amount": payload.amount,
        "category": payload.category,
        "note": payload.note,
        "date": payload.date,  # ISO string
        "createdAt": firestore.SERVER_TIMESTAMP,
        "updatedAt": firestore.SERVER_TIMESTAMP,
    }

    doc_ref = db.collection("manualExpenses").document()
    doc_ref.set(data)

    return {"message": "Manual expense added", "id": doc_ref.id}


@app.get("/manual-expenses")
def list_manual_expenses(limit: int = 20, uid: str = Depends(get_uid)):
    query = (
        db.collection("manualExpenses")
        .where("userId", "==", uid)
        .order_by("createdAt", direction=firestore.Query.DESCENDING)
        .limit(limit)
    )

    out = []
    for doc in query.stream():
        item = doc.to_dict()
        item["id"] = doc.id
        out.append(item)

    return {"count": len(out), "manualExpenses": out}


# =========================================================
# ✅ BUDGETS
# =========================================================
@app.get("/budgets")
def get_budget(uid: str = Depends(get_uid)):
    doc = db.collection("budgets").document(uid).get()
    return doc.to_dict() if doc.exists else {"message": "No budget configured yet"}


@app.put("/budgets")
def update_budget(payload: BudgetUpdate, uid: str = Depends(get_uid)):
    data = {k: v for k, v in payload.model_dump().items() if v is not None}
    data["userId"] = uid
    data["updatedAt"] = firestore.SERVER_TIMESTAMP

    doc_ref = db.collection("budgets").document(uid)
    doc_ref.set(data, merge=True)

    return {"message": "Budget updated"}


# =========================================================
# ✅ NUDGES
# =========================================================
@app.post("/nudges")
def create_nudge(payload: NudgeCreate, uid: str = Depends(get_uid)):
    data = {
        "userId": uid,
        "message": payload.message,
        "severity": payload.severity,
        "trigger": payload.trigger or "",
        "action": payload.action or "",
        "createdAt": firestore.SERVER_TIMESTAMP,
    }

    doc_ref = db.collection("nudges").document()
    doc_ref.set(data)

    return {"message": "Nudge stored", "id": doc_ref.id}


@app.get("/nudges")
def list_nudges(limit: int = 10, uid: str = Depends(get_uid)):
    query = (
        db.collection("nudges")
        .where("userId", "==", uid)
        .order_by("createdAt", direction=firestore.Query.DESCENDING)
        .limit(limit)
    )

    out = []
    for doc in query.stream():
        item = doc.to_dict()
        item["id"] = doc.id
        out.append(item)

    return {"count": len(out), "nudges": out}


# =========================================================
# ✅ CHAT / AGENT
# =========================================================
agent = create_agent()
crafter_agent = create_crafter_agent()


@app.post("/chat")
def chat_endpoint(payload: ChatMessage, uid: str = Depends(get_uid)):
    try:
        response = chat(agent, uid, payload.message)
        return {"message": response}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))





@app.post("/craft-nudge")
def craft_nudge(payload: NudgeCrafterRequest, uid: str = Depends(get_uid)):
    try:
        prompt = f"Craft a {payload.nudge_type} nudge for a payment of ₹{payload.amount}"
        if payload.description:
            prompt += f". Context: {payload.description}"
        
        message = crafter_chat(crafter_agent, uid, prompt)
        return {"message": message}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))



