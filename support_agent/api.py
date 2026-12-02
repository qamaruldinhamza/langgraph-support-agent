# run with: uvicorn support_agent.api:build --factory --port 8100
import os
import secrets
import threading

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import Field

from support_agent.graph import run
from support_agent.llm import LLM
from support_agent.models import Outcome, Reason, StrictModel
from support_agent.tools import ShopTools


class MessageIn(StrictModel):
    message: str = Field(min_length=1, max_length=2000)


class MessageOut(StrictModel):
    reply: str
    outcome: Outcome
    reason: Reason
    ticket_id: str | None = None


def create_app(tools: ShopTools, llm: LLM | None, api_key: str) -> FastAPI:
    if not api_key:
        raise ValueError("API_KEY is empty: refusing to start an open endpoint")
    app = FastAPI(title="Support agent")
    bearer = HTTPBearer()
    # shortcut: one message at a time so two requests cannot both write the ledger; use a database to scale
    lock = threading.Lock()

    def authorised(credentials: HTTPAuthorizationCredentials = Depends(bearer)) -> None:
        if not secrets.compare_digest(credentials.credentials.encode(), api_key.encode()):
            raise HTTPException(status_code=401, detail="invalid API key")

    @app.post("/message", response_model=MessageOut, dependencies=[Depends(authorised)])
    def message(body: MessageIn) -> MessageOut:
        with lock:
            state = run(body.message, tools, llm=llm)
        decision = state["decision"]
        return MessageOut(
            reply=state["reply"], outcome=decision.outcome, reason=decision.reason, ticket_id=state.get("ticket_id"),
        )

    return app


def build() -> FastAPI:
    load_dotenv()
    llm = LLM() if os.environ.get("GROQ_API_KEY") else None
    return create_app(ShopTools(), llm, os.environ.get("API_KEY", ""))
