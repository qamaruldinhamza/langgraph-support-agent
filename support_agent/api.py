# run with: uvicorn support_agent.api:build --factory --port 8100
import os
import secrets
import threading
import uuid
from collections import OrderedDict

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import Field

from support_agent.graph import open_reviews, run
from support_agent.llm import LLM
from support_agent.models import Outcome, Reason, StrictModel
from support_agent.tools import ShopTools

MAX_CONVERSATIONS = 1000


class MessageIn(StrictModel):
    message: str = Field(min_length=1, max_length=2000)
    conversation_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9-]{1,64}$")


class MessageOut(StrictModel):
    reply: str
    outcome: Outcome
    reason: Reason
    conversation_id: str
    ticket_id: str | None = None
    waiting_for_review: bool = False


def create_app(tools: ShopTools, llm: LLM | None, api_key: str, checkpointer=None) -> FastAPI:
    if not api_key:
        raise ValueError("API_KEY is empty: refusing to start an open endpoint")
    app = FastAPI(title="Support agent")
    bearer = HTTPBearer()
    # shortcut: one message at a time so two requests cannot both write the ledger; use a database to scale
    lock = threading.Lock()
    # shortcut: conversations live in memory (oldest dropped first) and are lost on restart
    conversations: OrderedDict[str, dict] = OrderedDict()

    def authorised(credentials: HTTPAuthorizationCredentials = Depends(bearer)) -> None:
        if not secrets.compare_digest(credentials.credentials.encode(), api_key.encode()):
            raise HTTPException(status_code=401, detail="invalid API key")

    @app.post("/message", response_model=MessageOut, dependencies=[Depends(authorised)])
    def message(body: MessageIn) -> MessageOut:
        conversation_id = body.conversation_id or uuid.uuid4().hex
        with lock:
            state = run(
                body.message, tools, llm=llm, checkpointer=checkpointer,
                previous=conversations.get(conversation_id),
            )
            conversations[conversation_id] = state
            conversations.move_to_end(conversation_id)
            while len(conversations) > MAX_CONVERSATIONS:
                conversations.popitem(last=False)
        decision = state["decision"]
        return MessageOut(
            reply=state["reply"], outcome=decision.outcome, reason=decision.reason,
            conversation_id=conversation_id, ticket_id=state.get("ticket_id"),
            waiting_for_review="__interrupt__" in state,
        )

    return app


def build() -> FastAPI:
    load_dotenv()
    llm = LLM() if os.environ.get("GROQ_API_KEY") else None
    return create_app(ShopTools(), llm, os.environ.get("API_KEY", ""), checkpointer=open_reviews())
