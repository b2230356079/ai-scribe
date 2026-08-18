import os
import shutil
from pydantic import BaseModel, Field
from fastapi import FastAPI, File, UploadFile , HTTPException,Depends
from fastapi.middleware.cors import CORSMiddleware
from faster_whisper import WhisperModel
from dotenv import load_dotenv
from google import genai
from sqlmodel import create_engine
from sqlalchemy import text
from datetime import datetime, timezone
from typing import Optional,Annotated
from sqlmodel import SQLModel, Field as SQLField,Session,select
from contextlib import asynccontextmanager
from faster_whisper import WhisperModel, BatchedInferencePipeline

load_dotenv() 

gemini_api_key = os.getenv("GEMINI_API_KEY")
database_url = os.getenv("DATABASE_URL")

if not gemini_api_key:
    raise RuntimeError("there is no api key")

if not database_url:
    raise RuntimeError("DATABASE_URL .env dosyasında bulunamadı.")#sql test

gemini_client = genai.Client(api_key=gemini_api_key)
engine = create_engine(database_url,echo=True)



class ActionItemAnalysis(BaseModel):
    task: str = Field(description="Yapılması gereken görev")
    owner: str = Field(description="Görevden sorumlu kişi")
    dueDate: str = Field(description="Görevin son teslim tarihi")
    detail: str = Field(description="Görevle ilgili açıklama ve detay")
    status: str = Field(description="Görevin mevcut durumu")
class MeetingAnalysis(BaseModel):
    title: str = Field(description="Toplantının içeriğini anlatan kısa başlık")
    summary: str = Field(description="Toplantının kısa ve anlaşılır özeti")
    decisions: list[str] = Field(description="Toplantıda alınan kararların listesi")
    actionItems: list[ActionItemAnalysis] = Field(
        description="Toplantıdan çıkarılan aksiyon maddeleri")

class TranscriptRequest(BaseModel):
    transcript: str = Field(
        min_length=1,
        description="Gemini tarafından analiz edilecek toplantı transkripti")

@asynccontextmanager
async def lifespan(app: FastAPI):
    create_db_and_tables()    
    yield
app = FastAPI(lifespan=lifespan)

# model = WhisperModel(
#     "large-v3-turbo",
#     device="cuda",
#     compute_type="float16"
# )
model = WhisperModel(
    "large-v3-turbo", 
    device="cuda", 
    compute_type="float16", # FP16 VRAM kullanımını %50 düşürür, kesinlikle kalmalı
    num_workers=2           # CPU yükünü dengede tutmak için 2 idealdir
)
whisper_pipeline = BatchedInferencePipeline(model=model)

# device="cuda" -> İşlemi RTX 4070'e kopyalar
# compute_type="float16" -> GPU üzerinde yüksek performans ve hassasiyet sağlar



app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5500", "http://localhost:5500"], # Live Server portları
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/api/health")
async def isWork():
    return {"status":"ok"}

@app.get("/api/database-health")
def database_health():
    with engine.connect() as connection:
        result = connection.execute(text("SELECT 1"))
        return {
            "database": "connected",
            "result": result.scalar_one()
        }

@app.post("/transcribe")
async def meeting_transcript(file:UploadFile = File()):
    temp_file_path = f"temp_{file.filename}"
    with open(temp_file_path, "wb") as buffer: #FRONTENDDEN GELEN SES DOSYASINI WHİSPERAİ BİR PATH İLE ÇALIŞTIĞI İÇİN GEÇİCİ BİR PATHE ATTIK
        shutil.copyfileobj(file.file, buffer)

    #segments, info = model.transcribe(temp_file_path, beam_size=5)
    segments, info = whisper_pipeline.transcribe(
    temp_file_path, 
    batch_size=8, 
    language="tr"
)

# Segment'ler halindeki metin parçalarını tek bir string olarak birleştiriyoruz
    full_transcript = " ".join([segment.text for segment in segments])
    if os.path.exists(temp_file_path):
        os.remove(temp_file_path)

    return {"transcript": full_transcript}


@app.post("/analyze",response_model = MeetingAnalysis)
async def analyze_meeting(request:TranscriptRequest):
    prompt = f"""
    Aşağıdaki toplantı transkriptini analiz et.

    Kurallar:
    - Türkçe cevap ver.
    - Toplantıyı anlatan kısa bir başlık oluştur.
    - Kısa ve anlaşılır bir özet yaz.
    - Alınan kararları listele.
    - Aksiyon maddelerini görev, sorumlu, son teslim tarihi,
      detay ve durum bilgileriyle çıkar.
    - Belirtilmeyen bilgiler için "Belirtilmedi" yaz.
    - Karar yoksa decisions boş liste olsun.
    - Aksiyon maddesi yoksa actionItems boş liste olsun.

    Transkript:
    {request.transcript}
    """
    response = await gemini_client.aio.models.generate_content(
        model="gemini-3.6-flash",
        contents=prompt,
        config={
            "response_mime_type": "application/json",
            "response_schema": MeetingAnalysis,
        },
    )

    return response.parsed

##### SQL KISIMI#############################
##### SQL KISIMI#############################
##### SQL KISIMI#############################
##### SQL KISIMI#############################
class Meeting (SQLModel, table = True):
    __tablename__ = "meetings"
    id : Optional[int] =SQLField(default=None,primary_key=True)
    title : str = SQLField(max_length=200)
    summary : str
    transcript: str
    created_at: datetime = SQLField(default_factory=lambda: datetime.now(timezone.utc))

class Decision(SQLModel,table=True):
    __tablename__ = "decisions"
    id : Optional[int] = SQLField(default=None,primary_key=True)
    meeting_id: int =SQLField(foreign_key="meetings.id",index=True)
    content:str   

class ActionItem(SQLModel,table=True):
    __tablename__ = "action_items"
    id:Optional[int]=SQLField(default=None,primary_key=True)
    meeting_id: int = SQLField(foreign_key="meetings.id",index=True)
    task:str
    owner:str
    due_date:str
    detail:str
    status:str
class DecisionCreate(SQLModel):
    content: str


class ActionItemCreate(SQLModel):
    task: str
    owner: str
    due_date: str
    detail: str
    status: str

def create_db_and_tables():
    SQLModel.metadata.create_all(engine)
def get_session():
    with Session(engine) as session:
        yield session
SessionDep = Annotated[Session, Depends(get_session)]

class MeetingCreate(SQLModel):
    title:str =SQLField(max_length=200)
    summary:str
    transcript:str
    decisions: list[DecisionCreate]
    action_items: list[ActionItemCreate]

class MeetingPublic(SQLModel):
    id: int
    title: str
    summary: str
    transcript: str
    created_at: datetime

class DecisionPublic(SQLModel):
    id: int
    content: str


class ActionItemPublic(SQLModel):
    id: int
    task: str
    owner: str
    due_date: str
    detail: str
    status: str


class MeetingDetail(MeetingPublic):
    decisions: list[DecisionPublic]
    action_items: list[ActionItemPublic]

@app.post("/api/meetings",response_model=MeetingDetail,status_code=201)
def create_meeting(meeting: MeetingCreate, session: SessionDep):
    db_meeting = Meeting(
        title=meeting.title,
        summary=meeting.summary,
        transcript=meeting.transcript
    )

    session.add(db_meeting)
    session.flush()

    for decision in meeting.decisions:
        db_decision = Decision(
            meeting_id=db_meeting.id,
            content=decision.content
        )
        session.add(db_decision)

    for action_item in meeting.action_items:
        db_action_item = ActionItem(
            meeting_id=db_meeting.id,
            task=action_item.task,
            owner=action_item.owner,
            due_date=action_item.due_date,
            detail=action_item.detail,
            status=action_item.status
        )
        session.add(db_action_item)

    session.commit()
    session.refresh(db_meeting)

    decision_statement = select(Decision).where(
        Decision.meeting_id == db_meeting.id
    )
    saved_decisions = session.exec(decision_statement).all()

    action_statement = select(ActionItem).where(
        ActionItem.meeting_id == db_meeting.id
    )
    saved_action_items = session.exec(action_statement).all()

    return {
        "id": db_meeting.id,
        "title": db_meeting.title,
        "summary": db_meeting.summary,
        "transcript": db_meeting.transcript,
        "created_at": db_meeting.created_at,
        "decisions": saved_decisions,
        "action_items": saved_action_items
    }

@app.get("/api/meetings", response_model=list[MeetingPublic])
def get_meetings(session: SessionDep):
    statement = select(Meeting)
    meetings = session.exec(statement).all()
    return meetings
@app.get(
    "/api/meetings/{meeting_id}",
    response_model=MeetingDetail
)
def get_meeting(meeting_id: int, session: SessionDep):
    db_meeting = session.get(Meeting, meeting_id)

    if db_meeting is None:
        raise HTTPException(
            status_code=404,
            detail="Toplantı bulunamadı."
        )

    decision_statement = select(Decision).where(
        Decision.meeting_id == meeting_id
    )
    decisions = session.exec(decision_statement).all()

    action_statement = select(ActionItem).where(
        ActionItem.meeting_id == meeting_id
    )
    action_items = session.exec(action_statement).all()

    return {
        "id": db_meeting.id,
        "title": db_meeting.title,
        "summary": db_meeting.summary,
        "transcript": db_meeting.transcript,
        "created_at": db_meeting.created_at,
        "decisions": decisions,
        "action_items": action_items
    }