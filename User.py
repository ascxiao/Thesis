from sqlalchemy.dialects.mysql import BIGINT, TIMESTAMP
from APP_CONSTANTS import AppConstants
from pydantic import BaseModel
from sqlalchemy import Column, Integer, String, DateTime, create_engine
from sqlalchemy.orm import sessionmaker, declarative_base
from sqlalchemy.sql import func

DATABASE_URL = ("mysql+mysqlconnector://"
                +AppConstants.DB_USER+":"
                +AppConstants.DB_PASSWORD
                +"@localhost:"+AppConstants.DB_PORT
                +"/"+AppConstants.DB_NAME)

engine = create_engine(DATABASE_URL, echo=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class UserBase(BaseModel):
    user_uuid: str
    api_key: str

class UserModel(Base):
    __tablename__ = "users"

    id = Column(BIGINT(unsigned=True), primary_key=True, autoincrement=True, index=True)
    user_uuid = Column(String(255), nullable=False)
    api_key = Column(String(255), nullable=False)

    # latest_activity has a default of CURRENT_TIMESTAMP
    latest_activity = Column(
        TIMESTAMP,
        nullable=False,
        server_default=func.now()
    )

    # updated_at has DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
    updated_at = Column(
        TIMESTAMP,
        nullable=False,
        server_default=func.now(),
        onupdate=func.now()
    )

    # created_at has no default, must always be supplied manually
    created_at = Column(
        TIMESTAMP,
        nullable=False
    )

class UserFactory:
    @staticmethod
    def create_user(a_id : str, a_key : str) -> UserModel:
        return UserModel(
            user_uuid=a_id,
            api_key=a_key,
            created_at=func.now()
        )

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()