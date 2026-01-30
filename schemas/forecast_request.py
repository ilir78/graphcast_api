from pydantic import BaseModel, Field, validator
from typing import List, Optional, Dict

class WeatherSnapshot(BaseModel):
    """Représente l'état météo à un instant T (65 044 points)"""
    timestamp: str
    # Dictionnaire contenant les variables : {"t2m": [...], "u10": [...], ...}
    # On utilise des listes de floats pour les 65k points
    data: Dict[str, List[float]] 

class ForecastRequest(BaseModel):
    """Structure de la requête envoyée à /predict"""
    # Identifiant de la zone (ex: 'europe')
    area: str = Field(..., example="europe")
    
    # Snapshot à T-6h
    snapshot_minus_6h: WeatherSnapshot
    
    # Snapshot à T0 (temps actuel)
    snapshot_t0: WeatherSnapshot
    
    # Nombre d'étapes de prédiction (ex: 4 pour prédire jusqu'à T+24h)
    prediction_steps: int = Field(default=1, ge=1, le=20)

    @validator('snapshot_minus_6h', 'snapshot_t0')
    def validate_data_consistency(cls, v):
        # Vérification minimale : on s'assure que les données ne sont pas vides
        if not v.data:
            raise ValueError("Le dictionnaire de données ne peut pas être vide")
        return v

class ForecastResponse(BaseModel):
    """Structure de la réponse retournée par l'API"""
    status: str
    execution_time: float
    # Prédictions indexées par horizon temporel : {"T+6h": {...}, "T+12h": {...}}
    predictions: Dict[str, Dict[str, List[float]]]